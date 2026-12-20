# Customer support agent

Call `run_agent(message, session)` with a fresh `Memory()` for each conversation.
Reuse it across turns. The function returns `answer` and `trace`. A dictionary
session also works and stores the instance under `session["memory"]`.

## Validation behaviour

These results were verified with `run_agent` and the local orders file.

| Input | Tool calls | Customer reply |
| --- | --- | --- |
| `ORD00026` | 0 | Please enter ORD followed by six digits, for example ORD001627. |
| Empty string or whitespace only | 0 | Please enter a message so I can help. |
| `ORD999999` | 1 × `get_order_details` | Sorry, I couldn't find order ORD999999. Please check the ID and try again. |

The first two traces record an internal `validate` step with zero tool calls.
For `ORD999999`, the only observation is `{"error": "Order not found"}`.
All three refusals skip classification, recall, compensation, risk prediction,
policy search and answer generation by the mock LLM. They leave the session unchanged.

## Perceive and reason

The agent extracts the first ORD-like token and normalizes it to uppercase.
It handles one order per turn. After validation and any required order lookup,
`classify_ticket` supplies the category for policy routing.

| Condition | Action |
| --- | --- |
| Blank message or malformed ID | Return a validation message and trace before calling support tools. IDs must match `ORD[0-9]{6}`. |
| Explicit ID | Use it in preference to the remembered ID. |
| No explicit ID and a delay, long wait, ETA, or compensation follow-up | Use the last successfully looked-up order ID if available. |
| Well-formed ID | Call `get_order_details` once. Stop immediately if the order is missing. |
| Confirmed order, regardless of category | Call `check_delay_compensation` and `predict_refund_risk`. Reuse the lookup result in the prompt. |
| Memory question | Put the requested fact, first or latest message, or closest topical match first in Context. |
| Explicit policy, rule, eligibility, refund, or compensation request | Call `search_policy`, including when an order is present. |
| Other questions, handbook keywords, or delay reports without an ID | Search the handbook unless the request is for memory. |
| Complaint matching the predicted topic | Search the handbook unless the request is for memory. The category only affects this additional search route. |
| Greeting with no other answer context | Greet the customer using the remembered name if available. |

The search rules combine into one call. Topic matches use the following cues.

| Category | Example cues |
| --- | --- |
| app_or_account | app, phone, login |
| food_quality | cold, soggy, spoiled |
| late_delivery | wait, waiting, arrived |
| payment_failure | payment, debited, UPI |
| refund_status | money, reimbursement |
| wrong_or_missing_item | wrong, missing, forgot |

## Act and observe

Each trace entry records a short action rationale in `thought`, the tool name
in `action`, its arguments in `action_input`, and the result in `observation`.
The trace includes all three retrieved matches. The prompt uses Part D's
minimum score to exclude weak search results.

`build_prompt` places recalled content first under `[MEMORY]`. For a known
order, delay questions use the P01 calculation first. Other questions prefer a
relevant handbook match. The P01 calculation also serves as the default for an
order alone. Unknown orders get a lookup error. Raw order and prediction results
appear in separate `[TOOLS]` chunks so `mock_llm` stops before internal data.
Refund risk never changes the P01 amount.

## Memory

Each accepted exchange adds two entries to `Memory.buffer`. Each entry has
`role` (`user` or `AI`) and `text`. Validation refusals leave memory unchanged.

`key_facts` tracks the name following “I am” or “My name is”, the city following
“from”, and the last order ID mentioned. The order lookup supplies membership
level. The delivery address never overwrites a stated city. Missing facts use
defaults so the agent can say when it lacks the requested information.

The agent searches earlier user turns before saving the current question.
`recall(query, k=2)` uses Part D's cached `all-MiniLM-L6-v2` encoder and ranks
turns by cosine similarity. Each result includes the one-based user turn
number, text and score. AI replies stay out of the vector index.

Each prompt includes updated facts, up to two recalled user turns and the
recent conversation in chronological order. `history_for_prompt()` counts
whitespace-separated words in turn text, working backwards from the newest
complete turn until the next one would exceed `MAX_CONTEXT_TOKENS = 150`.
Only the history view has this limit. The full buffer, facts and embeddings
remain available even when a turn drops out of the view.

In a local check, the user introduced herself as Ananya from New Delhi and
mentioned cold biryani. After looking up `ORD001627`, the agent answered
“Where am I from?” with `New Delhi [MEMORY]`. Asking “What did I say about
biryani?” retrieved the original user turn.

## Scripted session

All 12 exchanges used one fresh Memory instance. Turn numbers count user messages. Tools appear in trace order. Each turn also ran the ticket classifier and vector search. The recall list shows the top two prior user turns available to the prompt, with cosine scores rounded to six decimals.

Buffer counts use whitespace-separated words. The prompt view counts prior messages before the current exchange. The second count shows the view after the reply. Dropped messages are excluded from the prompt view and remain in storage.

### Turn 1

**User**  Hi, I am Aarav from Pune.

**Agent**  Hi Aarav! How can I help? [MEMORY]

- **Tools**  None
- **Buffer**  0 tokens in the prompt view, 13 after the reply, 13 in full storage after the reply.
- **Older messages dropped from the prompt view**  No.
- **Vector recall**  None.

### Turn 2

**User**  My order ORD000266 was very late.

**Agent**  Order ORD000266 had a delay of 104 minutes. The wallet credit is INR 100. [P01]

- **Tools**  `get_order_details`, `check_delay_compensation`, `predict_refund_risk`
- **Buffer**  13 tokens in the prompt view, 34 after the reply, 34 in full storage after the reply.
- **Older messages dropped from the prompt view**  No.
- **Vector recall**  Turn 1 (0.152351).

### Turn 3

**User**  Will I get any compensation for it?

**Agent**  Order ORD000266 had a delay of 104 minutes. The wallet credit is INR 100. [P01]

- **Tools**  `get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`
- **Buffer**  34 tokens in the prompt view, 56 after the reply, 56 in full storage after the reply.
- **Older messages dropped from the prompt view**  No.
- **Vector recall**  Turn 2 (0.113161), Turn 1 (0.045136).

The agent read `ORD000266` from key facts. The order took 134 minutes against a 30-minute ETA. The 104-minute delay qualifies for the INR 100 credit under P01.

### Turn 4

**User**  Also what is the refund timeline for UPI?

**Agent**  Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

- **Tools**  `search_policy`
- **Buffer**  56 tokens in the prompt view, 109 after the reply, 109 in full storage after the reply.
- **Older messages dropped from the prompt view**  No.
- **Vector recall**  Turn 2 (0.270697), Turn 3 (0.217788).

### Turn 5

**User**  Can I use two promo codes next time?

**Agent**  Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

- **Tools**  `search_policy`
- **Buffer**  109 tokens in the prompt view, 144 after the reply, 144 in full storage after the reply.
- **Older messages dropped from the prompt view**  No.
- **Vector recall**  Turn 2 (0.239860), Turn 3 (0.153262).

### Turn 6

**User**  How do I change my registered mobile number?

**Agent**  The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

- **Tools**  `search_policy`
- **Buffer**  144 tokens in the prompt view, 145 after the reply, 186 in full storage after the reply.
- **Older messages dropped from the prompt view**  No.
- **Vector recall**  Turn 5 (0.220298), Turn 2 (0.134728).

### Turn 7

**User**  Do Gold members get free delivery?

**Agent**  Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

- **Tools**  `search_policy`
- **Buffer**  145 tokens in the prompt view, 115 after the reply, 224 in full storage after the reply.
- **Older messages dropped from the prompt view**  Yes, 5.
- **Vector recall**  Turn 2 (0.192119), Turn 3 (0.187873).

### Turn 8

**User**  The app freezes on the cart page.

**Agent**  For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

- **Tools**  `search_policy`
- **Buffer**  115 tokens in the prompt view, 148 after the reply, 265 in full storage after the reply.
- **Older messages dropped from the prompt view**  Yes, 8.
- **Vector recall**  Turn 2 (0.188172), Turn 7 (0.129605).

### Turn 9

**User**  What is the cancellation fee after the restaurant accepts?

**Agent**  An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

- **Tools**  `search_policy`
- **Buffer**  148 tokens in the prompt view, 131 after the reply, 317 in full storage after the reply.
- **Older messages dropped from the prompt view**  Yes, 9.
- **Vector recall**  Turn 4 (0.324125), Turn 7 (0.306508).

### Turn 10

**User**  Is Cash on Delivery allowed for a 2500 rupee order?

**Agent**  Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

- **Tools**  `search_policy`
- **Buffer**  131 tokens in the prompt view, 134 after the reply, 358 in full storage after the reply.
- **Older messages dropped from the prompt view**  Yes, 12.
- **Vector recall**  Turn 7 (0.419972), Turn 9 (0.230250).

### Turn 11

**User**  Remind me which order I complained about and what is my name?

**Agent**  Your order was ORD000266 and your name is Aarav. [MEMORY]

- **Tools**  `recall`
- **Buffer**  134 tokens in the prompt view, 149 after the reply, 380 in full storage after the reply.
- **Older messages dropped from the prompt view**  Yes, 14.
- **Vector recall**  Turn 2 (0.492157), Turn 3 (0.188000).

The prompt window had dropped both introductory exchanges. The agent read `name` and `order_id` from key facts and placed them first in Context. The vector matches were background context.

### Turn 12

**User**  What did I ask earlier about changing my number?

**Agent**  On turn 6 you wrote, "How do I change my registered mobile number?" [MEMORY]

- **Tools**  `recall`
- **Buffer**  149 tokens in the prompt view, 138 after the reply, 403 in full storage after the reply.
- **Older messages dropped from the prompt view**  Yes, 15.
- **Vector recall**  Turn 6 (0.555209), Turn 11 (0.305899).

**Source of the answer**  Vector search ranked turn 6 first with cosine similarity **0.555209**. The agent used its original text as the first memory chunk. Turn 6 was outside the prompt window.

## Scenario evaluation

**All eight scenarios matched expectations.** Each message ran through `run_agent` with a fresh `Memory()`. Tools are listed in trace order. For each of the first five orders, I checked the promised and actual times against the order record and verified the delay, amount and policy in both the tool result and the answer.

| # | Message | Tools called | Observed result | Credit (INR) | Match |
| --- | --- | --- | --- | ---: | --- |
| 1 | ORD000266 was delivered so late, what do I get? | `get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy` | 134 − 30 = 104 min, P01 | 100 | Yes |
| 2 | Order ORD000047 arrived late | `get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy` | 99 − 41 = 58 min, P01 | 50 | Yes |
| 3 | ORD000009 reached after a long wait | `get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy` | 67 − 37 = 30 min, P01 | 50 | Yes |
| 4 | ORD000001 was a bit late | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 60 − 31 = 29 min, P01 | 0 | Yes |
| 5 | ORD000002 was fine, just checking the status | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 37 − 29 = 8 min, P01 | 0 | Yes |
| 6 | ORD999999 never reached me | `get_order_details` once | Returned `{"error": "Order not found"}`. The agent apologized and asked the customer to check the ID. | — | Yes |
| 7 | Where is ORD00026? | None | Rejected the five-digit ID and requested six digits after ORD. | — | Yes |
| 8 | How long does a card refund take? | `search_policy` | Cited P02 and gave 5 to 7 business days from approval. | — | Yes |

Scenarios 3 and 4 verify the lower P01 boundary. A delay of exactly 30 minutes earns INR 50, while 29 minutes earns INR 0.

## Single agent or several

- One agent can handle the four tools because the routing rules are short and the tools share one customer session.
- Keeping validation in one place makes it easy to stop after a failed lookup and audit every tool call.
- P01 uses fixed thresholds, so the compensation tool can calculate the credit directly.
- I would split the workflow if issuing payments required separate permissions or policy review needed independent approval.
- An **Order agent** would validate the ID and pass the verified order ID, promised time and actual time to a **Policy agent**.
- The **Policy agent** would calculate the delay and pass the order ID, policy citation and eligible credit to a **Payments agent**.
- The **Payments agent** would check authorization and prior credits before issuing payment, then return the transaction status and reference to the **Order agent**.
- The **Order agent** would use that status to answer the customer and keep personal conversation history within the support session.
