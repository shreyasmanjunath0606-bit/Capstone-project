# Customer support agent

Call `run_agent(message, session)` with a fresh dictionary for each conversation.
Reuse it across turns. The function returns `answer` and `trace`.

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
| No explicit ID and a delay, ETA, or compensation follow-up | Use the last successfully looked-up order ID if available. |
| Well-formed ID | Call `get_order_details` once. Stop immediately if the order is missing. |
| Confirmed order, regardless of category | Call `check_delay_compensation` and `predict_refund_risk`. Reuse the lookup result in the prompt. |
| Memory question | Recall stored facts or the first or latest relevant user message before saving this turn. |
| Explicit policy, rule, eligibility, refund, or compensation request | Call `search_policy`, including when an order is present. |
| Other questions, handbook keywords, or delay reports without an ID | Search the handbook unless the request is for memory. |
| Complaint matching the predicted topic | Search the handbook. The category only affects this additional search route. |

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

After observation, `session["key_facts"]` retains the last confirmed
`order_id`, `city`, and `membership_level`. The `history` list stores user and
assistant turns as dictionaries with `role` and `content`. Validation failures
leave the session unchanged.
