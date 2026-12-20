# Customer support agent

Call `run_agent(message, session)` with a fresh dictionary for each conversation.
Reuse it across turns. The function returns `answer` and `trace`.

## Perceive and reason

The input contains the original text, the first ORD-like token, and the category
from `classify_ticket`. Blank messages skip classification. The agent handles one
order per turn and normalizes lowercase IDs to uppercase.

| Condition | Action |
| --- | --- |
| Blank message or malformed ID | Return a validation message and trace before calling support tools. IDs must match `ORD[0-9]{6}`. |
| Explicit ID | Use it in preference to the remembered ID. |
| No explicit ID and a delay, ETA, or compensation follow-up | Use the last successfully looked-up order ID if available. |
| Any selected valid ID, regardless of category | Call `get_order_details`, `check_delay_compensation`, then `predict_refund_risk`. |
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
