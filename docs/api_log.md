# Customer care API

Run `python -m uvicorn app:app` from the repository root. Submit the JSON below through [Swagger UI](http://127.0.0.1:8000/docs). The service uses the saved [refund model](../models/model_registry.md), [ticket classifier](text_report.md) and [support agent](agent_report.md).

## Local checks on 2026-12-21

I used FastAPI's in-process test client with the saved models, processed data and a cached MiniLM encoder. The agent used the repository's rule-based planner and `mock_llm`. These checks cover local inference and session behavior. They do not measure production latency or accuracy.

| Request | Observed result |
| --- | --- |
| `GET /health` | HTTP 200 with `{"status":"ok","model_version":"v2"}`. This checks liveness and reports the configured risk model version. It does not load or test every model. |
| `POST /predict-risk` with the first cleaned order | HTTP 200 with `{"risk_probability":0.2537590265274048,"threshold":0.2,"flag":true}`. The flag includes probabilities equal to the threshold. |
| `POST /triage` with `{"text":"My food is an hour late."}` | HTTP 200 with category `late_delivery` and confidence `0.9857268929481506`. Confidence is the classifier's uncalibrated softmax score. |
| `POST /ask` with `{"session_id":"demo","message":"Check ORD001627"}` | HTTP 200. The answer reported a 24-minute delay and INR 0 wallet credit under P01. The trace contained the order lookup, compensation check and risk prediction. |
| `POST /ask` with `{"session_id":"demo","message":"What is my order ID?"}` | The answer was `ORD001627 [MEMORY]`. Repeating the question with session `other` returned no remembered order. |
| `POST /ask` with `{"session_id":"demo","message":"When will my refund arrive?"}` | The agent retrieved P02 and cited it in the answer. |

### Example risk request

This example uses the required fields from order `ORD001627`. The API ignores extra fields such as `order_id` and `refund_requested`. The predictor looks up the segment using `customer_id`. Since the model uses actual delivery time, use it after delivery.

```json
{
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Missing fields, blank messages, invalid values and unknown customers such as `C9999` return HTTP 422 with `detail`. For an order reference in a message, the agent returns its `answer` and `trace` with HTTP 422 for a malformed ID and HTTP 404 for an unknown order.

Each session has one in-memory conversation per worker. Restarting the process clears it. There is no expiration or authentication. Anyone who reuses a session ID can access its history, and traces can contain order details. Keep this demo local and use synthetic data.

## Proposed monitoring plan

The following checks are planned. The app does not currently collect these metrics or send alerts. Record aggregate counts by route, model version and time window. Exclude message bodies, session IDs and raw traces from operational logs.

| Frequency | What to check | Response |
| --- | --- | --- |
| On release and continuously | Run the example requests after deployment. Track request count, HTTP 4xx and 5xx rates, p95 latency, active sessions and process memory. | Investigate failed checks or sustained increases against the previous release. Check model files, encoder availability, segment coverage and session growth. |
| Weekly | Compare input distributions, unknown customer rates, risk scores and flag rates by city tier with the cleaned data baseline. | Check data types, category changes and the segment lookup before considering retraining. |
| When refund labels mature | Measure precision, recall and cost at the deployed threshold using INR 15 per false positive and INR 120 per missed refund. Compare recall and false-positive rates by tier. | Review gaps above five percentage points. The [modelling report](modelling_report.md) already shows a recall gap and describes threshold selection on the test set. Validate changes on fresh orders. |
| Weekly and after classifier changes | Compare category mix and confidence with the prior period. Use reviewed tickets to calculate macro-F1 and per-category recall. | Inspect common confusions and low-confidence examples before changing routing or retraining. |
| After handbook or agent changes | Replay the [retrieval questions](../src/rag.py) and multi-turn tests. Check top-ranked policies, citations, fallback frequency, tool failures and session isolation. | Rebuild stale policy embeddings, inspect failures with synthetic cases and block releases that leak context across sessions. |
