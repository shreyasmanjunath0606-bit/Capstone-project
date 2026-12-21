# Customer care API request log

## Local server

I started Uvicorn from the repository root in PowerShell. Port 8000 was occupied, so I used port 8765. Offline mode uses the locally cached MiniLM encoder.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -B -m uvicorn app:app --host 127.0.0.1 --port 8765
```

The run began at `2026-12-21T19:27:05+05:30`. The initial `GET /health` returned HTTP 200 in 56.90 ms with `{"status":"ok","model_version":"v2"}`. This checks liveness and reports the configured [refund model](../models/model_registry.md) version.

## Timing and results

I sent the requests sequentially over HTTP to `http://127.0.0.1:8765` using Python's `http.client`. Each call opened a new connection. I measured elapsed time with `time.perf_counter_ns()` from just before sending the request until the client finished reading the response body. Times include connection setup and any model loading during the call. Each value is a single observation rounded to two decimal places.

| POST endpoint | First call | Second call | Invalid call |
| --- | ---: | ---: | ---: |
| `/predict-risk` | 315.15 ms (HTTP 200) | 41.28 ms (HTTP 200) | 7.77 ms (HTTP 422) |
| `/triage` | 8871.76 ms (HTTP 200) | 25.27 ms (HTTP 200) | 3.92 ms (HTTP 422) |
| `/ask` | 431.10 ms (HTTP 200) | 55.95 ms (HTTP 200) | 4.10 ms (HTTP 422) |

## POST /predict-risk

The first two requests use the first two rows of [orders_clean.csv](../data/processed/orders_clean.csv), excluding the order ID and refund label. The third repeats the second order with `items_count` set to zero. The model uses actual delivery time and flags scores at or above the threshold.

### 1. Flagged order ORD001627

**Request**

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

**Response** · HTTP 200 · 315.15 ms

```json
{
  "risk_probability": 0.2537590265274048,
  "threshold": 0.2,
  "flag": true
}
```

### 2. Unflagged order ORD001259

**Request**

```json
{
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```

**Response** · HTTP 200 · 41.28 ms

```json
{
  "risk_probability": 0.035779353231191635,
  "threshold": 0.2,
  "flag": false
}
```

### 3. Invalid order with zero items

**Request**

```json
{
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```

**Response** · HTTP 422 · 7.77 ms

```json
{
  "detail": [
    {
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than 0",
      "type": "greater_than"
    }
  ]
}
```

## POST /triage

The first call included loading the cached MiniLM encoder and classifier. The second used the loaded models. Confidence is the classifier's uncalibrated softmax score.

### 4. Late delivery

**Request**

```json
{
  "text": "My food is an hour late."
}
```

**Response** · HTTP 200 · 8871.76 ms

```json
{
  "category": "late_delivery",
  "confidence": 0.9857268929481506
}
```

### 5. Payment failure

**Request**

```json
{
  "text": "I paid by UPI and the money was debited, but the order was never confirmed."
}
```

**Response** · HTTP 200 · 25.27 ms

```json
{
  "category": "payment_failure",
  "confidence": 0.9849628210067749
}
```

### 6. Invalid ticket with empty text

**Request**

```json
{
  "text": ""
}
```

**Response** · HTTP 422 · 3.92 ms

```json
{
  "detail": [
    {
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "type": "string_too_short"
    }
  ]
}
```

## POST /ask

The first two requests use `demo-01` so the agent can recall the order ID. The last request omits `session_id`. Responses include the full trace returned by the rule-based agent and its `mock_llm` answer when available.

### 7. Order lookup

**Request**

```json
{
  "session_id": "demo-01",
  "message": "Check ORD001627"
}
```

**Response** · HTTP 200 · 431.10 ms

```json
{
  "answer": "Order ORD001627 had a delay of 24 minutes. The wallet credit is INR 0. [P01]",
  "trace": [
    {
      "thought": "Verify the order exists.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD001627"
      },
      "observation": {
        "order id": "ORD001627",
        "city": "Mumbai",
        "payment mode": "UPI",
        "actual delivery min": 57,
        "promised eta min": 33,
        "delay min": 24,
        "order value": 864,
        "membership level": "Silver"
      }
    },
    {
      "thought": "Apply P01 to the delivery delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD001627"
      },
      "observation": {
        "delay min": 24,
        "compensation inr": 0,
        "policy id": "P01"
      }
    },
    {
      "thought": "Estimate refund risk for this order.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD001627"
      },
      "observation": {
        "risk_probability": 0.2537590265274048,
        "predicted_risky": true
      }
    }
  ]
}
```

### 8. Follow-up in the same session

**Request**

```json
{
  "session_id": "demo-01",
  "message": "What is my order ID?"
}
```

**Response** · HTTP 200 · 55.95 ms

```json
{
  "answer": "ORD001627 [MEMORY]",
  "trace": [
    {
      "thought": "Recall session information.",
      "action": "recall",
      "action_input": {
        "message": "What is my order ID?"
      },
      "observation": "ORD001627"
    }
  ]
}
```

### 9. Invalid request without a session ID

**Request**

```json
{
  "message": "What is my order ID?"
}
```

**Response** · HTTP 422 · 4.10 ms

```json
{
  "detail": [
    {
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "type": "missing"
    }
  ]
}
```

## Validation and session limits

Missing fields, blank messages, invalid values and unknown customers such as `C9999` return HTTP 422 with `detail`. For an order reference in a message, the agent returns its `answer` and `trace` with HTTP 422 for a malformed ID and HTTP 404 for an unknown order.

Each session has one in-memory conversation per worker. Restarting the process clears it. There is no expiration or authentication. Anyone who reuses a session ID can access its history, and traces can contain order details. Keep this demo local and use synthetic data.

## Batch versus real-time prediction

I timed [the Python functions](../src/predict.py) directly on the same machine and model version (v2), excluding HTTP. After one untimed warm-up, I timed 100 sequential calls on cleaned orders sampled without replacement with seed 42. I prepared the dictionaries before starting each timer. The one batch call included reading the entire CSV and writing the scored file. Both modes include loading the prediction pipeline and customer segments on each call.

| Mode | Calls | Orders | Total time (ms) | Average per call (ms) | Per order (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real-time `predict_one` | 100 | 100 | 3,962.2172 | 39.622172 | 39.622172 |
| Batch `predict_batch` | 1 | 4,000 | 194.5527 | 194.5527 | 0.048638175 |

The 100 timed predictions matched their entries in the returned array exactly. In a separate check, I disabled the CSV writer and compared all 4,000 batch scores with individual predictions. The maximum absolute difference was zero, within the `1e-9` tolerance. The [regression test](../tests/test_predict.py) repeats this check on 20 sampled orders.

The timed batch preserved the input order. After reading the output CSV back, all 4,000 probabilities matched the returned array within `1e-6` and every flag matched the inclusive 0.20 cutoff.

### Choosing a mode

- Use `predict_one` when a customer asks about a delivered order in live chat. The agent can score that order immediately while the conversation is open.
- Use `predict_batch` each night to score completed deliveries for proactive follow-up. Load the model once for the whole file, then sort the scores to prioritize reviews.
- Send flagged orders to a care reviewer in either mode. The risk score estimates whether someone will request a refund and cannot determine eligibility.

<details>
<summary>Reproduce the timing from the repository root</summary>

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_batch, predict_one

source = Path("data/processed/orders_clean.csv")
orders = pd.read_csv(source)
sample = orders.sample(n=100, random_state=42)
records = sample.to_dict("records")
predict_one(records[0])  # Warm up imports before timing either mode.
singles = []
elapsed = []
for record in records:
    start = perf_counter_ns()
    score = predict_one(record)
    elapsed.append(perf_counter_ns() - start)
    singles.append(score)

with TemporaryDirectory() as directory:
    output = Path(directory) / "scored.csv"
    start = perf_counter_ns()
    batch = predict_batch(source, output)
    batch_ms = (perf_counter_ns() - start) / 1e6
    saved = pd.read_csv(output)

print("Single total and mean (ms)", sum(elapsed) / 1e6, np.mean(elapsed) / 1e6)
print("Batch count, total and mean (ms)", len(batch), batch_ms, batch_ms / len(batch))
print("Max absolute difference in memory", np.max(np.abs(batch[sample.index] - singles)))
print("Max absolute difference on disk", np.max(np.abs(batch - saved.risk_probability)))
np.testing.assert_allclose(batch[sample.index], singles, atol=1e-9, rtol=0)
np.testing.assert_allclose(saved.risk_probability, batch, atol=1e-6, rtol=0)
assert saved.order_id.equals(orders.order_id)
assert (saved.predicted_risky == (batch >= RISK_THRESHOLD)).all()
```

</details>

## Proposed monitoring plan

The following checks are planned. The app does not currently collect these metrics or send alerts. Record aggregate counts by route, model version and time window. Exclude message bodies, session IDs and raw traces from operational logs.

| Frequency | What to check | Response |
| --- | --- | --- |
| On release and continuously | Run the example requests after deployment. Track request count, HTTP 4xx and 5xx rates, p95 latency, active sessions and process memory. | Investigate failed checks or sustained increases against the previous release. Check model files, encoder availability, segment coverage and session growth. |
| Weekly | Compare input distributions, unknown customer rates, risk scores and flag rates by city tier with the cleaned data baseline. | Check data types, category changes and the segment lookup before considering retraining. |
| When refund labels mature | Measure precision, recall and cost at the deployed threshold using INR 15 per false positive and INR 120 per missed refund. Compare recall and false-positive rates by tier. | Review gaps above five percentage points. The [modelling report](modelling_report.md) already shows a recall gap and describes threshold selection on the test set. Validate changes on fresh orders. |
| Weekly and after classifier changes | Compare category mix and confidence with the prior period. Use reviewed tickets to calculate macro-F1 and per-category recall. | Inspect common confusions and low-confidence examples before changing routing or retraining. |
| After handbook or agent changes | Replay the [retrieval questions](../src/rag.py) and multi-turn tests. Check top-ranked policies, citations, fallback frequency, tool failures and session isolation. | Rebuild stale policy embeddings, inspect failures with synthetic cases and block releases that leak context across sessions. |
