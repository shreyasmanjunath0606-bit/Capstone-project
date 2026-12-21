# Food delivery customer care

This Python project uses synthetic orders, tickets and a care handbook to prioritize refund reviews, route support tickets and answer policy questions. The FastAPI service connects the saved models to a rule-based [support agent](docs/agent_report.md) with conversation memory.

## Run the customer care API

Start from a checkout with the saved models and processed data. These PowerShell commands use Python 3.12 on Windows. Skip the first command if the virtual environment already exists.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). The first ticket or conversation needs the `all-MiniLM-L6-v2` encoder in the local Hugging Face cache or network access to download it. Run one worker so follow-up messages reach the same in-memory session. Restarting the process clears all conversations.

| Route | Purpose |
| --- | --- |
| `GET /health` | Check liveness and the configured refund model version. |
| `POST /predict-risk` | Submit a cleaned, delivered order with a known `customer_id` for its risk probability, threshold and flag. |
| `POST /triage` | Submit ticket `text` for a category and confidence score. |
| `POST /ask` | Send a `message` and `session_id` for the agent's answer and tool trace. |

The [API log](docs/api_log.md) contains complete requests, responses, timings and the exact command used for the recorded run on port 8765. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` to check the API, predictions, agent and memory.

For offline scoring, [predict_batch](src/predict.py) returns a one-dimensional NumPy array in input order and writes the original columns plus `risk_probability` and `predicted_risky`. The [timing comparison](docs/api_log.md#batch-versus-real-time-prediction) includes a reproducible example.

## Results summary

| Part and source | Model or retrieval method | Reported results |
| --- | --- | --- |
| [B · Refund risk](docs/modelling_report.md) | Tuned XGBoost v2, default decision rule | Accuracy 0.9137, precision 0.9000, recall 0.2118, F1 0.3429, ROC AUC 0.7667, average precision 0.4501 |
| [B · API threshold](docs/modelling_report.md#threshold-costs-for-the-champion) | Same model at 0.20 | Precision 0.3878, recall 0.4471, F1 0.4153, cost INR 6,540 |
| [C · Ticket routing](docs/text_report.md#ticket-classification-results) | TF-IDF + logistic regression | Macro-F1 0.944303 |
| [C · Ticket routing](docs/text_report.md#ticket-classification-results) | MiniLM + MLP, served by the API | Macro-F1 0.988887 |
| [D · Policy retrieval](docs/rag_report.md) | Semantic sections, used by the agent | hit@1 10/12 (83.3%), hit@3 11/12 (91.7%) |
| [D · Policy retrieval](docs/rag_report.md) | Semantic fixed-size chunks | hit@1 10/12 (83.3%), hit@3 11/12 (91.7%) |
| [D · Policy retrieval](docs/rag_report.md) | Keyword sections | hit@1 5/12 (41.7%), hit@3 8/12 (66.7%) |

The refund test split has 800 orders, including 85 refund requests. Both ticket classifiers used the same 180 held-out tickets. Retrieval used 12 questions, one per policy. A hit measures whether the expected policy was retrieved, regardless of the final answer.

## Model card

**Intended use.** Care staff can use the [v2 model](models/model_registry.md) to prioritize completed orders for review during a conversation or in a nightly queue. It estimates the probability of a refund request. A high score says nothing about whether the request is justified.

**Data.** The [generator](src/generate_data.py) uses seed 2604. The synthetic dataset contains 4,000 distinct orders from 1,048 customers across ten cities from January through June 2026, 900 templated tickets evenly divided across six categories and 12 policy sections. The [data audit](docs/data_audit.md) describes duplicate removal, imputation and retention of high-value orders. Real customer behavior and language may differ.

**Metrics and threshold.** Tuned XGBoost led the tuned candidates with mean five-fold average precision of 0.4085. At the API threshold in the [results table](#results-summary), the model detected 38 of 85 refunds, missed 47 and flagged 60 orders without refunds. The threshold minimized the tested cost at INR 15 per false positive and INR 120 per missed refund. Selecting it on the test set makes the reported savings uncertain.

**Fairness.** The [Part B audit](docs/modelling_report.md#refund-risk-fairness-by-city_tier) compared the two city tiers at 0.20. The provisional tolerance was five percentage points. Gaps use the unrounded rates.

| Measure | Metro | Tier-2 | Absolute gap in percentage points | Within tolerance |
| --- | ---: | ---: | ---: | --- |
| Flag rate | 11.04% | 16.87% | 5.83 | No |
| Recall | 41.79% | 55.56% | 13.76 | No |
| Precision | 40.00% | 35.71% | 4.29 | Yes |
| False-positive rate | 7.41% | 12.16% | 4.75 | Yes |

Only 18 Tier-2 test orders had a refund request. One more detected case would change recall by 5.56 percentage points. Collect more labeled cases and retest by tier before changing thresholds.

**Known limitations.**

- Scoring requires actual delivery time and a customer in the segment lookup. Pre-delivery orders and unseen customers are outside the supported workflow.
- Cleaning and segmentation used the full dataset before the order split. A fresh time-based evaluation with preprocessing fitted on training data is needed to estimate future performance.
- Ticket confidence is uncalibrated. The agent uses `mock_llm` and can cite the wrong policy when retrieval misses. Check the handbook before acting.
- Anyone with a session ID can reuse it. There is no authentication or session expiry, and traces can include order details. Keep the demo local and use synthetic records.

**Human oversight.** [Policy P12](data/raw/policies.md#p12---escalation) requires human review before rejecting a flagged refund. The reviewer must check the order, the customer's description of the issue and the applicable policy. A reviewer must also resolve disputed compensation. The API returns recommendations and has no payment or rejection action.

## Monitoring and retraining

These are proposed weekly checks. The [monitoring plan](docs/api_log.md#proposed-monitoring-plan) also covers service failures, latency and session growth. The app currently has no scheduled monitoring or retraining jobs.

Use the current version's [cleaned orders](data/processed/orders_clean.csv) and [labeled ticket counts](docs/text_report.md#ticket-counts-by-category) as initial baselines. Compare two consecutive non-overlapping weeks against these fixed baselines. Require at least 500 eligible orders or 100 reviewed tickets in each week for the relevant signal. Once a trigger persists for both weeks, check for broken data feeds and start the indicated retraining run if the change is genuine.

| Weekly signal | Baseline | Trigger for retraining | Model to retrain |
| --- | --- | --- | --- |
| Share of delivered orders with a refund request after the reporting window closes | 427/4,000 (10.675%) | Absolute change of at least 3 percentage points | Refund classifier with newly labeled orders |
| 90th percentile of actual delivery minutes minus promised ETA | 28 minutes | Absolute change of at least 10 minutes | Refund classifier with recent delivery patterns and outcomes |
| Share of each human-reviewed ticket category | 150/900 per category (16.67%) | Any category shifts by at least 8 percentage points | Ticket classifier with newly reviewed examples across all six classes |

Before releasing a replacement, compare it with the current version on a separate, newer sample. Check refund cost, recall and city-tier gaps for risk models, or macro-F1 and per-category recall for ticket classifiers. Require human approval and retain the prior version for rollback.

## Versioning

The repository currently tracks the sample datasets and fitted models in Git. The following split is recommended as the project grows. DVC is not configured here.

| Store | Artifacts | Why |
| --- | --- | --- |
| Git | Source code, API schemas, tests, prompts, handbook text, dependency specifications, notebooks, reports, [model registry](models/model_registry.md) and DVC pointer files | Review changes to logic, policy and experiment settings alongside the commit that references each data snapshot. |
| DVC or equivalent | Raw order and ticket CSVs, cleaned and engineered tables, customer segments, policy vectors, fitted pipelines, segmenter and ticket model weights | Keep large generated files and binary models together by version without adding each copy to Git history. |

The same training script can fit different encoders, segments and decision trees when input rows or refund labels change. A seed cannot reconstruct missing records. For each release, record the Git commit, data and model hashes, split and seeds, package versions, MiniLM revision, policy version and decision threshold. Restore the matching segment lookup and policy store with the model.

## Responsible AI checklist

| Item | Status | Evidence or remaining gap |
| --- | --- | --- |
| Data representativeness | not met | The [synthetic generator](src/generate_data.py) uses templated tickets and a limited city mix. No comparison with live traffic exists. |
| Missing data and outliers handled | met | The [data audit](docs/data_audit.md) and [cleaning code](src/data.py) document median rating and mean age imputation, duplicate removal and a high-value flag for retained outliers. |
| Bias evaluated on all groups | not met | [Part B](docs/modelling_report.md) evaluates city tier only. Age, membership and intersecting groups remain untested. |
| Stability under cross-validation | not met | [Part B](docs/modelling_report.md) reports five-fold ROC AUC and standard deviations for untuned models. Only the mean average precision is reported for the tuned champion, so its variation across folds is unknown. |
| Explainability | not met | [Feature importance](docs/modelling_report.md#random-forest-permutation-importance) covers the random forest. The served XGBoost model lacks an equivalent analysis and per-order explanations. |
| Privacy | not met | The [API session limits](docs/api_log.md#validation-and-session-limits) document missing authentication and expiry. Traces can reveal order details. |
| Human oversight for high-risk decisions | met | [P12](data/raw/policies.md#p12---escalation) and the [model card](#model-card) require review before a flagged rejection. The demo cannot execute refunds or denials. |
| Continuous monitoring | not met | [Monitoring and retraining](#monitoring-and-retraining) defines triggers, but automated checks and alerts have yet to be deployed. |

