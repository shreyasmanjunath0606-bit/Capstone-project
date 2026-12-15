# Refund risk model registry

v1 maximizes mean five-fold ROC AUC among untuned models. v2 maximizes five-fold average precision among tuned models.
Both pipelines use the stratified 80/20 split (seed 42). Test F1 uses the classifier's default decision rule, as in the training metrics.

| Version | File | Training data | Model | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | model_v1.pkl | data/processed/orders_model.csv | LogisticRegression | solver=saga, alpha=1.0, l1_ratio=0.0, max_iter=10000, random_state=42 | 0.7820 | 0.3429 | 2026-12-15 |
| v2 | model_v2.pkl | data/processed/orders_model.csv | XGBClassifier | n_estimators=100, max_depth=5, learning_rate=0.03, random_state=42 | 0.7667 | 0.3429 | 2026-12-15 |
