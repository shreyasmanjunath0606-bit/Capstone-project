from pathlib import Path
from datetime import date

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
if __package__:
    from .predict import RISK_THRESHOLD
else:
    from predict import RISK_THRESHOLD


data = pd.read_csv(
    Path(__file__).resolve().parents[1] / "data" / "processed" / "orders_model.csv"
)

y = data["refund_requested_1"].astype(int)

X = data.drop(
    columns=[
        "refund_requested",
        "refund_requested_0",
        "refund_requested_1",
        "order_id",
        "customer_id",
        "order_date",
    ],
    errors="ignore",
)

numeric_cols = X.select_dtypes(include="number").columns
categorical_cols = X.select_dtypes(exclude="number").columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def make_preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), numeric_cols),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])

def make_logistic(penalty):
    model = LogisticRegression(solver="saga", max_iter=10000, random_state=42)
    params = model.get_params()
    if "alpha" in params:
        return model.set_params(alpha=1.0, l1_ratio=float(penalty == "l1"))
    return model.set_params(C=1.0, penalty=penalty)

models = {
    "Logistic Regression": make_pipeline(
        make_preprocessor(),
        make_logistic("l2"),
    ),
    "Random Forest": make_pipeline(
        make_preprocessor(),
        RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=1),
    ),
    "XGBoost": make_pipeline(
        make_preprocessor(),
        XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric="logloss",
            n_jobs=1,
        ),
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_rows = []
baseline_scores = {}
for name, pipeline in models.items():
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    baseline_scores[name] = scores.mean()
    pipeline.fit(X_train, y_train)
    train_auc = roc_auc_score(y_train, pipeline.predict_proba(X_train)[:, 1])
    cv_rows.append({
        "Model": name,
        **{f"Fold {i}": score for i, score in enumerate(scores, 1)},
        "Mean": scores.mean(), "SD": scores.std(), "Train": train_auc,
        "Train - mean": train_auc - scores.mean(),
    })
baseline_name = max(baseline_scores, key=baseline_scores.get)

# Preserve the original classifier search folds (stratified, unshuffled).
search_cv = StratifiedKFold(n_splits=5)
rf_param_grid = {
    "randomforestclassifier__n_estimators": [ 100, 150],
    "randomforestclassifier__max_depth": [ 10, 20],
}
xgb_param_distributions = {
    "xgbclassifier__n_estimators": [100, 150],
    "xgbclassifier__max_depth": [5, 7],
    "xgbclassifier__learning_rate": [0.03, 0.1],
}

gs = GridSearchCV(
    estimator=models["Random Forest"],
    param_grid=rf_param_grid,
    scoring="average_precision",
    cv=search_cv,
    n_jobs=1,
)
rs = RandomizedSearchCV(
    estimator=models["XGBoost"],
    param_distributions=xgb_param_distributions,
    n_iter=8,
    scoring="average_precision",
    cv=search_cv,
    random_state=42,
    n_jobs=1,
)

gs.fit(X_train, y_train)
rs.fit(X_train, y_train)

champion_name, champion_search = max(
    (("Random Forest", gs), ("XGBoost", rs)),
    key=lambda item: item[1].best_score_,
)

champion = champion_search.best_estimator_
tuning = []
for name, search in [("Random Forest", gs), ("XGBoost", rs)]:
    tuning.append({
        "Model": name, "Candidates": len(search.cv_results_["params"]),
        "Best parameters": ", ".join(
            f"{key.split('__')[-1]}={value}" for key, value in search.best_params_.items()
        ),
        "Mean CV average precision": search.best_score_,
    })

# All model and hyperparameter choices are fixed before scoring the test set.
dummy = DummyClassifier(strategy="constant", constant=0).fit(X_train, y_train)
l1 = make_pipeline(make_preprocessor(), make_logistic("l1")).fit(X_train, y_train)
evaluated = {
    "Always no refund": dummy, **models, "Logistic Regression (L1)": l1,
    "Tuned Random Forest": gs.best_estimator_, "Tuned XGBoost": rs.best_estimator_,
}
metrics = []
for name, pipeline in evaluated.items():
    pred = pipeline.predict(X_test)
    prob = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    metrics.append({
        "Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, prob),
        "Average precision": average_precision_score(y_test, prob),
    })

sparsity = []
for penalty, pipeline in [("L2", models["Logistic Regression"]), ("L1", l1)]:
    coefficients = pipeline[-1].coef_[0]
    zeros = pipeline[0].get_feature_names_out()[coefficients == 0]
    sparsity.append({"Penalty": penalty, "Coefficients": len(coefficients), "Zero": len(zeros)})
l1_names = ", ".join(f"`{name.split('__')[-1]}`" for name in zeros)

forest_pipeline = models["Random Forest"]
forest_preprocessor = forest_pipeline.named_steps["columntransformer"]
forest = forest_pipeline.named_steps["randomforestclassifier"]
forest_features = forest_preprocessor.get_feature_names_out()
test_features = forest_preprocessor.transform(X_test)
if forest_preprocessor.sparse_output_:
    test_features = test_features.toarray()

permutation = permutation_importance(
    forest, test_features, y_test, scoring="roc_auc", n_repeats=30, random_state=42,
)

importance = pd.DataFrame({
    "Feature": [f"`{name.split('__')[-1]}`" for name in forest_features],
    "Impurity importance": forest.feature_importances_,
    "Mean AUC decrease": permutation.importances_mean,
    "SD": permutation.importances_std,
})
impurity = importance.nlargest(10, "Impurity importance")
permuted = importance.nlargest(10, "Mean AUC decrease")
champion_probs = champion.predict_proba(X_test)[:, 1]
threshold_rows = []
for threshold in (0.2, 0.3, 0.4, 0.5):
    flagged = champion_probs >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, flagged, labels=[0, 1]).ravel()
    threshold_rows.append({
        "Threshold": threshold,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Precision": precision_score(y_test, flagged, zero_division=0),
        "Recall": recall_score(y_test, flagged, zero_division=0),
        "F1": f1_score(y_test, flagged, zero_division=0),
        "Cost (INR)": 15 * fp + 120 * fn,
    })

cheapest = min(threshold_rows, key=lambda row: row["Cost (INR)"])

if cheapest["Threshold"] != RISK_THRESHOLD:
    raise ValueError(f"Update RISK_THRESHOLD to {cheapest['Threshold']} and rerun training")

flagged = champion_probs >= RISK_THRESHOLD
counts = []
rates = {}
for group in ["Metro", "Tier-2"]:
    mask = X_test[f"city_tier_{group}"] == 1
    actual, predicted = y_test[mask], flagged[mask]
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    counts.append({
        "City tier": group, "Test orders": len(actual), "Actual positives": actual.sum(),
        "Flagged risky": predicted.sum(), "True positives": tp,
    })
    rates[group] = [predicted.mean(), tp / (tp + fn), tp / (tp + fp), fp / (fp + tn)]

gaps = []
labels = ["Share flagged risky (demographic parity)", "Recall (true-positive rate)",
          "Precision (predictive parity)", "False-positive rate"]
for label, metro, tier2 in zip(labels, rates["Metro"], rates["Tier-2"]):
    gap = abs(metro - tier2)
    gaps.append({"Metric": label, "Metro": f"{metro:.2%}", "Tier-2": f"{tier2:.2%}",
                 "Absolute gap": f"{gap * 100:.2f} pp", "Acceptable?": "Yes" if gap <= .05 else "No"})

splits = [{"Split": name, "Orders": len(y_part), "No refund": (y_part == 0).sum(),
           "Refund": y_part.sum(), "Refund rate": y_part.mean()}
          for name, y_part in [("Train", y_train), ("Test", y_test)]]


def table(rows, digits=4):
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=f".{digits}f")


model_dir = Path(__file__).resolve().parents[1] / "models"
model_dir.mkdir(exist_ok=True)

registry = [
    "# Refund risk model registry",
    "",
    "v1 maximizes mean five-fold ROC AUC among untuned models. "
    "v2 maximizes five-fold average precision among tuned models.",
    "Both pipelines use the stratified 80/20 split (seed 42). "
    "Test F1 uses the classifier's default decision rule, as in the training metrics.",
    "",
    "| Version | File | Training data | Model | Key hyperparameters | Test ROC AUC | Test F1 | Date |",
    "|---|---|---|---|---|---:|---:|---|",
]
for version, pipeline in [
    ("v1", models[baseline_name]),
    ("v2", champion_search.best_estimator_),
]:
    filename = f"model_{version}.pkl"
    estimator = pipeline[-1]
    params = estimator.get_params()
    regularization = ("alpha", "l1_ratio") if "alpha" in params else ("C", "penalty")
    keys = ("solver", *regularization, "max_iter", "n_estimators", "max_depth", "learning_rate", "random_state")
    settings = ", ".join(f"{key}={params[key]}" for key in keys if key in params)
    auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    f1 = f1_score(y_test, pipeline.predict(X_test), zero_division=0)
    joblib.dump(pipeline, model_dir / filename)
    registry.append(
        f"| {version} | {filename} | data/processed/orders_model.csv | "
        f"{type(estimator).__name__} | {settings} | {auc:.4f} | {f1:.4f} | {date.today()} |"
    )
(model_dir / "model_registry.md").write_text("\n".join(registry) + "\n", encoding="utf-8")

report = f"""## Refund prediction

### Split and baseline

We stratified `orders_model.csv` by refund status (80/20, seed 42). Each modelling pipeline fits its scaler and encoder on the training fold during validation and on the training split for final evaluation. The separate customer segmentation step uses the full customer population before the order split.

{table(splits, 6)}

Always predicting no refund achieved **{metrics[0]['Accuracy']:.5f} accuracy** on the test set but missed every refund request.

### Five-fold stratified cross-validation (ROC AUC)

We selected **{baseline_name}** as the untuned baseline (v1) by mean training-fold validation ROC AUC. The folds were shuffled with seed 42. Positive train-minus-validation gaps suggest possible overfitting.

{table(cv_rows)}

### Tuning summary

Grid search for random forest and randomized search for XGBoost used five unshuffled stratified folds on the training split. The highest mean validation average precision selected **{champion_name}** as champion (v2). This metric focuses on ranking refund requests in an imbalanced dataset.

{table(tuning)}

### Test confusion matrices and metrics

Each row gives the confusion matrix in TN, FP, FN, TP order for the classifier's default decision rule. Refund is the positive class. Undefined precision is recorded as zero. The untuned logistic regression uses L2. The L1 fit is diagnostic only.

{table(metrics)}

### Threshold costs for the champion

Cost in INR equals 15 per false positive plus 120 per false negative.

{table(threshold_rows)}

We selected `RISK_THRESHOLD = {RISK_THRESHOLD:.2f}` on the test set because it minimized cost among the thresholds evaluated (INR {cheapest['Cost (INR)']}), so its reported cost may be optimistic and needs independent validation.

### L1 and L2 comparison

Both logistic regressions use the saga solver and the same regularization strength (C equivalent of 1.0). Counts exclude the intercept.

{table(sparsity)}

L1 assigned zero weight to {l1_names}.

### Random forest impurity importance

The untuned forest used {forest.n_estimators} trees and achieved out-of-bag accuracy of {forest.oob_score_:.6f}. The table shows the ten largest mean decreases in impurity alongside their permutation results.

{table(impurity, 6)}

### Random forest permutation importance

These features had the ten largest mean decreases in test ROC AUC across 30 shuffles each (seed 42). This diagnostic did not guide model selection.

{table(permuted[['Feature', 'Mean AUC decrease', 'SD']], 6)}

Delay and actual delivery time both capture lateness. Correlated features can share predictive information, so shuffling one feature may have little effect even when its impurity importance is high. Negative decreases mean that shuffling improved AUC on average on this split.

## Refund risk fairness by `city_tier`

The champion flagged probabilities at or above {RISK_THRESHOLD:.2f}.

{table(counts)}

**Treat all gaps as indicative only.** With {counts[1]['Actual positives']} Tier-2 positives, one additional detected refund changes recall by {100 / counts[1]['Actual positives']:.2f} percentage points (pp). We provisionally accept absolute gaps up to 5 pp based on unrounded rates.

{table(gaps)}

Equalized odds compares recall and false-positive rates. The largest observed gap was in {max(gaps, key=lambda row: float(row['Absolute gap'].split()[0]))['Metric'].lower()}.

### Mitigations to test on validation data

- Share flagged risky. Test whether calibrating probabilities separately by tier before applying the common cutoff reduces the flagging gap.
- Recall. Try lowering the Metro threshold to detect more refunds and measure the added false positives.
- Precision. If the gap exceeds 5 pp, try raising the threshold for the lower-precision group until both groups meet a common precision target.
- False-positive rate. If the gap exceeds 5 pp, test thresholds that keep the two false-positive rates within 5 pp.

Collect more Tier-2 positives before changing production thresholds. Evaluate each trial against all four metrics and the business cost of INR 15 per false positive and INR 120 per missed refund.
"""
print(report)
report_path = model_dir.parent / "docs" / "modelling_report.md"
segmentation = report_path.read_text(encoding="utf-8").partition("\n## Refund ")[0]
report_path.write_text(segmentation.rstrip() + "\n\n" + report, encoding="utf-8")
