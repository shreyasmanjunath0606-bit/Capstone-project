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
from sklearn.model_selection import train_test_split,StratifiedKFold, cross_val_score, GridSearchCV,RandomizedSearchCV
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

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_cols),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

dummy = make_pipeline(
    preprocessor,
    DummyClassifier(strategy="constant", constant=0),
)
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
print("Dummy no-refund accuracy:", accuracy_score(y_test, dummy_pred))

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
        RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=-1),
    ),
    "XGBoost": make_pipeline(
        make_preprocessor(),
        XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
baseline_scores = {}

for name, pipeline in models.items():
    cv_scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )

    baseline_scores[name] = cv_scores.mean()
    pipeline.fit(X_train, y_train)

    train_auc = roc_auc_score(
        y_train, pipeline.predict_proba(X_train)[:, 1]
    )
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    gap = train_auc - cv_scores.mean()

    rows.append({
        "Model": name,
        "Test precision": precision_score(y_test, y_pred, zero_division=0),
        "Test recall": recall_score(y_test, y_pred, zero_division=0),
        "Test F1": f1_score(y_test, y_pred, zero_division=0),
        "Test ROC AUC": roc_auc_score(y_test, y_prob),
        "Train ROC AUC": train_auc,
        "CV ROC AUC (mean ± std)": f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}",
        "Train-CV gap": f"{gap:+.3f} ({gap * 100:+.1f} pp)",
        "Overfitting indication": (
            "Potential overfit" if gap > 0 else "No positive gap"
        ),
    })

results = pd.DataFrame(rows).round(3)
print(results.to_markdown(index=False))

l2_pipeline = models["Logistic Regression"]
logistic_preprocessor = l2_pipeline.named_steps["columntransformer"]
l2 = l2_pipeline.named_steps["logisticregression"]
l1 = make_logistic("l1")
l1.fit(logistic_preprocessor.transform(X_train), y_train)
logistic_features = logistic_preprocessor.get_feature_names_out()
print(f"\nLogistic regression sparsity (solver={l2.solver}, C equivalent=1.0)")
for penalty, model in (("L2", l2), ("L1", l1)):
    zero_mask = model.coef_[0] == 0
    print(f"{penalty} exactly zero coefficients: {zero_mask.sum()}/{zero_mask.size}")
print("L1 zero-weight features:", ", ".join(logistic_features[l1.coef_[0] == 0]))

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
top_indices = forest.feature_importances_.argsort()[::-1][:10]
importance_table = pd.DataFrame({
    "Feature": forest_features[top_indices],
    "Impurity importance": forest.feature_importances_[top_indices],
    "Test ROC AUC decrease (mean)": permutation.importances_mean[top_indices],
    "Test ROC AUC decrease (SD)": permutation.importances_std[top_indices],
})
print(f"\nRandom forest out-of-bag accuracy: {forest.oob_score_:.6f}")
print(importance_table.to_markdown(index=False, floatfmt=".6f"))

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
    cv=5,
    n_jobs=-1,
)
rs = RandomizedSearchCV(
    estimator=models["XGBoost"],
    param_distributions=xgb_param_distributions,
    n_iter=10,
    scoring="average_precision",
    cv=5,
    random_state=42,
    n_jobs=-1,
)

gs.fit(X_train, y_train)
rs.fit(X_train, y_train)

print(f"Grid search candidates: {len(gs.cv_results_['params'])}")
print(f"Randomized search candidates: {len(rs.cv_results_['params'])}")

for name, search in (("Random Forest", gs), ("XGBoost", rs)):
    tuned_model = search.best_estimator_
    test_predictions = tuned_model.predict(X_test)
    test_probabilities = tuned_model.predict_proba(X_test)[:, 1]
    print(f"\n{name} best parameters: {search.best_params_}")
    print(f"{name} best 5-fold CV average precision: {search.best_score_:.3f}")
    print(f"{name} test average precision: {average_precision_score(y_test, test_probabilities):.3f}")
    print(f"{name} test ROC AUC: {roc_auc_score(y_test, test_probabilities):.3f}")
    print(f"{name} test precision: {precision_score(y_test, test_predictions, zero_division=0):.3f}")
    print(f"{name} test recall: {recall_score(y_test, test_predictions, zero_division=0):.3f}")
    print(f"{name} test F1: {f1_score(y_test, test_predictions, zero_division=0):.3f}")

champion_name, champion_search = max(
    (("Random Forest", gs), ("XGBoost", rs)),
    key=lambda item: item[1].best_score_,
)
print(
    f"\nChampion by 5-fold CV average precision: {champion_name} "
    f"({champion_search.best_score_:.3f})"
)

champion_probs = champion_search.best_estimator_.predict_proba(X_test)[:, 1]

model_dir = Path(__file__).resolve().parents[1] / "models"
model_dir.mkdir(exist_ok=True)
baseline_name = max(baseline_scores, key=baseline_scores.get)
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

print(pd.DataFrame(threshold_rows).round(4).to_markdown(index=False))
cheapest = min(threshold_rows, key=lambda row: row["Cost (INR)"])
print(f"Lowest-cost threshold: {cheapest['Threshold']}")



flagged = champion_probs >= RISK_THRESHOLD

for group in ["Metro", "Tier-2"]:
    mask = X_test[f"city_tier_{group}"] == 1

    y_group = y_test[mask]
    pred_group = flagged[mask]

    tn, fp, fn, tp = confusion_matrix(
        y_group, pred_group, labels=[0, 1]
    ).ravel()

    print(f"\nGroup: {group}")
    print("Test orders:", len(y_group))
    print("Actual positives:", y_group.sum())
    print("Predicted risky:", pred_group.sum())
    print("True positives:", tp)
