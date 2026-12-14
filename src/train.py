import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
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

data = pd.read_csv(
    r"D:\AI_Projects\capstone\data\processed\orders_model.csv"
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

models = {
    "Logistic Regression": make_pipeline(
        make_preprocessor(),
        LogisticRegression(max_iter=1000, random_state=42),
    ),
    "Random Forest": make_pipeline(
        make_preprocessor(),
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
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

for name, pipeline in models.items():
    cv_scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )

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
