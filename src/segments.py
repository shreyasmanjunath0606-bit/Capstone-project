import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]
REFUND_COL = "refund_requested"

def customer_level(df):
    df = df.copy()
    customer_level_table = (
        df.groupby("customer_id", as_index=False)
        .agg({
            "orders_last_90d": "max",
            "avg_order_value_inr": "mean",
            "customer_tenure_days": "max",
        })
    )
    output_path = PROJECT_ROOT / "data" / "processed" / "customer_level_table.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    customer_level_table.to_csv(output_path, index=False)
    return customer_level_table


def k_means_clustering(df):
    max_k = min(6, len(df) - 1)
    if max_k < 2:
        raise ValueError("At least three customer rows are required to evaluate K from 2 to 6.")

    rows = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(df)
        rows.append({
            "K": k,
            "inertia": round(km.inertia_, 2),
            "silhouette_score": round(silhouette_score(df, labels), 4),
        })

    metrics_df = pd.DataFrame(rows)
    best_k = int(metrics_df.loc[metrics_df["silhouette_score"].idxmax(), "K"])
    return metrics_df, best_k


def build_profile_table(customer_df: pd.DataFrame, orders_model_df: pd.DataFrame) -> pd.DataFrame:
    """Compute customer count, feature means, and order-level refund rate per segment."""
    cust_profile = (
        customer_df.groupby("segment", as_index=False)
        .agg(
            num_customers=("customer_id", "nunique"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
    )

    refund_profile = (
        orders_model_df.groupby("segment", as_index=False)[REFUND_COL]
        .mean()
        .rename(columns={REFUND_COL: "order_refund_rate"})
    )

    profile = cust_profile.merge(refund_profile, on="segment", how="left")
    return profile.round(3)


def write_report(metrics_df: pd.DataFrame, chosen_k: int, profile_df: pd.DataFrame) -> None:
    """Save K-Means evaluation, justification, and segment profiles to docs/modelling_report.md."""
    report = f"""# Customer segmentation and refund risk modelling

## K-Means Evaluation (K = 2 to 6)

{metrics_df.to_markdown(index=False)}

## Choice of K = {chosen_k}

K = {chosen_k} had the highest silhouette score. Inertia measures cluster compactness and tends to decrease as K increases.

## Segment Profile Table

{profile_df.to_markdown(index=False)}
"""
    report_path = PROJECT_ROOT / "docs" / "modelling_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    print(report)
    if report_path.exists():
        _, marker, prediction = report_path.read_text(encoding="utf-8").partition("\n## Refund ")
        report += marker + prediction
    report_path.write_text(report, encoding="utf-8")


def main() -> None:
    # 1. Load order-level data and build customer-level table
    orders_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "orders_features.csv")
    customer_df = customer_level(orders_df)

    # 2. Standardise the three features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_df[FEATURES])

    # 3. Evaluate K = 2..6
    metrics_df, best_k = k_means_clustering(X_scaled)

    # Override chosen_k manually if you prefer a different K after checking the elbow
    chosen_k = best_k

    # 4. Fit final K-Means model
    final_kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    customer_df["segment_id"] = final_kmeans.fit_predict(X_scaled)

    # 5. Assign short business names (run once, inspect profile_df, then adjust names if needed)
    segment_names = {
        int(cluster_id): f"Segment {int(cluster_id) + 1}"
        for cluster_id in sorted(customer_df["segment_id"].unique())
    }
    customer_df["segment"] = customer_df["segment_id"].map(segment_names)

    # 6. Join segment back to order-level table
    customer_segments = customer_df[["customer_id", "segment"]]
    orders_model_df = orders_df.merge(
        customer_segments,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    if orders_model_df["segment"].isna().any():
        raise ValueError("Some orders could not be matched to a customer segment.")

    # 7. Build profile table and write modelling report
    profile_df = build_profile_table(customer_df, orders_model_df)
    write_report(metrics_df, chosen_k, profile_df)

    # 8. Save required outputs
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    pd.get_dummies(orders_model_df, columns=[REFUND_COL]).to_csv(
        processed_dir / "orders_model.csv", index=False
    )
    customer_segments.to_csv(processed_dir / "customer_segments.csv", index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": final_kmeans,
            "features": FEATURES,
            "segment_names": segment_names,
        },
        PROJECT_ROOT / "models" / "segmenter.pkl",
    )

    print(f"Done! Chosen K = {chosen_k}")
    print(profile_df.to_string(index=False))


if __name__ == "__main__":
    main()
