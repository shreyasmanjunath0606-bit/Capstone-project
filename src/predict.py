from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .features import DUMMY_COLUMNS, build_features
else:
    from features import DUMMY_COLUMNS, build_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "v2"

# Flag refund probabilities at or above this cutoff (INR 15 per FP, INR 120 per FN).
RISK_THRESHOLD = 0.2


class UnknownCustomerError(ValueError):
    """The order cannot be scored without a customer segment."""


def load_model(version=MODEL_VERSION):
    """Load the fitted preprocessing and classifier pipeline for v1 or v2."""
    version = str(version).lower().removeprefix("v")
    if version not in {"1", "2"}:
        raise ValueError("Expected model version v1 or v2")
    return joblib.load(ROOT / "models" / f"model_v{version}.pkl")


def _probabilities(orders):
    model = load_model()
    segments = pd.read_csv(
        ROOT / "data" / "processed" / "customer_segments.csv", index_col="customer_id"
    )["segment"]
    features = build_features(orders)
    features["segment"] = orders["customer_id"].map(segments)
    if features["segment"].isna().any():
        raise UnknownCustomerError("Missing or unknown customer_id in customer_segments.csv lookup")

    # A single order produces only one dummy column per categorical field.
    expected = model.feature_names_in_
    prefixes = tuple(f"{field}_" for field in DUMMY_COLUMNS)
    missing = [c for c in expected if c not in features and not c.startswith(prefixes)]
    if missing:
        raise ValueError(f"Missing order fields: {missing}")
    inputs = features.reindex(columns=expected, fill_value=0)
    return model.predict_proba(inputs)[:, 1]


def predict_one(order_dict) -> float:
    """Return the champion's refund probability for one cleaned order."""
    return float(_probabilities(pd.DataFrame([order_dict]))[0])


def predict_batch(input_csv, output_csv) -> np.ndarray:
    """Write scored orders and return a 1-D array of probabilities in input order."""
    orders = pd.read_csv(input_csv)
    probabilities = _probabilities(orders).astype(float) if len(orders) else np.empty(0)
    orders["risk_probability"] = probabilities
    orders["predicted_risky"] = probabilities >= RISK_THRESHOLD
    orders.to_csv(output_csv, index=False)
    return probabilities
