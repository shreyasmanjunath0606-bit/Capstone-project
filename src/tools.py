import re

import pandas as pd

if __package__:
    from .predict import ROOT, RISK_THRESHOLD, predict_one
    from .rag import retrieve
else:
    from predict import ROOT, RISK_THRESHOLD, predict_one
    from rag import retrieve

data = pd.read_csv(ROOT / "data" / "processed" / "orders_clean.csv")


def _find_order(order_id):
    if not isinstance(order_id, str) or not re.fullmatch(r"ORD[0-9]{6}", order_id.upper()):
        return None
    rows = data[data["order_id"] == order_id.upper()]
    return None if rows.empty else rows.iloc[0].to_dict()


def get_order_details(order_id=None):
    """Return order details and nonnegative delay, or an error for an invalid or unknown ID."""
    order = _find_order(order_id)
    if order is None:
        return {"error": "Order not found"}

    return {
        "order id": order["order_id"],
        "city": order["city"],
        "payment mode": order["payment_mode"],
        "actual delivery min": order["actual_delivery_min"],
        "promised eta min": order["promised_eta_min"],
        "delay min": max(0, int(order["actual_delivery_min"] - order["promised_eta_min"])),
        "order value": order["order_value_inr"],
        "membership level": order["membership_level"]
    }


def check_delay_compensation(order_id=None):
    """Calculate late delivery compensation under policy P01."""
    order = get_order_details(order_id)
    if "error" in order:
        return order

    delay = order["delay min"]
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "delay min": delay,
        "compensation inr": amount,
        "policy id": "P01",
    }


def predict_refund_risk(order_id=None):
    """Score a cleaned order with the Part A refund model."""
    order = _find_order(order_id)
    if order is None:
        return {"error": "Order not found"}

    probability = predict_one(order)
    return {
        "risk_probability": probability,
        "predicted_risky": probability >= RISK_THRESHOLD,
    }


def search_policy(query: str) -> list[dict]:
    """Return the three highest-scoring policy sections from Part D."""
    return retrieve(query, k=3)

