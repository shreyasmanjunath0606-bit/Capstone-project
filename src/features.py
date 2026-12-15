from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder

DUMMY_COLUMNS = ["city_tier", "cuisine_category", "payment_mode", "weather"]

def build_features(df):
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])

    df["order_month"] = df["order_date"].dt.month
    df["day_of_week"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = df["order_date"].dt.dayofweek >= 5
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"]/df["items_count"]
    df["distance_band"] = pd.cut(df["delivery_distance_km"], bins=[0,7,12, np.inf], labels=["Short", "Medium", "Long"])
    oe = OrdinalEncoder(categories=[["Basic", "Silver", "Gold"]])
    df["membership_level_code"] = oe.fit_transform(df[["membership_level"]])
    
    return pd.get_dummies(df, columns=DUMMY_COLUMNS, dtype=int)


if __name__ == "__main__":
    processed = Path(__file__).resolve().parents[1] / "data" / "processed"
    features = build_features(pd.read_csv(processed / "orders_clean.csv"))
    features.to_csv(processed / "orders_features.csv", index=False)

