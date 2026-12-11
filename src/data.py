import pandas as pd
import numpy as np
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

def read_orders(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    return data

def read_tickets(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    return data

def audit_orders(orders: pd.DataFrame):
    shape = orders.shape
    information = orders.info()
    duplicates = orders.duplicated().sum()
    audit_results = orders.isnull().sum()
    description = orders.describe()
    audit_summary = pd.DataFrame({
        'Shape': [shape],
        'Information': [information],
        'Duplicates': [duplicates],
        'Missing Values': [audit_results],
        'Description': [description]
    })
    file_path = Path(r"D:\AI_Projects\capstone\docs\data_audit.md")

    if not file_path.exists() or file_path.stat().st_size == 0:
        file_path.write_text(audit_summary.to_markdown(), encoding="utf-8")

orders = read_orders("D:\\AI_Projects\\capstone\\data\\raw\\orders.csv")
audit_orders(orders)    

def explore(orders: pd.DataFrame):
    import numpy as np
    category = ["order_value_inr","delivery_distance_km","actual_delivery_min","restaurant_rating"]
    min = np.array([])
    max =np.array([])
    Q1 = np.array([])
    Q3 = np.array([])
    median = np.array([])
    i = 0
    for col in category:
        
        print(col.upper(),":")
        min = np.append(min, orders[col].min())
        Q1 = np.append(Q1, orders[col].quantile(0.25))
        median = np.append(median, orders[col].median())
        Q3 = np.append(Q3, orders[col].quantile(0.75))
        max = np.append(max, orders[col].max())
        print(f"MINIMUM:{min[i]}")
        print(f"Q1:{Q1[i]}")
        print(f"MEDIAN:{median[i]}")
        print(f"Q3:{Q3[i]}")
        print(f"MAXIMUM:{max[i]}")
        IRQ = Q3-Q1
        lower_limit = Q1 - 1.5*IRQ
        upper_limit = Q3 + 1.5*IRQ
        outliers = orders[col][(orders[col] < lower_limit[i]) | (orders[col] > upper_limit[i])].count()
        print(f"OUTLIERS COUNT:{outliers}\n")
        i += 1  
    

    print("The order_value_inr is highly skewed towards the left because the mean and the quantiles are much less than the maximum value. ")

def find_correlation(orders: pd.DataFrame):
    target = orders["refund_requested"].astype(float)
    features = orders.drop(columns="refund_requested").select_dtypes(include="number")
    correlation_matrix = features.corrwith(target).to_frame("refund_requested")
    print(correlation_matrix.abs().sort_values(by="refund_requested", ascending=False))

def refund_rate(orders: pd.DataFrame):
    rates = (
        orders.groupby(["city_tier", "payment_mode", "weather"])["refund_requested"].mean()
    )
    print(rates.to_string(float_format="{:.2%}".format))



file_path = Path(r"D:\AI_Projects\capstone\docs\eda_findings.md")

if not file_path.exists() or file_path.stat().st_size == 0:
    sections = [
        ("Exploratory Data Analysis Findings", explore),
        ("Correlation Analysis", find_correlation),
        ("Refund Rate Analysis", refund_rate),
    ]

    content = []

    for heading, analysis_function in sections:
        output = StringIO()

        with redirect_stdout(output):
            analysis_function(orders)

        content.append(
            f"## {heading}\n\n```text\n{output.getvalue().rstrip()}\n```\n\n"
        )

    file_path.write_text("".join(content), encoding="utf-8")
    