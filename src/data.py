import pandas as pd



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
    file_path = "D:\AI_Projects\capstone\docs\data_audit.md"
    with open(file_path, 'w') as f:
        f.write(audit_summary.to_markdown())

audit_orders(read_orders("D:\\AI_Projects\\capstone\\data\\raw\\orders.csv"))