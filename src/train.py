import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("D:\\AI_Projects\\capstone\\data\\processed\\orders_model.csv")
x = data.drop(columns = "refund_requested")
y = data["refund_requested"]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2, random_state=42)
data = pd.get_dummies(data, columns=["refund_requested"])

data.to_csv("D:\\AI_Projects\\capstone\\data\\processed\\orders_model.csv", index=False)