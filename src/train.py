import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score, roc_auc_score, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("D:\\AI_Projects\\capstone\\data\\processed\\orders_model.csv")
x = data.drop(columns = "refund_requested")
y = data["refund_requested"]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
y_train = scaler.transform(y_train)

data = pd.get_dummies(data, columns=["refund_requested"])

data.to_csv("D:\\AI_Projects\\capstone\\data\\processed\\orders_model.csv", index=False)

dummy = DummyClassifier(strategy="constant", constant=0)
dummy.fit(x_train, y_train)

y_pred = dummy.predict(x_test)
print("Dummy no-refund accuracy:", accuracy_score(y_test, y_pred))

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Logistic Regression accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC AUC Score:", roc_auc_score(y_test, y_pred))
