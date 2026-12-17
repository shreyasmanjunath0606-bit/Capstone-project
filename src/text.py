import re
import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_score,recall_score,f1_score,confusion_matrix
from sklearn.metrics import classification_report
from sentence_transformers import SentenceTransformer
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path


def clean_text(s: str) -> list[str]:
    text = s.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"\border\s+#?[a-z]*\d+\b", " ",text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()

stemmer = PorterStemmer()
def preprocess(s: str) -> list[str]:
    tokens = clean_text(s)
    filtered_tokens = [tok for tok in tokens if tok not in ENGLISH_STOP_WORDS]
    return [stemmer.stem(tok) for tok in filtered_tokens]

text_data = pd.read_csv("D:\\AI_Projects\\capstone\\data\\raw\\tickets.csv")
texts = []
for text in text_data["ticket_text"]:
    a = preprocess(text)
    texts.append(a)

print(texts)
def tfidf_manual(corpus, doc_index, term):
    count_of_term = 0
    for word in corpus[doc_index]:
        if word == term:
            count_of_term = count_of_term + 1
        else:
            continue

    term_frequency = count_of_term/len(corpus[doc_index])
    doc_with_term = 0
    for set in corpus:
        if term in set:
            doc_with_term = doc_with_term + 1
    idf = np.log(len(texts)/doc_with_term)
    print(f"TF = {term_frequency}\nIDF = {idf}")
    score = term_frequency*idf
    return term_frequency,idf,score
doc_index = 0
tf, idf, score = tfidf_manual(texts, doc_index, "refund")
print(f"refund: TF = {tf:.4f}, IDF = {idf:.4f}, TF-IDF = {score:.4f}")

unique_terms = set(texts[doc_index])
ranked = sorted(
    ((term, tfidf_manual(texts, doc_index, term)[2]) for term in unique_terms),
    key=lambda item: (-item[1], item[0]),
)

for rank, (term, score) in enumerate(ranked[:5], start=1):
    print(f"{rank}. {term}: {score:.4f}")

x_train,x_test,y_train,y_test = train_test_split(text_data["ticket_text"],text_data["category"],test_size=0.2,random_state=42)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        tokenizer=preprocess,
        token_pattern=None,
        lowercase=False,
    )),
    ("classifier", LogisticRegression()),
])
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
precision = precision_score(y_pred,y_test,average="macro",zero_division=0)
recall = recall_score(y_pred,y_test,average="macro",zero_division=0)
f1 = f1_score(y_pred,y_test,average="macro",zero_division=0)
confusion_ma = confusion_matrix(y_pred,y_test,labels=model.classes_)
print(f"Precision Score: {precision}\nRecall Score: {recall}\nF1 Score: {f1}\nConfusion Matrix:\n{confusion_ma}")

st = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
encoded_sentences = st.encode(text_data["ticket_text"].tolist())
print(encoded_sentences.shape)



class TicketClassifier(nn.Module):
    def __init__(self, input_dim=900):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, 256)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(256, 64)
        self.relu2 = nn.ReLU()
        self.layer3 = nn.Linear(64, 6)

    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))
        return self.layer3(x)




X_train = st.encode(x_train.tolist(), convert_to_tensor=True).clone()
X_test = st.encode(x_test.tolist(), convert_to_tensor=True)

label_encoder = LabelEncoder()
targets = torch.tensor(label_encoder.fit_transform(y_train), dtype=torch.long)

torch.manual_seed(42)
model = TicketClassifier(input_dim=X_train.shape[1])
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

model.train()
for epoch in range(1, 101):
    optimizer.zero_grad()
    train_logits = model(X_train)
    loss = criterion(train_logits, targets)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Training loss {loss.item():.6f}")



model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    probabilities = test_logits.softmax(dim=1)
    predicted_ids = test_logits.argmax(dim=1).numpy()

predicted_categories = label_encoder.inverse_transform(predicted_ids)
classes = label_encoder.classes_
print(classification_report(y_test, predicted_categories, labels=classes, digits=6, zero_division=0))
print("MLP confusion matrix (rows actual, columns predicted):")
print(confusion_matrix(y_test, predicted_categories, labels=classes))

weights_path = Path(__file__).resolve().parents[1] / "models" / "ticket_mlp_v1.pt"
weights_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), weights_path)
print(f"Saved MLP weights to {weights_path}")
