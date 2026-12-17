from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    # Keep the saved tokenizer importable as src.text_preprocessing in script mode.
    import sys
    sys.path.insert(0, str(ROOT))

from src.text_preprocessing import clean_text, preprocess

WEIGHTS = ROOT / "models" / "ticket_mlp_v1.pt"
CATEGORIES = (
    "app_or_account", "food_quality", "late_delivery",
    "payment_failure", "refund_status", "wrong_or_missing_item",
)


def tfidf_manual(corpus, doc_index, term):
    document = corpus[doc_index]
    tf = document.count(term) / len(document) if document else 0.0
    df = sum(term in doc for doc in corpus)
    idf = np.log(len(corpus) / df) if df else 0.0
    return tf, idf, tf * idf


class TicketClassifier(nn.Module):
    def __init__(self, input_dim=384):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, 256)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(256, 64)
        self.relu2 = nn.ReLU()
        self.layer3 = nn.Linear(64, len(CATEGORIES))

    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))
        return self.layer3(x)


def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


@lru_cache(maxsize=1)
def _load_router():
    model = TicketClassifier()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return _encoder(), model.eval()


def classify_ticket(text: str) -> tuple[str, float]:
    """Return the predicted category and its uncalibrated softmax probability."""
    encoder, model = _load_router()
    with torch.inference_mode():
        features = encoder.encode([text], convert_to_tensor=True, show_progress_bar=False)
        confidence, index = model(features).softmax(dim=1)[0].max(dim=0)
    return CATEGORIES[index.item()], confidence.item()


def _evaluate(name, actual, predictions):
    print(name)
    print(classification_report(actual, predictions, labels=CATEGORIES, digits=6, zero_division=0))
    print("Confusion matrix (rows actual, columns predicted):")
    print(confusion_matrix(actual, predictions, labels=CATEGORIES))


def main():
    data = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv")
    texts = [preprocess(text) for text in data["ticket_text"]]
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

    x_train, x_test, y_train, y_test = train_test_split(
        data["ticket_text"], data["category"], test_size=0.2,
        random_state=42, stratify=data["category"],
    )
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
    _evaluate("TF-IDF + logistic regression", y_test, y_pred)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, WEIGHTS.with_name("ticket_tfidf_v1.pkl"))

    st = _encoder()
    X_train = st.encode(x_train.tolist(), convert_to_tensor=True).clone()
    X_test = st.encode(x_test.tolist(), convert_to_tensor=True)
    targets = torch.tensor([CATEGORIES.index(label) for label in y_train], dtype=torch.long)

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
        train_ids = model(X_train).argmax(dim=1).tolist()
        test_ids = model(X_test).argmax(dim=1).tolist()
    _evaluate("MiniLM + MLP (train)", y_train, [CATEGORIES[i] for i in train_ids])
    _evaluate("MiniLM + MLP", y_test, [CATEGORIES[i] for i in test_ids])

    torch.save(model.state_dict(), WEIGHTS)
    _load_router.cache_clear()


if __name__ == "__main__":
    main()
