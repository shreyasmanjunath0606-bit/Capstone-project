import re
import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import pandas as pd

def clean_text(s: str) -> list[str]:
    text = s.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"\border\s+#?[a-z]*\d+\b", " ", text)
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