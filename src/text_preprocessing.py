import re

from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

lemmatizer = WordNetLemmatizer()
WORDNET_POS = {"J": "a", "N": "n", "R": "r", "V": "v"}


def clean_text(s: str) -> list[str]:
    text = s.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\border\s+#?[a-z]*\d+\b", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()


def preprocess(s: str) -> list[str]:
    tokens = clean_text(s)
    return [
        lemmatizer.lemmatize(token, WORDNET_POS.get(tag[0], "n"))
        for token, tag in pos_tag(tokens)
        if token not in ENGLISH_STOP_WORDS
    ]
