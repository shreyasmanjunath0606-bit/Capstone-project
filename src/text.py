import re
import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import pandas as pd
import numpy as np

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