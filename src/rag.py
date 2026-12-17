import json
import re
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SECTION_STORE = ROOT / "data" / "processed" / "policy_sections.json"


SECTION_PATTERN = re.compile(
    r"(?m)^(?:#{1,6}\s*)?(P(?:0[1-9]|1[0-2]))\b[^\n]*\n([\s\S]*?)(?=^(?:#{1,6}\s*)?P(?:0[1-9]|1[0-2])\b|\Z)"
)


def chunk_by_policy_section(handbook_text: str) -> list[dict]:
    chunks = []
    for match in SECTION_PATTERN.finditer(handbook_text):
        policy_id = match.group(1)
        # Reconstruct full line header + body so the policy ID stays with the chunk
        full_header = match.group(0).splitlines()[0].strip()
        body = match.group(2).strip()
        chunk_text = f"{full_header}\n{body}".strip() if body else full_header

        chunks.append({
            "policy_id": policy_id,
            "text": chunk_text,
        })

    return chunks

def chunk_fixed_size(handbook_text: str, chunk_size: int = 200) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    return [
        handbook_text[i : i + chunk_size]
        for i in range(0, len(handbook_text), chunk_size)
    ]

def cosine_sim(a, b) -> float:
    """Compute cosine similarity for two vectors."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    magnitude_product = np.linalg.norm(a) * np.linalg.norm(b)
    if magnitude_product == 0:
        return 0.0
    return float(np.dot(a, b) / magnitude_product)


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def retrieve(query: str, k: int = 3, store: str | Path = SECTION_STORE) -> list[dict]:
    """Load a JSON section store and return the highest-scoring chunks."""
    if k < 0:
        raise ValueError("k must be nonnegative.")
    if k == 0:
        return []
    chunks = json.loads(Path(store).read_text(encoding="utf-8"))
    if not chunks:
        return []
    query_vector = _encoder().encode(query)
    results = [
        {
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": cosine_sim(query_vector, chunk["vector"]),
        }
        for chunk in chunks
    ]
    return sorted(results, key=lambda result: result["score"], reverse=True)[:k]


QUESTIONS = ["My food reached after an hour, do I get anything for the wait?",
                 "How long until the money is back in my bank account after cancelling?",
                 "They forgot to include my raita",
                 "The biryani was stone cold and soggy when it arrived",
                 "Amount debited from my UPI but the order did not go through",
                 "Can I pay by cash for a 3000 rupee order?",
                 "I changed my mind right after placing the order, any charge?",
                 "Can I use two coupons together?",
                 "I got a new SIM and need to update my registered number",
                 "The app freezes whenever I open the cart",
                 "Do Gold members pay delivery fee on small orders?",
                 "Nobody solved my issue for three days, who do I talk to?"]


def keyword_score(query: str, chunk: str) -> int:
    """Count distinct non-stop query words present as whole words in the chunk."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    query_words = set(re.findall(r"\b\w+\b", query.lower())) - ENGLISH_STOP_WORDS
    chunk_words = set(re.findall(r"\b\w+\b", chunk.lower()))
    return len(query_words & chunk_words)


def print_evaluation(policies, section_chunks, section_embeddings, fixed_chunks, fixed_embeddings):
    section_ids = [chunk["policy_id"] for chunk in section_chunks]
    spans = [(m.group(1), m.start(), m.end()) for m in SECTION_PATTERN.finditer(policies)]
    # Fixed chunks are the original contiguous slices, so their offsets are cumulative.
    overlaps = []
    offset = 0
    for chunk in fixed_chunks:
        end = offset + len(chunk)
        overlaps.append({pid for pid, start, stop in spans if offset < stop and start < end})
        offset = end

    hits = {name: [0, 0] for name in ("Semantic sections", "Semantic fixed-size", "Keyword sections")}
    print("| # | Question | Correct | Semantic sections | Semantic fixed-size | Keyword sections |")
    print("| ---: | --- | --- | --- | --- | --- |")
    query_vectors = _encoder().encode(QUESTIONS)
    for number, (question, vector) in enumerate(zip(QUESTIONS, query_vectors, strict=True), 1):
        correct = f"P{number:02d}"
        rankings = (
            sorted(range(len(section_chunks)), key=lambda i: cosine_sim(vector, section_embeddings[i]), reverse=True),
            sorted(range(len(fixed_chunks)), key=lambda i: cosine_sim(vector, fixed_embeddings[i]), reverse=True),
            sorted(range(len(section_chunks)), key=lambda i: keyword_score(question, section_chunks[i]["text"]), reverse=True),
        )
        section_labels = [{pid} for pid in section_ids]
        for counts, ranking, labels in zip(hits.values(), rankings, (section_labels, overlaps, section_labels), strict=True):
            for j, k in enumerate((1, 3)):
                counts[j] += any(correct in labels[i] for i in ranking[:k])
        section_top, fixed_top, keyword_top = (ranking[0] for ranking in rankings)
        shared = ", ".join(sorted(overlaps[fixed_top]))
        print(f"| {number} | {question} | {correct} | {section_ids[section_top]} | F{fixed_top + 1:02d} ({shared}) | {section_ids[keyword_top]} |")

    print("\n| Method | hit@1 | hit@3 |")
    print("| --- | ---: | ---: |")
    for name, counts in hits.items():
        scores = [f"{n}/{len(QUESTIONS)} ({n / len(QUESTIONS):.1%})" for n in counts]
        print(f"| {name} | {scores[0]} | {scores[1]} |")


def main():
    from sklearn.metrics.pairwise import cosine_similarity

    policies = (ROOT / "data" / "raw" / "policies.md").read_text(encoding="utf-8")
    section_chunks = chunk_by_policy_section(policies)
    fixed_chunks = chunk_fixed_size(policies)
    st = _encoder()
    section_embeddings = st.encode([chunk["text"] for chunk in section_chunks])
    fixed_embeddings = st.encode(fixed_chunks)
    print(section_embeddings.shape)
    print(fixed_embeddings.shape)

    expected = cosine_similarity(section_embeddings)
    pairs = list(combinations(range(len(section_embeddings)), 2))
    if len(pairs) < 20:
        raise ValueError("Verification requires at least 20 vector pairs.")
    max_difference = max(
        abs(cosine_sim(section_embeddings[i], section_embeddings[j]) - float(expected[i, j]))
        for i, j in pairs
    )
    print(f"Checked {len(pairs)} pairs. Largest absolute difference: {max_difference:.9e}")
    if max_difference > 1e-6:
        raise AssertionError("Manual cosine similarity differs from scikit-learn by more than 1e-6.")

    entries = [
        {"chunk_id": chunk["policy_id"], "text": chunk["text"], "vector": vector.tolist()}
        for chunk, vector in zip(section_chunks, section_embeddings, strict=True)
    ]
    SECTION_STORE.parent.mkdir(parents=True, exist_ok=True)
    SECTION_STORE.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(entries)} policy sections to {SECTION_STORE}")

    print_evaluation(policies, section_chunks, section_embeddings, fixed_chunks, fixed_embeddings)


if __name__ == "__main__":
    main()
