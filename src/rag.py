import re
from itertools import combinations
from pathlib import Path

import numpy as np


def chunk_by_policy_section(handbook_text: str) -> list[dict]:
    # Matches policy IDs P01 through P12 at the start of a line (optional markdown heading or punctuation)
    pattern = re.compile(
        r"(?m)^(?:#{1,6}\s*)?(P(?:0[1-9]|1[0-2]))\b[^\n]*\n([\s\S]*?)(?=^(?:#{1,6}\s*)?P(?:0[1-9]|1[0-2])\b|\Z)"
    )

    chunks = []
    for match in pattern.finditer(handbook_text):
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


def main():
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    with open("D:\\AI_Projects\\capstone\\data\\raw\\policies.md","r") as f:
        policies = f.read()

    print(chunk_fixed_size(policies)[1:4])
    with open("D:\\AI_Projects\\capstone\\docs\\rag_report.md","w") as f:
        f.write(f"Chunks of section chunker: {len(chunk_by_policy_section(policies))}\nChunks of fixed-size chunker: {len(chunk_fixed_size(policies))}\n")
        f.write(f"3 chunks from fixed size chunking :{chunk_fixed_size(policies)[1:4]}\nThese three chunks Begin or end with the middle of a word, breaking the word into two parts in two different chunks. This leads to a loss of the meaning of that word. ")

    section_chunks = chunk_by_policy_section(policies)
    fixed_chunks = chunk_fixed_size(policies)
    st = SentenceTransformer("all-MiniLM-L6-v2")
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


if __name__ == "__main__":
    main()
