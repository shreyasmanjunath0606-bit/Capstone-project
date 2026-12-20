"""Conversation state for one customer support session."""
import re

if __package__:
    from .rag import _encoder, cosine_sim
else:
    from rag import _encoder, cosine_sim


MAX_CONTEXT_TOKENS = 150
ORDER = re.compile(r"\bORD[0-9]{6}\b", re.I)
WORD = r"[^\W\d_]+(?:[-'][^\W\d_]+)*"
# Allow capitalized surnames and multi-word cities without consuming the sentence.
NAME = re.compile(
    rf"(?i:\b(?:i am|my name is)\s+(?!(?:from|a|an|in|still|waiting|not|trying|having|very|looking|calling|unable)\b))"
    rf"({WORD}(?:\s+(?!From\b|And\b|I\b|My\b|ORD)(?=[A-Z]){WORD}){{0,2}})"
)
CITY = re.compile(
    rf"(?i:\bfrom\s+(?!(?:my|the|your|a|an|this|last|where|ord\d+)\b))"
    rf"({WORD}(?:\s+(?!And\b|I\b|My\b|ORD)(?=[A-Z]){WORD}){{0,2}})"
)


class Memory:
    """Keep full turns, extracted facts and embeddings for one conversation."""

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memory = []

    def add_turn(self, role, text):
        if role not in {"user", "AI"}:
            raise ValueError("Expected role 'user' or 'AI'.")
        if role == "user":
            vector = _encoder().encode(text)
            self.vector_memory.append({
                "turn": len(self.vector_memory) + 1, "text": text, "vector": vector,
            })
            for key, pattern in (("name", NAME), ("city", CITY), ("order_id", ORDER)):
                matches = pattern.findall(text)
                if matches:
                    self.key_facts[key] = matches[-1].upper() if key == "order_id" else matches[-1]
        self.buffer.append({"role": role, "text": text})

    def recall(self, query, k=2):
        """Rank past user turns by cosine similarity, keeping vectors private."""
        if k <= 0 or not self.vector_memory:
            return []
        query_vector = _encoder().encode(query)
        matches = [
            {"turn": entry["turn"], "text": entry["text"],
             "score": cosine_sim(query_vector, entry["vector"])}
            for entry in self.vector_memory
        ]
        return sorted(matches, key=lambda item: item["score"], reverse=True)[:k]

    def history_for_prompt(self):
        """Return the newest contiguous suffix of whole turns within the word budget."""
        remaining = MAX_CONTEXT_TOKENS
        recent = []
        for turn in reversed(self.buffer):
            words = len(turn["text"].split())
            if words > remaining:
                break
            recent.append(turn.copy())
            remaining -= words
        return recent[::-1]
