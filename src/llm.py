import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

if __package__:
    from .rag import retrieve
else:
    from rag import retrieve


SYSTEM_PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "system_prompt.md"
# Top-1 scores were at least 0.276 for the 12 handbook questions and at most
# 0.213 for six unrelated questions using the existing policy section store.
MIN_SCORE = 0.25
INSUFFICIENT_CONTEXT = "No context retrieved."
NO_POLICY = "No policy found for this question."
CONTEXT_SECTION = re.compile(r"^## Context[ \t]*\n(.*?)(?=^## Constraint[ \t]*$|\Z)", re.M | re.S)
SOURCE_TAG = re.compile(r"^(P\d+|\[(?:P\d+|MEMORY|TOOLS)\])(?=\s|$)[ \t]*", re.M)


def build_prompt(
    query: str,
    chunks: Iterable[Mapping[str, Any]],
    history: str | Iterable[str | Mapping[str, str]] | None,
) -> str:
    """Render the support prompt with retrieved policies and optional conversation history."""
    context = []
    for chunk in chunks:
        source = chunk.get("policy_id") or chunk.get("chunk_id") or chunk["source"]
        if chunk.get("source") in {"MEMORY", "[MEMORY]"} or source == "MEMORY":
            source = "[MEMORY]"
        context.append(f"{source} {chunk['text']}")

    messages = history or ()
    if isinstance(messages, str):
        messages = [messages]
    for message in messages:
        if isinstance(message, str):
            context.append(f"[MEMORY] {message}")
        else:
            text = message.get("text", message.get("content", ""))
            context.append(f"[MEMORY] {message['role']}: {' '.join(text.split())}")

    return SYSTEM_PROMPT.read_text(encoding="utf-8").format(
        query=" ".join(query.split()),
        context="\n\n".join(context) or INSUFFICIENT_CONTEXT,
    )


def mock_llm(prompt: str) -> str:
    """Return an excerpt from the first tagged chunk in the prompt's Context."""
    section = CONTEXT_SECTION.search(prompt.replace("\r\n", "\n"))
    context = section[1].strip() if section else ""
    first_source = SOURCE_TAG.match(context)
    if first_source is None:
        return NO_POLICY

    next_source = SOURCE_TAG.search(context, first_source.end())
    end = next_source.start() if next_source else len(context)
    chunk = context[first_source.end():end].strip()
    source = first_source[1].strip("[]")
    heading, _, body = chunk.partition("\n")
    if body.strip() and heading.lstrip("# ").startswith(f"{source} - "):
        chunk = body

    # Leave one word for the source tag and keep the response under 80 words.
    excerpt = " ".join(chunk.split()[:78])
    return f"{excerpt} [{source}]" if excerpt else NO_POLICY


def answer(query: str) -> str:
    """Retrieve the top policies and answer only when the best score meets the cutoff."""
    chunks = retrieve(query)
    context = chunks if chunks and chunks[0]["score"] >= MIN_SCORE else []
    return mock_llm(build_prompt(query, context, history=None))

if __name__ == "__main__":
    print(answer("I changed my mind right after placing the order, any charge?"))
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
                 "Nobody solved my issue for three days, who do I talk to?",
                 "What is the capital of Australia?", 
                 "Recommend a good laptop under 60000 rupees", 
                 "How do I invest in mutual funds?"]

    for question in QUESTIONS:
        print(answer(question))
