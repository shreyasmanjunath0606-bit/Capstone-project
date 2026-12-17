import re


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

with open("D:\\AI_Projects\\capstone\\data\\raw\\policies.md","r") as f:
    policies = f.read()

print(chunk_fixed_size(policies)[1:4])
with open("D:\\AI_Projects\\capstone\\docs\\rag_report.md","w") as f:
    f.write(f"Chunks of Section Chunker: {len(chunk_by_policy_section(policies))}\nChunks of Fixes Size chunker: {len(chunk_fixed_size(policies))}\n")
    f.write(f"3 chunks from fixed size chunking :{chunk_fixed_size(policies)[1:4]}\nThese three chunks Begin or end with the middle of a word, breaking the word into two parts in two different chunks. This leads to a loss of the meaning of that word. ")

