# Policy retrieval evaluation

I ran the [Part D evaluation](../src/rag.py) on 12 questions, one per [handbook section](../data/raw/policies.md). A hit means that the expected policy appears in the first result (hit@1) or among the first three results (hit@3). A fixed-size chunk counts if it overlaps the expected section, even when it contains only part of that section.

| Method | hit@1 | hit@3 |
| --- | ---: | ---: |
| Semantic sections | 10/12 (83.3%) | 11/12 (91.7%) |
| Semantic fixed-size | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword sections | 5/12 (41.7%) | 8/12 (66.7%) |

Both semantic methods used `all-MiniLM-L6-v2` and cosine similarity. The keyword baseline counted distinct matching words after stop-word removal. The 12 rebuilt section vectors matched the saved [policy store](../data/processed/policy_sections.json) exactly.

The agent retrieves whole sections. Its top result missed the delay question (P04 instead of P01) and the escalation question (P03 instead of P12). The fixed-size method missed the delay and Gold membership questions. These scores measure retrieval only. A retrieved passage can still lead to a wrong answer.

## Chunk boundaries

The 15 fixed-size chunks each contain up to 200 characters. Three consecutive chunks around P02 show how a cutoff can split a word or join unrelated policies.

- The first ends with `Approved refunds go back to the original paym`.
- The next starts with `ent method.` and ends with `when the order was pl`.
- The third starts with `aced.` and continues into P03 about missing or incorrect items.

Whole sections preserve the policy ID, heading and complete rule together, which makes it easier for a care agent to check a citation.
