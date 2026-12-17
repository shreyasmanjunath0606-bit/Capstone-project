Chunks of section chunker: 12
Chunks of fixed-size chunker: 15
3 chunks from fixed size chunking :[' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym', 'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl', 'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery']
These three chunks Begin or end with the middle of a word, breaking the word into two parts in two different chunks. This leads to a loss of the meaning of that word. 

#**Cosine Similarity Verification**
The manual implementation divides the dot product by the product of the two vector magnitudes. It returns 0 when either vector has zero magnitude, matching scikit-learn's convention.

The check compared all 66 distinct pairs from the 12 policy-section embeddings. The largest absolute difference from scikit-learn was `1.384738056e-07`, below the required tolerance of `1e-6`.

## Retrieval evaluation

Both semantic methods embed the queries and chunks with all-MiniLM-L6-v2 and rank by cosine similarity. The keyword baseline uses section chunks and counts distinct query words that appear as whole words in each chunk after lowercasing and removing scikit-learn's English stop words. Ties use handbook order, including when every keyword score is zero.

Fixed-size chunks contain 200 characters each, except the final chunk. A fixed chunk counts as a hit if its character span overlaps the labelled policy section. Parentheses show all policies each top fixed chunk overlaps. The evaluation uses the 12 questions as written.

| Method | hit@1 | hit@3 |
| --- | ---: | ---: |
| Semantic sections | 10/12 (83.3%) | 11/12 (91.7%) |
| Semantic fixed-size | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword sections | 5/12 (41.7%) | 8/12 (66.7%) |

| # | Question | Correct | Semantic sections | Semantic fixed-size | Keyword sections |
| ---: | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | F05 (P03, P04) | P04 |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | F03 (P02) | P05 |
| 3 | They forgot to include my raita | P03 | P03 | F04 (P02, P03) | P01 |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | F05 (P03, P04) | P04 |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | F06 (P04, P05) | P02 |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | F08 (P06, P07) | P01 |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | F09 (P07) | P07 |
| 8 | Can I use two coupons together? | P08 | P08 | F10 (P07, P08) | P01 |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | F11 (P08, P09) | P09 |
| 10 | The app freezes whenever I open the cart | P10 | P10 | F13 (P10, P11) | P10 |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | F08 (P06, P07) | P11 |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | F15 (P12) | P02 |

### Vocabulary gaps on keyword top-1 misses

| Question | Gap |
| ---: | --- |
| 2 | “Money is back in my bank account” versus “approved refunds” returned to the “original payment method” |
| 3 | “Forgot to include my raita” versus “missing or incorrect item” |
| 5 | “Debited” and “did not go through” versus “deducted” and “not confirmed” |
| 6 | “Pay by cash” and “rupee order” versus “Cash on Delivery” and an “INR” limit |
| 8 | “Two coupons together” versus “one promo code” and discounts that “are not combinable” |
| 12 | “Nobody solved my issue” and “who do I talk to” versus “unresolved” and “escalated to a senior care executive” |

### Semantic retrieval misses

- **Q1, both chunkers.** “Food reached after an hour” resembles P04's one-hour window for reporting food quality complaints. P01 describes compensation relative to the promised ETA, in minutes and wallet credit.
- **Q11, fixed-size chunks.** “Pay delivery fee on small orders” resembles the payment and order-value rules in F08. Section retrieval keeps the Gold membership heading and free-delivery threshold together and ranks P11 first.
- **Q12, section chunks.** “Nobody solved my issue” is a broad complaint that can resemble care resolving missing items. The wording omits “unresolved ticket” and “escalation,” and P12's full section also covers high-refund-risk orders. F15 ranks first for the fixed-size method.

Run `python -m src.rag` to reproduce the evaluation and rebuild the section store.
