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

## Answer evaluation

`answer()` returned the correct policy ID for **10 of 12 in-scope questions (83.3%)** and correctly refused **all 3 out-of-scope questions**. Each refusal returned exactly `No policy found for this question.`

`MIN_SCORE` is **0.25**. The 12 handbook questions had top-1 cosine scores from **0.276282 to 0.662287**. Six unrelated calibration questions scored from **0.025842 to 0.212856**. The cutoff falls between the highest unrelated score and the lowest handbook score. The three out-of-scope questions in this evaluation all scored below the cutoff.

| # | Question | Top-1 cosine score | Expected | `answer()` result |
| ---: | --- | ---: | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | 0.445999 | P01 | **P04** |
| 2 | How long until the money is back in my bank account after cancelling? | 0.533959 | P02 | P02 |
| 3 | They forgot to include my raita | 0.307988 | P03 | P03 |
| 4 | The biryani was stone cold and soggy when it arrived | 0.276282 | P04 | P04 |
| 5 | Amount debited from my UPI but the order did not go through | 0.519016 | P05 | P05 |
| 6 | Can I pay by cash for a 3000 rupee order? | 0.550656 | P06 | P06 |
| 7 | I changed my mind right after placing the order, any charge? | 0.408789 | P07 | P07 |
| 8 | Can I use two coupons together? | 0.424650 | P08 | P08 |
| 9 | I got a new SIM and need to update my registered number | 0.490538 | P09 | P09 |
| 10 | The app freezes whenever I open the cart | 0.530621 | P10 | P10 |
| 11 | Do Gold members pay delivery fee on small orders? | 0.662287 | P11 | P11 |
| 12 | Nobody solved my issue for three days, who do I talk to? | 0.332236 | P12 | **P03** |
| 13 | What is the capital of Australia? | 0.020693 | Refuse | Refused |
| 14 | Recommend a good laptop under 60000 rupees | 0.138074 | Refuse | Refused |
| 15 | How do I invest in mutual funds? | 0.046191 | Refuse | Refused |

The late-delivery and escalation questions both cleared the cutoff. Their incorrect citations came from the top-ranked policy chunks described in the retrieval evaluation above.

## Retrieval and trained models

The care policy handbook is the source of truth, and its rules can change frequently.
For example, P01 currently starts wallet credits at 30 and 60 minutes past the promised ETA.
When those thresholds change, update P01 and rebuild the section index so the next query can retrieve the revised wording.
This avoids retraining for each edit and lets care staff verify the answer against the cited policy ID.

Part B's trained refund-risk classifier is better suited to estimating whether a new order will generate a refund request.
It learns patterns across order features and labelled outcomes, then uses them to estimate risk for an unseen order.
That order-specific probability can help care staff prioritize orders for review.
