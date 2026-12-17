# Ticket text preprocessing

## Ticket counts by category

Counts are based on the `category` column in `data/raw/tickets.csv`.

| Category | Tickets |
| --- | ---: |
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |
| **Total** | **900** |

## Cleaning examples

These five tickets come from `data/raw/tickets.csv` and represent five different routing categories. The cleaned column shows the tokens returned by `preprocess()` in `src/text_preprocessing.py`, joined with spaces for readability. The pipeline lowercases and tokenizes the text, removes URLs, mentions, hashtags, matching order references, punctuation, and digits, then filters scikit-learn's English stop words and applies NLTK's WordNet lemmatizer with part-of-speech tags.

| Ticket | Routing category | Original ticket | Cleaned ticket |
| --- | --- | --- | --- |
| T0545 | `refund_status` | I was promised a refund but nothing has come back to my account, very disappointed!!! | `promise refund come account disappointed` |
| T0261 | `wrong_or_missing_item` | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | `incomplete order deliver raita absent` |
| T0439 | `payment_failure` | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | `card charge app say payment pending urgent` |
| T0033 | `late_delivery` | order delayed by almost an hour, nobody is updating me, thanks | `order delay hour update thanks` |
| T0773 | `app_or_account` | Cannot log in, the otp never arrives on my phone!!! | `log otp arrive phone` |

## Porter stemming compared with lemmatization

| Word in the corpus | Ticket | Lemmatization | Porter stemming |
| --- | --- | --- | --- |
| `charged` | T0439 | `charge` | `charg` |
| `updating` | T0033 | `update` | `updat` |
| `arrives` | T0773 | `arrive` | `arriv` |

I switched to **lemmatization** so related inflections can share a dictionary form such as `charge` or `arrive`. The tagger sees the cleaned sentence before stop-word removal, which gives it context for choosing the word class. The stop-word filtering step drops negation such as `cannot` and `never`, as T0773 shows. That can make it harder to distinguish a failed action from a successful one.

All 900 tickets passed a check against the expected alphabetic tokens after removing web addresses, mentions, hashtags and complete order references. Removing order references before hashtags prevents the word `order` from being left behind in the 84 tickets with appended references.

Reproduce the TF-IDF pipeline after installing the NLTK resources with `python -m nltk.downloader wordnet averaged_perceptron_tagger_eng`. MiniLM embeds the original ticket text. The policy retriever also embeds its input directly.

## Manual TF-IDF for ticket T0545

Ticket T0545 is the first ticket in the dataset (`texts[0]`). Its five cleaned tokens each appear once, so their term frequency (TF) is `1 / 5 = 0.2000`. Inverse document frequency (IDF) is `ln(900 / document frequency)`, where document frequency counts the tickets containing the term. TF-IDF is the product of TF and IDF.

| Rank | Lemma | Tickets containing the lemma | TF | IDF | TF-IDF |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `come` | 25 | 0.2000 | 3.5835 | 0.7167 |
| 2 | `promise` | 25 | 0.2000 | 3.5835 | 0.7167 |
| 3 | `account` | 66 | 0.2000 | 2.6127 | 0.5225 |
| 4 | `disappointed` | 68 | 0.2000 | 2.5829 | 0.5166 |
| 5 | `refund` | 129 | 0.2000 | 1.9426 | 0.3885 |

For `refund`, TF is 1 / 5 = 0.2000, IDF is ln(900 / 129) = 1.9426, and TF-IDF is 0.2 * ln(900 / 129) = 0.3885.

## Ticket classification results

The TF-IDF and logistic regression pipeline in `src/text.py` trained on 720 tickets and predicted categories for 180 held-out tickets using a stratified 80/20 split (120 training tickets and 30 test tickets per category) with `random_state=42`. The vectorizer learned its vocabulary and IDF weights from the training text. The fitted pipeline is saved in `models/ticket_tfidf_v1.pkl`. Each category contributes equally to the macro averages. On the same split, replacing Porter stemming with lemmatization lowered logistic regression macro-F1 from 0.950050 to 0.944303.

The second model used frozen `all-MiniLM-L6-v2` embeddings with 384 features per ticket and a PyTorch classifier with hidden layers of 256 and 64 units. It used the same split, 100 full-batch epochs of cross-entropy training, and AdamW with a learning rate of 0.001. AdamW applied weight decay of 0.01 to discourage large weights and reduce overfitting. Training ran on CPU with PyTorch seed 42. Each epoch cleared gradients, computed logits, computed loss, backpropagated, and updated the parameters, in that order. Test predictions ran with `model.eval()` and `torch.no_grad()`. The network state dictionary was saved to `models/ticket_mlp_v1.pt`.

| Metric | TF-IDF + logistic regression | MiniLM + neural classifier |
| --- | ---: | ---: |
| Accuracy | 0.9444 | 0.9889 |
| Macro precision | 0.9460 | 0.9891 |
| Macro recall | 0.9444 | 0.9889 |
| **Macro-F1** | **0.944303** | **0.988887** |
| App or account F1 | 0.9180 | 0.9836 |
| Food quality F1 | 0.9474 | 0.9831 |
| Late delivery F1 | 0.9508 | 1.0000 |
| Payment failure F1 | 0.9677 | 1.0000 |
| Refund status F1 | 0.9310 | 0.9667 |
| Wrong or missing item F1 | 0.9508 | 1.0000 |

### Routing choice for Parts E and F

I chose **MiniLM + MLP** because it achieved higher macro-F1 and made fewer routing errors. It classified 178 of 180 tickets correctly, compared with 170 for TF-IDF + logistic regression.

`classify_ticket(text)` in `src/text.py` loads the MiniLM encoder and saved MLP weights on first use and reuses them. It returns the predicted category and its softmax probability as a float. This confidence score is uncalibrated.

### Held-out routing errors

The first two tickets account for both MiniLM errors. Logistic regression also missed both of those tickets and made the remaining errors. The likely causes below are interpretations of the wording.

| Ticket | Classifier | Original text | True category | Predicted category | Likely cause |
| --- | --- | --- | --- | --- | --- |
| T0646 | Both | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | `food_quality` | `refund_status` | The second complaint describes a promised refund that has yet to arrive. Its urgency may overshadow the initial report of cold, stale food. |
| T0514 | Both | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | `refund_status` | `app_or_account` | The app crash is explicit, while the customer describes a pending refund indirectly as money that has not returned. |
| T0177 | Logistic regression | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | `wrong_or_missing_item` | `late_delivery` | Removing the stop word "not" weakens the missing-item cue. The second complaint still contains "delivery partner", "forever" and "tracker". |
| T0547 | Logistic regression | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | `refund_status` | `payment_failure` | Banking vocabulary overlaps across both categories. "Transaction declined" points to a payment failure even though the first complaint asks about a processed refund. |
| T0836 | Logistic regression | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | `app_or_account` | `late_delivery` | "Stuck" describes both KYC verification and tracking. The bag-of-words model cannot tell which use belongs to the first complaint, and several other words describe a delay. |

### Confusion matrices

Rows show true categories and columns show predictions. Each row sums to 30.

#### TF-IDF + logistic regression

| Actual category | App or account | Food quality | Late delivery | Payment failure | Refund status | Wrong or missing item |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| App or account | 28 | 0 | 1 | 1 | 0 | 0 |
| Food quality | 1 | 27 | 0 | 0 | 1 | 1 |
| Late delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| Payment failure | 0 | 0 | 0 | 30 | 0 | 0 |
| Refund status | 1 | 0 | 0 | 1 | 27 | 1 |
| Wrong or missing item | 0 | 0 | 1 | 0 | 0 | 29 |

#### MiniLM + MLP

| Actual category | App or account | Food quality | Late delivery | Payment failure | Refund status | Wrong or missing item |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| App or account | 30 | 0 | 0 | 0 | 0 | 0 |
| Food quality | 0 | 29 | 0 | 0 | 1 | 0 |
| Late delivery | 0 | 0 | 30 | 0 | 0 | 0 |
| Payment failure | 0 | 0 | 0 | 30 | 0 | 0 |
| Refund status | 1 | 0 | 0 | 0 | 29 | 0 |
| Wrong or missing item | 0 | 0 | 0 | 0 | 0 | 30 |

### MiniLM + MLP per-class test metrics

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| App or account | 0.9677 | 1.0000 | 0.9836 | 30 |
| Food quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| Late delivery | 1.0000 | 1.0000 | 1.0000 | 30 |
| Payment failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| Refund status | 0.9667 | 0.9667 | 0.9667 | 30 |
| Wrong or missing item | 1.0000 | 1.0000 | 1.0000 | 30 |

### MiniLM + MLP training loss

| Epoch | Training loss |
| ---: | ---: |
| 10 | 1.721633 |
| 20 | 1.526237 |
| 30 | 1.163263 |
| 40 | 0.737164 |
| 50 | 0.404946 |
| 60 | 0.218783 |
| 70 | 0.129514 |
| 80 | 0.085428 |
| 90 | 0.060497 |
| 100 | 0.044957 |

Training loss fell steadily from 1.721633 at epoch 10 to 0.044957 at epoch 100, showing that the network increasingly fit the training labels. Training macro-F1 was 0.9958 and test macro-F1 was 0.9889, a gap of about 0.007 that suggests little overfitting on this split.
