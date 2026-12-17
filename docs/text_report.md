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

These five tickets come from `data/raw/tickets.csv` and represent five different routing categories. The cleaned column shows the tokens returned by `preprocess()` in `src/text_preprocessing.py`, joined with spaces for readability. The pipeline lowercases and tokenizes the text, removes URLs, mentions, hashtags, matching order references, punctuation, and digits, then filters scikit-learn's English stop words and applies NLTK's Porter stemmer.

| Ticket | Routing category | Original ticket | Cleaned ticket |
| --- | --- | --- | --- |
| T0545 | `refund_status` | I was promised a refund but nothing has come back to my account, very disappointed!!! | `promis refund come account disappoint` |
| T0261 | `wrong_or_missing_item` | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | `incomplet order deliv raita absent` |
| T0439 | `payment_failure` | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | `card charg app say payment pend urgent` |
| T0033 | `late_delivery` | order delayed by almost an hour, nobody is updating me, thanks | `order delay hour updat thank` |
| T0773 | `app_or_account` | Cannot log in, the otp never arrives on my phone!!! | `log otp arriv phone` |

## Porter stemming compared with lemmatization

| Word in the corpus | Ticket | Lemmatization | Porter stemming |
| --- | --- | --- | --- |
| `charged` | T0439 | `charge` | `charg` |
| `updating` | T0033 | `update` | `updat` |
| `arrives` | T0773 | `arrive` | `arriv` |

I chose **Porter stemming** because it groups related word forms into a shared feature for care routing. For example, both `charged` and `charging` become `charg`, so a routing model can learn from both forms when they appear alongside cues such as `card` and `payment`. The stop-word filtering step drops negation such as `cannot` and `never`, as T0773 shows. That can make it harder to distinguish a failed action from a successful one.

## Manual TF-IDF for ticket T0545

Ticket T0545 is the first ticket in the dataset (`texts[0]`). Its five cleaned tokens each appear once, so their term frequency (TF) is `1 / 5 = 0.2000`. Inverse document frequency (IDF) is `ln(900 / document frequency)`, where document frequency counts the tickets containing the term. TF-IDF is the product of TF and IDF.

| Rank | Stem | Tickets containing the stem | TF | IDF | TF-IDF |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `come` | 25 | 0.2000 | 3.5835 | 0.7167 |
| 2 | `promis` | 54 | 0.2000 | 2.8134 | 0.5627 |
| 3 | `account` | 66 | 0.2000 | 2.6127 | 0.5225 |
| 4 | `disappoint` | 71 | 0.2000 | 2.5397 | 0.5079 |
| 5 | `refund` | 129 | 0.2000 | 1.9426 | 0.3885 |

`come` ranks first because it occurs in fewer tickets than any other token in T0545. `refund` directly signals the ticket's topic, but its higher document frequency gives it a lower TF-IDF score.

## Ticket classification results

The TF-IDF and logistic regression pipeline in `src/text.py` trained on 720 tickets and predicted categories for 180 held-out tickets using an 80/20 split with `random_state=42`. The vectorizer learned its vocabulary and IDF weights from the training text. Each category contributes equally to the macro averages.

The second model used frozen `all-MiniLM-L6-v2` embeddings with 384 features per ticket and a PyTorch classifier with hidden layers of 256 and 64 units. It used the same split, 100 full-batch epochs of cross-entropy training, and AdamW with a learning rate of 0.001. AdamW applied weight decay of 0.01 to discourage large weights and reduce overfitting. Training ran on CPU with PyTorch seed 42. Each epoch cleared gradients, computed logits, computed loss, backpropagated, and updated the parameters, in that order. Test predictions ran with `model.eval()` and `torch.no_grad()`. The network state dictionary was saved to `models/ticket_mlp_v1.pt`.

| Metric | TF-IDF + logistic regression | MiniLM + neural classifier |
| --- | ---: | ---: |
| Accuracy | 0.9056 | 0.9611 |
| Macro precision | 0.9074 | 0.9619 |
| Macro recall | 0.9115 | 0.9625 |
| Macro F1 | 0.9058 | 0.9614 |

### TF-IDF and logistic regression confusion matrix

Rows are actual categories and columns are predicted categories.

| Actual category | App or account | Food quality | Late delivery | Payment failure | Refund status | Wrong or missing item |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| App or account | 26 | 0 | 0 | 1 | 0 | 0 |
| Food quality | 0 | 24 | 1 | 0 | 0 | 2 |
| Late delivery | 1 | 0 | 26 | 1 | 0 | 1 |
| Payment failure | 2 | 0 | 0 | 25 | 0 | 0 |
| Refund status | 2 | 2 | 1 | 1 | 31 | 2 |
| Wrong or missing item | 0 | 0 | 0 | 0 | 0 | 31 |

The model correctly classified 163 of 180 tickets. Refund status accounted for 8 of the 17 errors. The training script exports the fitted TF-IDF and logistic regression pipeline to `models/ticket_tfidf_v1.pkl` using joblib.

### MiniLM and neural classifier training loss

| Epoch | Training loss |
| ---: | ---: |
| 10 | 1.721211 |
| 20 | 1.526409 |
| 30 | 1.153129 |
| 40 | 0.705428 |
| 50 | 0.365126 |
| 60 | 0.187705 |
| 70 | 0.110489 |
| 80 | 0.074347 |
| 90 | 0.053807 |
| 100 | 0.040722 |

### MiniLM and neural classifier per-class test metrics

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| App or account | 0.9310 | 1.0000 | 0.9643 | 27 |
| Food quality | 0.9615 | 0.9259 | 0.9434 | 27 |
| Late delivery | 0.9667 | 1.0000 | 0.9831 | 29 |
| Payment failure | 1.0000 | 0.9259 | 0.9615 | 27 |
| Refund status | 0.9730 | 0.9231 | 0.9474 | 39 |
| Wrong or missing item | 0.9394 | 1.0000 | 0.9688 | 31 |

### MiniLM and neural classifier confusion matrix

Rows are actual categories and columns are predicted categories.

| Actual category | App or account | Food quality | Late delivery | Payment failure | Refund status | Wrong or missing item |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| App or account | 27 | 0 | 0 | 0 | 0 | 0 |
| Food quality | 0 | 25 | 0 | 0 | 1 | 1 |
| Late delivery | 0 | 0 | 29 | 0 | 0 | 0 |
| Payment failure | 1 | 0 | 1 | 25 | 0 | 0 |
| Refund status | 1 | 1 | 0 | 0 | 36 | 1 |
| Wrong or missing item | 0 | 0 | 0 | 0 | 0 | 31 |

The neural classifier correctly classified 173 of 180 tickets. It correctly identified 36 of 39 refund-status tickets, compared with 31 for logistic regression.

The initial embedding call converts the ticket column to a list of strings before passing it to Sentence Transformers.

## Code review findings

- The original classification block refit the vectorizer on the test text and vectorized the category labels. The pipeline now reuses the training vocabulary and IDF weights and passes the original labels to logistic regression.
- The metric calls in `src/text.py` pass predicted labels first. The results above were recalculated with the actual labels first, which corrects the precision and recall labels and the confusion matrix orientation.
- Hashtag removal runs before order-reference removal. For a reference such as `order #ab123`, the hashtag rule removes `#ab123` and leaves `order`. Applying the order-reference rule first removes the full reference.
- Manual TF-IDF uses the global `texts` length to compute IDF. Using `len(corpus)` makes the calculation work for the supplied corpus. Empty documents and terms absent from the corpus also need handling to avoid division by zero.
- The manual TF-IDF scores use document-length-normalized term frequency and unsmoothed IDF. The classifier's vectorizer uses raw term counts, smoothed IDF, and L2 normalization, so the scores differ.
