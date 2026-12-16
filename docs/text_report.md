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

These five tickets come from `data/raw/tickets.csv` and represent five different routing categories. The cleaned column shows the tokens returned by `preprocess()` in `src/text.py`, joined with spaces for readability. The pipeline lowercases and tokenizes the text, removes URLs, mentions, hashtags, matching order references, punctuation, and digits, then filters scikit-learn's English stop words and applies NLTK's Porter stemmer.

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
