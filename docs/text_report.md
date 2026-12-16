# Ticket text preprocessing

These five tickets come from `data/raw/tickets.csv`, one from each routing category. The cleaned column shows the tokens returned by `preprocess()` in `src/text.py`, joined with spaces for readability. The pipeline lowercases and tokenizes the text, removes URLs, mentions, hashtags, matching order references, punctuation, and digits, then filters scikit-learn's English stop words and applies NLTK's Porter stemmer.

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
