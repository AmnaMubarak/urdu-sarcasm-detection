# Dataset

`urdu_sarcastic_dataset.csv` is the course dataset for DS5007 Assignment 1.

| Column | Meaning |
| --- | --- |
| `urdu_text` | Urdu social-media post |
| `is_sarcastic` | `1` sarcastic, `0` non-sarcastic |

After dropping missing rows and resolving duplicate texts, the pipeline uses 14,692 unique posts, split 70 / 15 / 15 with seed 42.
