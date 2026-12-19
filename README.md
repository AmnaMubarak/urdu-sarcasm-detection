# DS5007 Assignment 1 — Urdu Sarcasm Detection

**Amna Mubarak** (25k-8235)
DS5007 / CS6003 — Natural Language Processing, Fall 2026
FAST-NUCES · Dr Muhammad Rafi

Binary text classification: predict whether an Urdu social-media post is sarcastic (`is_sarcastic = 1`) or not (`0`). The primary metric is **macro-F1**.

## Results (held-out test)

| Model | Test macro-F1 | Accuracy |
| --- | ---: | ---: |
| **Logistic Regression** (word + char TF-IDF, C=1.0) | **0.818** | **0.823** |
| DistilBERT multilingual | 0.812 | 0.818 |
| Attention BiLSTM | 0.794 | 0.797 |
| Multinomial NB | 0.779 | 0.791 |

LogReg is the submitted system. DistilBERT is close; the BiLSTM overfits after epoch 4.

## Repository layout

```
assignment/          course brief (PDF)
data/                urdu_sarcastic_dataset.csv
notebooks/           full pipeline notebook with saved outputs
src/urdu_sarcasm.py  same pipeline as a script
report/              technical report (PDF + DOCX) and pipeline diagram
results/results.json metrics used in the report
figures/             confusion matrices, EDA, model comparison
```

## Setup

Python 3.8 or newer.

```bash
pip install -r requirements.txt
```

## Run

**Notebook (recommended).** Open `notebooks/25k-8235_urdu_sarcasm.ipynb` and run all cells. The CSV is read from `data/urdu_sarcastic_dataset.csv`.

**Script.** From the repository root:

```bash
python src/urdu_sarcasm.py
```

Classical models finish on CPU. DistilBERT fine-tuning is slow on CPU (about 100 minutes per epoch in the reported run). A GPU is optional but faster.

## Pipeline (short)

1. Drop missing text/labels (20,060 → 19,955).
2. Urdu normalisation, then deduplicate (4,742 duplicate texts; 14,692 unique posts).
3. Stratified 70 / 15 / 15 split, seed 42: train 10,284 · val 2,204 · test 2,204.
4. Compare TF-IDF + LogReg / Linear SVM / NB, an attention BiLSTM, and `distilbert-base-multilingual-cased`.
5. Report test macro-F1, confusion matrices, and error slices (laugh emoji, code-mix, negation, short posts).

## Report

The write-up is `report/DS5007_A1_Urdu_Sarcasm_Report.pdf`. The workflow diagram is `report/pipeline_flow.mmd` (paste into [diagrams.net](https://app.diagrams.net) → Arrange → Insert → Advanced → Mermaid).
