# Urdu Sarcasm Detection

Classify Urdu social-media posts as sarcastic or not. The project compares a TF-IDF logistic regression baseline with an attention BiLSTM and multilingual DistilBERT.

**Best test result:** logistic regression (word + character TF-IDF) — **macro-F1 0.818**, accuracy **0.823**.

## Why this is hard

Urdu sarcasm is short, emoji-heavy, and often code-mixed with English. Duplicate posts leak across a naive split, so the pipeline normalises the text, drops conflicting duplicates, and then trains on a stratified 70 / 15 / 15 split (seed 42).

## Results

Held-out test set (2,204 unique posts):

| Model | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| **Logistic Regression** (word + char TF-IDF, C=1.0) | **0.818** | **0.823** |
| DistilBERT multilingual | 0.812 | 0.818 |
| Attention BiLSTM | 0.794 | 0.797 |
| Multinomial NB | 0.779 | 0.791 |

DistilBERT is close. The BiLSTM peaks on validation at epoch 4 and then overfits.

## Pipeline

1. Drop missing text and labels (20,060 → 19,955 rows).
2. Urdu normalisation, then deduplicate (4,742 duplicate texts → 14,692 unique posts).
3. Stratified split: train 10,284 · validation 2,204 · test 2,204.
4. Train TF-IDF + LogReg / Linear SVM / Naive Bayes, an attention BiLSTM, and `distilbert-base-multilingual-cased`.
5. Score test macro-F1, confusion matrices, and error slices (laugh emoji, code-mix, negation, short posts).

## Project layout

```
data/                urdu_sarcastic_dataset.csv
notebooks/           full training notebook (saved outputs)
src/urdu_sarcasm.py  same pipeline as a script
report/              technical write-up and pipeline diagram
results/results.json metrics used in the figures
figures/             confusion matrices, EDA, model comparison
```

## Setup

Python 3.8 or newer.

```bash
pip install -r requirements.txt
```

## Run

**Notebook.** Open `notebooks/urdu_sarcasm.ipynb` and run all cells. The CSV is read from `data/urdu_sarcastic_dataset.csv`.

**Script.** From the repository root:

```bash
python src/urdu_sarcasm.py
```

Classical models finish on CPU. DistilBERT is slow on CPU (about 100 minutes per epoch in the reported run). A GPU is optional.

## Write-up

`report/technical_report.pdf` has the full analysis. `report/pipeline_flow.mmd` can be pasted into [diagrams.net](https://app.diagrams.net) (Arrange → Insert → Advanced → Mermaid).
