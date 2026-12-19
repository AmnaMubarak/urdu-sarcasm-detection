"""
DS5007 Fall 2026 — Assignment 1
Binary sarcasm detection for Urdu social-media text.

Predict is_sarcastic (1 = sarcastic, 0 = non-sarcastic) from urdu_text.

Run from this folder:
    python urdu_sarcasm.py
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "urdu_sarcastic_dataset.csv"
ART = ROOT / "results"
FIG = ROOT / "figures"
SEED = 42
SEED = 42


# Arabic letters that social-media users mix with the Urdu forms of the same sound.
# Alif-madda (آ) and do-chashmi he (ھ) are kept: they distinguish real Urdu words.
CHAR_MAP = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ه": "ہ",
        "ة": "ہ",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
    }
)

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#([\w]+)", re.UNICODE)
EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF"
    "\u2300-\u23FF"
    "\u2190-\u21FF"
    "]+"
)
LAUGH_EMOJI_RE = re.compile(r"[😂🤣😆😁😄😅😛😜😝🤭😹]")
ELONGATION_RE = re.compile(r"(.)\1{2,}", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(
    r"<url>|<user>"
    r"|[\U0001F1E0-\U0001F1FF]"
    r"|[\U0001F300-\U0001F5FF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF"
    r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FAFF\u2600-\u27BF]"
    r"|[A-Za-z0-9]+"
    r"|[^\W\d_]+"
    r"|[!?؟]+"
    r"|(?:\.{2,}|۔{2,})",
    re.UNICODE,
)
NEGATION = {"نہیں", "نهیں", "نہی", "نہ", "نا", "مت"}
LAUGH_TOKENS = {"ہاہا", "haha", "hahaha", "hehe", "lol", "lmao", "واہ"}


def is_laugh_token(token: str) -> bool:
    return token in LAUGH_TOKENS or "ہاہا" in token or "haha" in token or "lol" in token
CUE_NAMES = [
    "char_len",
    "token_count",
    "laugh_emoji",
    "other_emoji",
    "exclaim",
    "question",
    "elongation",
    "latin_ratio",
    "negation",
    "laugh_token",
    "hashtag",
    "ellipsis",
    "quote",
]

TRANSFORMER_NAME = "distilbert-base-multilingual-cased"
BILSTM_EPOCHS = 8
TRANSFORMER_EPOCHS = 2
TRANSFORMER_BATCH = 8
BILSTM_MAX_LEN = 48


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collapse_ws(text: str) -> str:
    return WHITESPACE_RE.sub(" ", str(text)).strip()


def normalize_urdu(
    text: str,
    keep_emoji: bool = True,
    collapse_elongation: bool = False,
) -> str:
    """Orthographic normalization for informal Urdu. Does not stem or drop cues."""
    text = unicodedata.normalize("NFC", str(text))
    text = text.translate(CHAR_MAP)
    text = text.replace("\u0640", "")  # tatweel
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\ufe0f", "")
    text = DIACRITICS_RE.sub("", text)
    text = URL_RE.sub(" <url> ", text)
    text = MENTION_RE.sub(" <user> ", text)
    text = HASHTAG_RE.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", text)
    if not keep_emoji:
        text = EMOJI_RE.sub(" ", text)
    if collapse_elongation:
        text = ELONGATION_RE.sub(r"\1\1", text)
    text = text.lower()
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def minimal_clean(text: str) -> str:
    """Light cleanup used for the naive baseline and for the transformer."""
    text = unicodedata.normalize("NFC", str(text))
    text = URL_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def word_analyzer_factory(keep_emoji: bool = True, collapse_elongation: bool = False):
    def analyzer(doc: str) -> list[str]:
        text = normalize_urdu(
            doc, keep_emoji=keep_emoji, collapse_elongation=collapse_elongation
        )
        tokens = tokenize(text)
        features = list(tokens)
        features.extend(
            f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)
        )
        return features

    return analyzer


def char_preprocessor_factory(keep_emoji: bool = True, collapse_elongation: bool = False):
    def preprocessor(doc: str) -> str:
        return normalize_urdu(
            doc, keep_emoji=keep_emoji, collapse_elongation=collapse_elongation
        )

    return preprocessor


class CueFeatures(BaseEstimator, TransformerMixin):
    """Stylistic sarcasm cues that bag-of-n-grams only capture indirectly."""

    def fit(self, X, y=None):
        raw = self._raw(X)
        self.mean_ = raw.mean(axis=0)
        self.std_ = raw.std(axis=0)
        self.std_[self.std_ < 1e-6] = 1.0
        return self

    def transform(self, X):
        raw = (self._raw(X) - self.mean_) / self.std_
        return sparse.csr_matrix(raw)

    def get_feature_names_out(self, input_features=None):
        return np.array(CUE_NAMES)

    def _raw(self, X) -> np.ndarray:
        rows = [self._one(text) for text in X]
        return np.asarray(rows, dtype=np.float64)

    @staticmethod
    def _one(text: str) -> list[float]:
        raw = str(text)
        normalized = normalize_urdu(raw, keep_emoji=True, collapse_elongation=False)
        tokens = tokenize(normalized)
        letters = [ch for ch in raw if ch.isalpha()]
        latin = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
        laugh_emoji = len(LAUGH_EMOJI_RE.findall(raw))
        all_emoji = len(EMOJI_RE.findall(raw))
        return [
            len(raw) / 100.0,
            len(tokens) / 20.0,
            float(laugh_emoji),
            float(max(all_emoji - laugh_emoji, 0)),
            float(raw.count("!") + raw.count("ǃ")),
            float(raw.count("?") + raw.count("؟")),
            float(len(ELONGATION_RE.findall(raw))),
            latin / max(len(letters), 1),
            float(sum(1 for tok in tokens if tok in NEGATION)),
            float(sum(1 for tok in tokens if is_laugh_token(tok))),
            float(len(re.findall(r"#", raw))),
            float(len(re.findall(r"\.{2,}|۔{2,}", raw))),
            float(raw.count('"') + raw.count("'") + raw.count("«") + raw.count("»")),
        ]


def build_features(kind: str):
    """Feature pipelines compared in the ablation. Each consumes raw text."""
    if kind == "minimal_word":
        return TfidfVectorizer(
            preprocessor=minimal_clean,
            ngram_range=(1, 2),
            min_df=2,
            max_features=40000,
            sublinear_tf=True,
        )
    if kind == "norm_word":
        return TfidfVectorizer(
            analyzer=word_analyzer_factory(True, False),
            min_df=2,
            max_features=40000,
            sublinear_tf=True,
        )
    if kind == "norm_char":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            preprocessor=char_preprocessor_factory(True, False),
            min_df=2,
            max_features=40000,
            sublinear_tf=True,
        )
    if kind == "no_emoji_word_char":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer=word_analyzer_factory(False, False),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        preprocessor=char_preprocessor_factory(False, False),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
    if kind == "collapsed_word_char":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer=word_analyzer_factory(True, True),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        preprocessor=char_preprocessor_factory(True, True),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
    if kind == "word_char_cues":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer=word_analyzer_factory(True, False),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        preprocessor=char_preprocessor_factory(True, False),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
                ("cues", CueFeatures()),
            ]
        )
    if kind == "norm_word_char":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer=word_analyzer_factory(True, False),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        preprocessor=char_preprocessor_factory(True, False),
                        min_df=2,
                        max_features=40000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
    raise ValueError(kind)


def make_lr(C: float = 1.0) -> LogisticRegression:
    # liblinear is the practical solver for binary, high-dimensional TF-IDF.
    return LogisticRegression(
        C=C,
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        random_state=SEED,
    )


def compute_metrics(y_true, y_pred) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_non_sarcastic": float(precision[0]),
        "recall_non_sarcastic": float(recall[0]),
        "f1_non_sarcastic": float(f1[0]),
        "precision_sarcastic": float(precision[1]),
        "recall_sarcastic": float(recall[1]),
        "f1_sarcastic": float(f1[1]),
        "support_non_sarcastic": int(support[0]),
        "support_sarcastic": int(support[1]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def load_frame(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    # The file has six empty trailing columns. A few rows also contain a second
    # post or a duplicated label in those columns because of commas inside text.
    # Only the declared text and label fields are used.
    df = df.loc[:, ["urdu_text", "is_sarcastic"]].copy()
    return df


def resolve_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per text, so the same post cannot sit in both train and test.

    Exact duplicates keep their label. Conflicting labels are kept only when
    at least 75% of copies agree; otherwise the text is dropped as ambiguous.
    """
    work = df.copy()
    work["text_key"] = work["urdu_text"].map(collapse_ws)
    kept_text = []
    kept_label = []
    stats = {
        "groups": 0,
        "exact_duplicate_rows_removed": 0,
        "conflicts_resolved_by_majority": 0,
        "conflicts_dropped": 0,
    }
    for _, group in work.groupby("text_key", sort=False):
        stats["groups"] += 1
        labels = group["is_sarcastic"].astype(int)
        if labels.nunique() == 1:
            stats["exact_duplicate_rows_removed"] += len(group) - 1
            kept_text.append(group["urdu_text"].iloc[0])
            kept_label.append(int(labels.iloc[0]))
            continue
        majority = int(labels.mode().iloc[0])
        fraction = float((labels == majority).mean())
        if fraction >= 0.75 and int((labels == majority).sum()) >= 2:
            stats["conflicts_resolved_by_majority"] += 1
            stats["exact_duplicate_rows_removed"] += len(group) - 1
            match = group[labels == majority]
            kept_text.append(match["urdu_text"].iloc[0])
            kept_label.append(majority)
        else:
            stats["conflicts_dropped"] += 1
    out = pd.DataFrame({"urdu_text": kept_text, "is_sarcastic": kept_label})
    return out, stats


def naive_split_leakage(df: pd.DataFrame) -> dict:
    """How many test posts would also appear in train if duplicates were kept."""
    texts = df["urdu_text"].astype(str)
    labels = df["is_sarcastic"].astype(int)
    x_train, x_test, _, _ = train_test_split(
        texts, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    train_keys = set(x_train.map(collapse_ws))
    overlap = int(sum(collapse_ws(text) in train_keys for text in x_test))
    return {"test_rows": int(len(x_test)), "test_rows_also_in_train": overlap}


def explore(raw: pd.DataFrame, modeling: pd.DataFrame, dup_stats: dict) -> dict:
    labeled = raw.dropna(subset=["urdu_text", "is_sarcastic"]).copy()
    labeled["urdu_text"] = labeled["urdu_text"].astype(str)
    labeled["is_sarcastic"] = labeled["is_sarcastic"].astype(int)
    labeled = labeled[labeled["urdu_text"].str.strip() != ""]
    char_len = labeled["urdu_text"].str.len()
    word_len = labeled["urdu_text"].str.split().str.len()
    keys = labeled["urdu_text"].map(collapse_ws)
    conflict_groups = int((labeled.groupby(keys)["is_sarcastic"].nunique() > 1).sum())

    def rate(mask) -> dict:
        table = labeled.assign(flag=mask).groupby("is_sarcastic")["flag"].mean()
        return {"non_sarcastic": float(table.get(0, 0.0)), "sarcastic": float(table.get(1, 0.0))}

    eda = {
        "raw_rows": int(len(raw)),
        "missing_text": int(raw["urdu_text"].isna().sum()),
        "missing_label": int(raw["is_sarcastic"].isna().sum()),
        "rows_after_dropping_missing": int(len(labeled)),
        "label_counts_before_dedup": {
            str(k): int(v) for k, v in labeled["is_sarcastic"].value_counts().sort_index().items()
        },
        "duplicate_text_rows": int(keys.duplicated().sum()),
        "unique_texts": int(keys.nunique()),
        "texts_with_conflicting_labels": conflict_groups,
        "char_length": {k: float(v) for k, v in char_len.describe().items()},
        "word_length": {k: float(v) for k, v in word_len.describe().items()},
        "emoji_rate_by_class": rate(labeled["urdu_text"].map(lambda t: bool(EMOJI_RE.search(t)))),
        "laugh_emoji_rate_by_class": rate(
            labeled["urdu_text"].map(lambda t: bool(LAUGH_EMOJI_RE.search(t)))
        ),
        "latin_mix_rate_by_class": rate(
            labeled["urdu_text"].map(lambda t: bool(re.search(r"[A-Za-z]", t)))
        ),
        "duplicate_resolution": dup_stats,
        "modeling_rows": int(len(modeling)),
        "modeling_label_counts": {
            str(k): int(v)
            for k, v in modeling["is_sarcastic"].value_counts().sort_index().items()
        },
        "naive_split_leakage": naive_split_leakage(labeled),
    }

    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = modeling["is_sarcastic"].value_counts().sort_index()
    ax.bar(["Non-sarcastic", "Sarcastic"], counts.values, color=["#4C78A8", "#F58518"])
    ax.set_ylabel("Posts")
    ax.set_title("Class balance after cleaning")
    for i, value in enumerate(counts.values):
        ax.text(i, value, str(int(value)), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIG / "class_balance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, name, color in (
        (0, "Non-sarcastic", "#4C78A8"),
        (1, "Sarcastic", "#F58518"),
    ):
        subset = labeled.loc[labeled["is_sarcastic"] == label, "urdu_text"].str.len()
        ax.hist(subset, bins=30, alpha=0.55, label=name, color=color)
    ax.set_xlabel("Characters")
    ax.set_ylabel("Posts")
    ax.set_title("Text length by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "length_by_class.png", dpi=150)
    plt.close(fig)
    return eda


def stratified_splits(df: pd.DataFrame):
    x = df["urdu_text"].astype(str).tolist()
    y = df["is_sarcastic"].astype(int).to_numpy()
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=SEED, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )
    train_keys = {collapse_ws(t) for t in x_train}
    assert all(collapse_ws(t) not in train_keys for t in x_val)
    assert all(collapse_ws(t) not in train_keys for t in x_test)
    return x_train, y_train, x_val, y_val, x_test, y_test


def top_coefficients(pipeline: Pipeline, k: int = 15) -> dict:
    classifier = pipeline.named_steps["clf"]
    names = pipeline.named_steps["features"].get_feature_names_out()
    coef = classifier.coef_[0]
    order = np.argsort(coef)
    sarcastic = [
        {"feature": str(names[i]), "weight": float(coef[i])} for i in order[::-1][:k]
    ]
    non_sarcastic = [
        {"feature": str(names[i]), "weight": float(coef[i])} for i in order[:k]
    ]
    return {"sarcastic": sarcastic, "non_sarcastic": non_sarcastic}


def train_classical(x_train, y_train, x_val, y_val, x_test, y_test) -> dict:
    ablation_kinds = [
        "minimal_word",
        "norm_word",
        "norm_char",
        "norm_word_char",
        "no_emoji_word_char",
        "collapsed_word_char",
        "word_char_cues",
    ]
    results = []
    best = None
    for kind in ablation_kinds:
        started = time.time()
        pipeline = Pipeline([("features", build_features(kind)), ("clf", make_lr(1.0))])
        pipeline.fit(x_train, y_train)
        val_pred = pipeline.predict(x_val)
        test_pred = pipeline.predict(x_test)
        row = {
            "model": f"logreg_{kind}",
            "family": "classical",
            "features": kind,
            "val": compute_metrics(y_val, val_pred),
            "test": compute_metrics(y_test, test_pred),
            "seconds": round(time.time() - started, 1),
        }
        results.append(row)
        print(
            f"{row['model']}: val macro-F1 {row['val']['macro_f1']:.4f} | "
            f"test macro-F1 {row['test']['macro_f1']:.4f} | {row['seconds']}s",
            flush=True,
        )
        if best is None or row["val"]["macro_f1"] > best["val"]["macro_f1"]:
            best = {
                "kind": kind,
                "pipeline": pipeline,
                "val": row["val"],
                "test_pred": test_pred,
                "val_pred": val_pred,
            }

    # C is chosen on validation only, for the winning feature set.
    tuned = best
    for C in (0.25, 1.0, 4.0):
        pipeline = Pipeline(
            [("features", build_features(best["kind"])), ("clf", make_lr(C))]
        )
        pipeline.fit(x_train, y_train)
        val_pred = pipeline.predict(x_val)
        val_metrics = compute_metrics(y_val, val_pred)
        print(f"tune {best['kind']} C={C}: val macro-F1 {val_metrics['macro_f1']:.4f}", flush=True)
        if val_metrics["macro_f1"] >= tuned["val"]["macro_f1"]:
            tuned = {
                "kind": best["kind"],
                "C": C,
                "pipeline": pipeline,
                "val": val_metrics,
                "val_pred": val_pred,
            }
    test_pred = tuned["pipeline"].predict(x_test)
    test_proba = tuned["pipeline"].predict_proba(x_test)[:, 1]
    tuned_row = {
        "model": f"logreg_{tuned['kind']}_C{tuned.get('C', 1.0)}",
        "family": "classical",
        "features": tuned["kind"],
        "C": tuned.get("C", 1.0),
        "val": tuned["val"],
        "test": compute_metrics(y_test, test_pred),
        "selected_on": "validation_macro_f1",
    }
    results.append(tuned_row)
    coefficients = top_coefficients(tuned["pipeline"])

    svm = Pipeline(
        [
            ("features", build_features(tuned["kind"])),
            (
                "clf",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    dual=True,
                    random_state=SEED,
                    max_iter=3000,
                ),
            ),
        ]
    )
    svm.fit(x_train, y_train)
    svm_val = svm.predict(x_val)
    svm_test = svm.predict(x_test)
    results.append(
        {
            "model": f"linearsvc_{tuned['kind']}",
            "family": "classical",
            "features": tuned["kind"],
            "val": compute_metrics(y_val, svm_val),
            "test": compute_metrics(y_test, svm_test),
        }
    )
    print(
        f"linearsvc: val macro-F1 {results[-1]['val']['macro_f1']:.4f} | "
        f"test macro-F1 {results[-1]['test']['macro_f1']:.4f}",
        flush=True,
    )

    nb = Pipeline(
        [
            (
                "features",
                TfidfVectorizer(
                    preprocessor=minimal_clean,
                    ngram_range=(1, 1),
                    min_df=2,
                    max_features=40000,
                ),
            ),
            ("clf", MultinomialNB()),
        ]
    )
    nb.fit(x_train, y_train)
    nb_test = nb.predict(x_test)
    results.append(
        {
            "model": "multinomial_nb_word",
            "family": "classical",
            "features": "minimal_word_unigram",
            "val": compute_metrics(y_val, nb.predict(x_val)),
            "test": compute_metrics(y_test, nb_test),
        }
    )
    print(
        f"naive bayes: val macro-F1 {results[-1]['val']['macro_f1']:.4f} | "
        f"test macro-F1 {results[-1]['test']['macro_f1']:.4f}",
        flush=True,
    )

    return {
        "rows": results,
        "best_model_name": tuned_row["model"],
        "best_features": tuned["kind"],
        "best_C": tuned.get("C", 1.0),
        "coefficients": coefficients,
        "test_pred": np.asarray(test_pred, dtype=np.int64),
        "test_proba": np.asarray(test_proba, dtype=np.float32),
    }


class Vocab:
    def __init__(self, tokens_per_doc: list[list[str]], min_freq: int = 2, max_size: int = 25000):
        counts = Counter(token for doc in tokens_per_doc for token in doc)
        self.pad_idx = 0
        self.unk_idx = 1
        self.stoi = {"<pad>": 0, "<unk>": 1}
        for token, count in counts.most_common():
            if count < min_freq:
                continue
            if len(self.stoi) >= max_size:
                break
            self.stoi[token] = len(self.stoi)

    def encode(self, text: str, max_len: int = BILSTM_MAX_LEN) -> list[int]:
        normalized = normalize_urdu(text, keep_emoji=True, collapse_elongation=False)
        ids = [self.stoi.get(token, self.unk_idx) for token in tokenize(normalized)][:max_len]
        return ids or [self.unk_idx]


class BiLSTMDataset(Dataset):
    def __init__(self, texts, labels, vocab: Vocab):
        self.ids = [vocab.encode(text) for text in texts]
        self.labels = [int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.ids[index], self.labels[index]


def bilstm_collate(batch):
    lengths = torch.tensor([len(ids) for ids, _ in batch], dtype=torch.long)
    width = int(lengths.max())
    padded = torch.zeros(len(batch), width, dtype=torch.long)
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return padded, lengths, labels


class AttentionBiLSTM(nn.Module):
    """Word embeddings, bidirectional LSTM, and additive attention pooling.

    Attention is a better fit than a single final state: the sarcastic cue is
    often one emoji, a praise word, or a short quoted span, not the last token.
    """

    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden: int = 128, dropout: float = 0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden * 2, 2)

    def forward(self, tokens, lengths):
        embedded = self.dropout(self.embedding(tokens))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            output, batch_first=True, total_length=tokens.size(1)
        )
        scores = self.attention(output).squeeze(-1)
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        mask = positions >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(output * weights.unsqueeze(-1), dim=1)
        return self.classifier(self.dropout(context))


def _run_bilstm_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = []
    preds, golds = [], []
    for tokens, lengths, labels in loader:
        if training:
            optimizer.zero_grad()
        logits = model(tokens, lengths)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        losses.append(float(loss.item()))
        preds.extend(logits.argmax(dim=1).detach().cpu().numpy().tolist())
        golds.extend(labels.cpu().numpy().tolist())
    metrics = compute_metrics(golds, preds)
    metrics["loss"] = float(np.mean(losses))
    return metrics


def train_bilstm(x_train, y_train, x_val, y_val, x_test, y_test) -> dict:
    vocab = Vocab([tokenize(normalize_urdu(text)) for text in x_train])
    train_loader = DataLoader(
        BiLSTMDataset(x_train, y_train, vocab),
        batch_size=64,
        shuffle=True,
        collate_fn=bilstm_collate,
    )
    val_loader = DataLoader(
        BiLSTMDataset(x_val, y_val, vocab),
        batch_size=128,
        shuffle=False,
        collate_fn=bilstm_collate,
    )
    test_loader = DataLoader(
        BiLSTMDataset(x_test, y_test, vocab),
        batch_size=128,
        shuffle=False,
        collate_fn=bilstm_collate,
    )
    model = AttentionBiLSTM(len(vocab.stoi))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_val = -1.0
    patience = 0
    history = []
    for epoch in range(1, BILSTM_EPOCHS + 1):
        train_metrics = _run_bilstm_epoch(model, train_loader, criterion, optimizer)
        val_metrics = _run_bilstm_epoch(model, val_loader, criterion)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            f"bilstm epoch {epoch}: train macro-F1 {train_metrics['macro_f1']:.4f} | "
            f"val macro-F1 {val_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 2:
                break
    model.load_state_dict(best_state)
    test_metrics = _run_bilstm_epoch(model, test_loader, criterion)
    # Recover probabilities for error analysis.
    model.eval()
    probabilities = []
    with torch.no_grad():
        for tokens, lengths, _ in test_loader:
            logits = model(tokens, lengths)
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    ART.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "vocab": vocab.stoi},
        ART / "bilstm_attention.pt",
    )
    return {
        "model": "attention_bilstm",
        "family": "neural",
        "vocab_size": len(vocab.stoi),
        "val": {"macro_f1": best_val},
        "test": {k: v for k, v in test_metrics.items() if k != "loss"},
        "history": [
            {
                "epoch": item["epoch"],
                "train_macro_f1": item["train"]["macro_f1"],
                "val_macro_f1": item["val"]["macro_f1"],
            }
            for item in history
        ],
        "test_proba": np.asarray(probabilities, dtype=np.float32),
        "test_pred": (np.asarray(probabilities) >= 0.5).astype(np.int64),
    }


# History of the checkpoint in artifacts/bilstm_attention.pt. The file stores
# the best validation weights (epoch 3) but not the per-epoch log.
SAVED_BILSTM_HISTORY = [
    {"epoch": 1, "train_macro_f1": 0.6538, "val_macro_f1": 0.7224},
    {"epoch": 2, "train_macro_f1": 0.7670, "val_macro_f1": 0.7686},
    {"epoch": 3, "train_macro_f1": 0.7981, "val_macro_f1": 0.7867},
    {"epoch": 4, "train_macro_f1": 0.8257, "val_macro_f1": 0.7776},
    {"epoch": 5, "train_macro_f1": 0.8419, "val_macro_f1": 0.7817},
]


def evaluate_saved_bilstm(x_val, y_val, x_test, y_test) -> dict:
    """Score the attention BiLSTM checkpoint on the current val and test splits."""
    blob = torch.load(ART / "bilstm_attention.pt", map_location="cpu")
    vocab = Vocab.__new__(Vocab)
    vocab.pad_idx = 0
    vocab.unk_idx = 1
    vocab.stoi = blob["vocab"]
    model = AttentionBiLSTM(len(vocab.stoi))
    model.load_state_dict(blob["state_dict"])
    criterion = nn.CrossEntropyLoss()
    val_loader = DataLoader(
        BiLSTMDataset(x_val, y_val, vocab),
        batch_size=128,
        shuffle=False,
        collate_fn=bilstm_collate,
    )
    test_loader = DataLoader(
        BiLSTMDataset(x_test, y_test, vocab),
        batch_size=128,
        shuffle=False,
        collate_fn=bilstm_collate,
    )
    val_metrics = _run_bilstm_epoch(model, val_loader, criterion)
    model.eval()
    probabilities = []
    with torch.no_grad():
        for tokens, lengths, _ in test_loader:
            logits = model(tokens, lengths)
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    probabilities = np.asarray(probabilities, dtype=np.float32)
    test_pred = (probabilities >= 0.5).astype(np.int64)
    print(
        f"loaded bilstm: val macro-F1 {val_metrics['macro_f1']:.4f} | "
        f"test macro-F1 {f1_score(y_test, test_pred, average='macro'):.4f}",
        flush=True,
    )
    return {
        "model": "attention_bilstm",
        "family": "neural",
        "vocab_size": len(vocab.stoi),
        "val": {"macro_f1": val_metrics["macro_f1"]},
        "test": compute_metrics(y_test, test_pred),
        "history": SAVED_BILSTM_HISTORY,
        "test_proba": probabilities,
        "test_pred": test_pred,
    }


class TransformerDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = [int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.labels[index],
        }


def transformer_collate(batch, pad_id: int):
    width = max(len(item["input_ids"]) for item in batch)
    input_ids, mask, labels = [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        mask.append(item["attention_mask"] + [0] * pad)
        labels.append(item["labels"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _transformer_epoch(model, loader, optimizer=None, scheduler=None, log_every: int = 100):
    from tqdm import tqdm

    training = optimizer is not None
    model.train(training)
    losses, preds, golds, probs = [], [], [], []
    iterator = tqdm(loader, desc="train" if training else "eval", mininterval=15, leave=False)
    for step, batch in enumerate(iterator, start=1):
        if training:
            optimizer.zero_grad()
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        if training:
            outputs.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        losses.append(float(outputs.loss.item()))
        prob = torch.softmax(outputs.logits.detach(), dim=1)[:, 1]
        pred = outputs.logits.argmax(dim=1)
        probs.extend(prob.cpu().numpy().tolist())
        preds.extend(pred.cpu().numpy().tolist())
        golds.extend(batch["labels"].cpu().numpy().tolist())
        if training and step % log_every == 0:
            print(
                f"  step {step}/{len(loader)} loss {float(np.mean(losses[-log_every:])):.4f}",
                flush=True,
            )
    metrics = compute_metrics(golds, preds)
    metrics["loss"] = float(np.mean(losses))
    return metrics, np.asarray(probs, dtype=np.float32)


def train_transformer(x_train, y_train, x_val, y_val, x_test, y_test) -> dict:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    # Subword models already saw Urdu orthography in pretraining. Heavy letter
    # merging would move text away from that vocabulary, so only URLs are stripped.
    texts = {
        "train": [minimal_clean(text) for text in x_train],
        "val": [minimal_clean(text) for text in x_val],
        "test": [minimal_clean(text) for text in x_test],
    }
    print(f"loading {TRANSFORMER_NAME}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_NAME)
    sample = tokenizer(texts["train"][:2000], truncation=True, padding=False)
    lengths = np.asarray([len(ids) for ids in sample["input_ids"]])
    # 64 WordPiece tokens covers the great majority of these short posts and
    # keeps CPU fine-tuning tractable. Longer posts are truncated.
    max_len = 64
    covered = float(np.mean(lengths <= max_len))
    print(
        f"transformer max_length {max_len} "
        f"(sample p95 {np.percentile(lengths, 95):.0f}, coverage {covered:.1%})",
        flush=True,
    )

    def encode(split):
        return tokenizer(
            texts[split],
            truncation=True,
            padding=False,
            max_length=max_len,
        )

    pad_id = tokenizer.pad_token_id
    loaders = {}
    for split, labels in (("train", y_train), ("val", y_val), ("test", y_test)):
        dataset = TransformerDataset(encode(split), labels)
        loaders[split] = DataLoader(
            dataset,
            batch_size=TRANSFORMER_BATCH,
            shuffle=(split == "train"),
            collate_fn=lambda batch: transformer_collate(batch, pad_id),
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_NAME, num_labels=2
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = TRANSFORMER_EPOCHS * len(loaders["train"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * steps)), num_training_steps=steps
    )
    best_val = -1.0
    history = []
    for epoch in range(1, TRANSFORMER_EPOCHS + 1):
        started = time.time()
        train_metrics, _ = _transformer_epoch(model, loaders["train"], optimizer, scheduler)
        val_metrics, _ = _transformer_epoch(model, loaders["val"])
        history.append(
            {
                "epoch": epoch,
                "train_macro_f1": train_metrics["macro_f1"],
                "val_macro_f1": val_metrics["macro_f1"],
                "seconds": round(time.time() - started, 1),
            }
        )
        print(
            f"transformer epoch {epoch}: train macro-F1 {train_metrics['macro_f1']:.4f} | "
            f"val macro-F1 {val_metrics['macro_f1']:.4f} | {history[-1]['seconds']}s",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            # Write the best weights immediately so a long CPU run can be resumed.
            torch.save(model.state_dict(), ART / "distilbert_urdu_sarcasm.pt")
            print(f"saved checkpoint val macro-F1 {best_val:.4f}", flush=True)
    model.load_state_dict(torch.load(ART / "distilbert_urdu_sarcasm.pt", map_location="cpu"))
    test_metrics, test_proba = _transformer_epoch(model, loaders["test"])
    del model
    return {
        "model": TRANSFORMER_NAME,
        "family": "transformer",
        "max_length": max_len,
        "epochs_ran": len(history),
        "val": {"macro_f1": best_val},
        "test": {k: v for k, v in test_metrics.items() if k != "loss"},
        "history": history,
        "test_proba": test_proba,
        "test_pred": (test_proba >= 0.5).astype(np.int64),
    }


# One epoch of fine-tuning produced artifacts/distilbert_urdu_sarcasm.pt.
# The second epoch was interrupted, so this checkpoint is the completed run.
SAVED_TRANSFORMER_HISTORY = [
    {"epoch": 1, "train_macro_f1": 0.7627, "val_macro_f1": 0.7910, "seconds": 4971.1}
]


def _transformer_loaders(x_train, y_train, x_val, y_val, x_test, y_test, max_len: int = 64):
    from transformers import AutoTokenizer

    texts = {
        "train": [minimal_clean(text) for text in x_train],
        "val": [minimal_clean(text) for text in x_val],
        "test": [minimal_clean(text) for text in x_test],
    }
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_NAME)
    pad_id = tokenizer.pad_token_id

    def encode(split):
        return tokenizer(texts[split], truncation=True, padding=False, max_length=max_len)

    loaders = {}
    for split, labels in (("train", y_train), ("val", y_val), ("test", y_test)):
        dataset = TransformerDataset(encode(split), labels)
        loaders[split] = DataLoader(
            dataset,
            batch_size=TRANSFORMER_BATCH,
            shuffle=False,
            collate_fn=lambda batch: transformer_collate(batch, pad_id),
        )
    return loaders


def evaluate_saved_transformer(x_train, y_train, x_val, y_val, x_test, y_test) -> dict:
    """Score the fine-tuned DistilBERT checkpoint. Does not continue training."""
    from transformers import AutoModelForSequenceClassification

    print(f"loading fine-tuned {TRANSFORMER_NAME}", flush=True)
    loaders = _transformer_loaders(x_train, y_train, x_val, y_val, x_test, y_test, max_len=64)
    model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_NAME, num_labels=2)
    model.load_state_dict(torch.load(ART / "distilbert_urdu_sarcasm.pt", map_location="cpu"))
    val_metrics, _ = _transformer_epoch(model, loaders["val"])
    test_metrics, test_proba = _transformer_epoch(model, loaders["test"])
    print(
        f"loaded transformer: val macro-F1 {val_metrics['macro_f1']:.4f} | "
        f"test macro-F1 {test_metrics['macro_f1']:.4f}",
        flush=True,
    )
    del model
    return {
        "model": TRANSFORMER_NAME,
        "family": "transformer",
        "max_length": 64,
        "epochs_ran": 1,
        "val": {"macro_f1": val_metrics["macro_f1"]},
        "test": {k: v for k, v in test_metrics.items() if k != "loss"},
        "history": SAVED_TRANSFORMER_HISTORY,
        "test_proba": test_proba,
        "test_pred": (test_proba >= 0.5).astype(np.int64),
    }


def plot_confusion(cm, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-sarcastic", "Sarcastic"],
        yticklabels=["Non-sarcastic", "Sarcastic"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(rows: list[dict], path: Path) -> None:
    # One bar per final system, not every C during the ablation grid.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [row["name"] for row in rows]
    vals = [row["macro_f1"] for row in rows]
    colors = ["#4C78A8" if row["family"] == "classical" else "#54A24B" if row["family"] == "neural" else "#E45756" for row in rows]
    ax.barh(names[::-1], vals[::-1], color=colors[::-1])
    ax.set_xlabel("Test macro-F1")
    ax.set_xlim(0, 1)
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def phenomenon_tags(text: str) -> list[str]:
    tags = []
    raw = str(text)
    normalized = normalize_urdu(raw)
    tokens = tokenize(normalized)
    if EMOJI_RE.search(raw):
        tags.append("emoji")
    if LAUGH_EMOJI_RE.search(raw) or any(is_laugh_token(tok) for tok in tokens):
        tags.append("laughter")
    if re.search(r"[A-Za-z]", raw) and re.search(r"[\u0600-\u06FF]", raw):
        tags.append("code-mixing")
    if any(tok in NEGATION for tok in tokens):
        tags.append("negation")
    if ELONGATION_RE.search(raw):
        tags.append("elongation / spelling play")
    if len(tokens) <= 4:
        tags.append("short / low context")
    if re.search(r"[\"«»]|''|``", raw):
        tags.append("quoted speech")
    if not tags:
        tags.append("context or idiom")
    return tags


def error_analysis(texts, y_true, predictions: dict) -> dict:
    """High-confidence mistakes of the best model, plus slice scores."""
    y_true = np.asarray(y_true)
    best_name = max(predictions, key=lambda name: f1_score(y_true, predictions[name]["pred"], average="macro"))
    best = predictions[best_name]
    wrong = np.where(best["pred"] != y_true)[0]
    confidence = np.where(best["pred"] == 1, best["proba"], 1.0 - best["proba"])
    order = wrong[np.argsort(-confidence[wrong])]
    examples = []
    seen_tags = Counter()
    for index in order:
        tags = phenomenon_tags(texts[index])
        # Prefer a spread of linguistic phenomena, then fill with confident errors.
        if len(examples) < 12 and all(seen_tags[tag] >= 2 for tag in tags):
            continue
        examples.append(
            {
                "text": texts[index],
                "true_label": int(y_true[index]),
                "predicted_label": int(best["pred"][index]),
                "sarcasm_probability": float(best["proba"][index]),
                "tags": tags,
                "model_predictions": {
                    name: int(predictions[name]["pred"][index]) for name in predictions
                },
            }
        )
        seen_tags.update(tags)
        if len(examples) >= 12:
            break
    if len(examples) < 10:
        for index in order:
            if any(item["text"] == texts[index] for item in examples):
                continue
            examples.append(
                {
                    "text": texts[index],
                    "true_label": int(y_true[index]),
                    "predicted_label": int(best["pred"][index]),
                    "sarcasm_probability": float(best["proba"][index]),
                    "tags": phenomenon_tags(texts[index]),
                    "model_predictions": {
                        name: int(predictions[name]["pred"][index]) for name in predictions
                    },
                }
            )
            if len(examples) >= 12:
                break

    slices = {}
    masks = {
        "laugh_emoji": np.array([bool(LAUGH_EMOJI_RE.search(t)) for t in texts]),
        "any_emoji": np.array([bool(EMOJI_RE.search(t)) for t in texts]),
        "code_mixed": np.array(
            [bool(re.search(r"[A-Za-z]", t) and re.search(r"[\u0600-\u06FF]", t)) for t in texts]
        ),
        "negation": np.array(
            [any(tok in NEGATION for tok in tokenize(normalize_urdu(t))) for t in texts]
        ),
        "short_text": np.array([len(tokenize(normalize_urdu(t))) <= 4 for t in texts]),
        "elongation": np.array([bool(ELONGATION_RE.search(t)) for t in texts]),
    }
    for name, mask in masks.items():
        if mask.sum() < 20:
            continue
        slices[name] = {
            "support": int(mask.sum()),
            **compute_metrics(y_true[mask], best["pred"][mask]),
        }
    return {"model": best_name, "examples": examples, "slices": slices}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def save_json(path: Path, payload) -> None:
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def representative_examples(df: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    examples = {}
    for label, name in ((1, "sarcastic"), (0, "non_sarcastic")):
        pool = df.loc[df["is_sarcastic"] == label, "urdu_text"].astype(str)
        medium = pool[pool.str.len().between(40, 140)]
        choice = medium if len(medium) >= 3 else pool
        pick = rng.choice(choice.to_numpy(), size=3, replace=False)
        examples[name] = [str(text) for text in pick]
    return examples


def run() -> dict:
    set_seed(SEED)
    torch.set_num_threads(8)
    ART.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    print("loading data", flush=True)
    raw = load_frame()
    labeled = raw.dropna(subset=["urdu_text", "is_sarcastic"]).copy()
    labeled["urdu_text"] = labeled["urdu_text"].astype(str)
    labeled = labeled[labeled["urdu_text"].str.strip() != ""]
    labeled["is_sarcastic"] = labeled["is_sarcastic"].astype(int)
    modeling, dup_stats = resolve_duplicates(labeled)
    eda = explore(raw, modeling, dup_stats)
    eda["examples"] = representative_examples(modeling)
    save_json(ART / "eda.json", eda)
    print(json.dumps({k: eda[k] for k in ("modeling_rows", "naive_split_leakage", "emoji_rate_by_class")}, ensure_ascii=False, indent=2), flush=True)

    x_train, y_train, x_val, y_val, x_test, y_test = stratified_splits(modeling)
    split_info = {
        "train": int(len(x_train)),
        "validation": int(len(x_val)),
        "test": int(len(x_test)),
        "train_sarcastic_rate": float(np.mean(y_train)),
        "validation_sarcastic_rate": float(np.mean(y_val)),
        "test_sarcastic_rate": float(np.mean(y_test)),
    }
    save_json(ART / "split.json", split_info)
    print("split", split_info, flush=True)

    print("classical models", flush=True)
    classical = train_classical(x_train, y_train, x_val, y_val, x_test, y_test)
    print("bilstm", flush=True)
    if (ART / "bilstm_attention.pt").exists():
        bilstm = evaluate_saved_bilstm(x_val, y_val, x_test, y_test)
    else:
        bilstm = train_bilstm(x_train, y_train, x_val, y_val, x_test, y_test)
    print("transformer", flush=True)
    if (ART / "distilbert_urdu_sarcasm.pt").exists():
        transformer = evaluate_saved_transformer(
            x_train, y_train, x_val, y_val, x_test, y_test
        )
    else:
        transformer = train_transformer(x_train, y_train, x_val, y_val, x_test, y_test)

    np.savez_compressed(
        ART / "test_predictions.npz",
        y_test=np.asarray(y_test, dtype=np.int64),
        logreg_pred=classical["test_pred"],
        logreg_proba=classical["test_proba"],
        bilstm_pred=bilstm["test_pred"],
        bilstm_proba=bilstm["test_proba"],
        transformer_pred=transformer["test_pred"],
        transformer_proba=transformer["test_proba"],
    )
    (ART / "test_texts.json").write_text(
        json.dumps(list(x_test), ensure_ascii=False), encoding="utf-8"
    )

    comparison = []
    for row in classical["rows"]:
        comparison.append(
            {
                "name": row["model"],
                "family": "classical",
                "val_macro_f1": row["val"]["macro_f1"],
                "test_macro_f1": row["test"]["macro_f1"],
                "test": row["test"],
            }
        )
    comparison.append(
        {
            "name": "attention_bilstm",
            "family": "neural",
            "val_macro_f1": bilstm["val"]["macro_f1"],
            "test_macro_f1": bilstm["test"]["macro_f1"],
            "test": bilstm["test"],
        }
    )
    comparison.append(
        {
            "name": "distilbert_multilingual",
            "family": "transformer",
            "val_macro_f1": transformer["val"]["macro_f1"],
            "test_macro_f1": transformer["test"]["macro_f1"],
            "test": transformer["test"],
        }
    )

    logreg_cm = next(
        row["test"]["confusion_matrix"]
        for row in classical["rows"]
        if row["model"] == classical["best_model_name"]
    )
    plot_confusion(logreg_cm, "Logistic regression", FIG / "cm_logreg.png")
    plot_confusion(bilstm["test"]["confusion_matrix"], "Attention BiLSTM", FIG / "cm_bilstm.png")
    plot_confusion(
        transformer["test"]["confusion_matrix"],
        "DistilBERT multilingual",
        FIG / "cm_transformer.png",
    )
    highlight = [
        row
        for row in comparison
        if row["name"]
        in {
            classical["best_model_name"],
            "multinomial_nb_word",
            f"linearsvc_{classical['best_features']}",
            "attention_bilstm",
            "distilbert_multilingual",
        }
    ]
    plot_comparison(
        [{"name": row["name"], "macro_f1": row["test_macro_f1"], "family": row["family"]} for row in highlight],
        FIG / "model_comparison.png",
    )

    predictions = {
        "logreg": {"pred": classical["test_pred"], "proba": classical["test_proba"]},
        "bilstm": {"pred": bilstm["test_pred"], "proba": bilstm["test_proba"]},
        "transformer": {"pred": transformer["test_pred"], "proba": transformer["test_proba"]},
    }
    errors = error_analysis(x_test, y_test, predictions)

    payload = {
        "split": split_info,
        "classical_best": classical["best_model_name"],
        "classical_best_features": classical["best_features"],
        "classical_best_C": classical["best_C"],
        "coefficients": classical["coefficients"],
        "bilstm_history": bilstm["history"],
        "bilstm_vocab_size": bilstm["vocab_size"],
        "transformer_history": transformer["history"],
        "transformer_max_length": transformer["max_length"],
        "comparison": comparison,
        "errors": errors,
        "reports": {
            "logreg": classification_report(
                y_test, classical["test_pred"], target_names=["non-sarcastic", "sarcastic"], digits=3
            ),
            "bilstm": classification_report(
                y_test, bilstm["test_pred"], target_names=["non-sarcastic", "sarcastic"], digits=3
            ),
            "transformer": classification_report(
                y_test,
                transformer["test_pred"],
                target_names=["non-sarcastic", "sarcastic"],
                digits=3,
            ),
        },
    }
    save_json(ART / "results.json", payload)
    save_json(ART / "error_examples.json", errors)
    print("best classical", classical["best_model_name"], flush=True)
    print("test macro-F1 logreg", next(r["test_macro_f1"] for r in comparison if r["name"] == classical["best_model_name"]), flush=True)
    print("test macro-F1 bilstm", bilstm["test"]["macro_f1"], flush=True)
    print("test macro-F1 transformer", transformer["test"]["macro_f1"], flush=True)
    print("wrote", ART / "results.json", flush=True)
    return payload


if __name__ == "__main__":
    run()
