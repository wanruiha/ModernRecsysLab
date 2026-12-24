"""CORE — Data Pipeline. Each feature has its own index space."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_IDX = 0
OOV_IDX = 1
FIRST_KNOWN_IDX = 2
Vocab = dict[str, int]
Vocabs = dict[str, Vocab]


def build_vocab(series: pd.Series) -> Vocab:
    categories = sorted(series.dropna().unique())
    return {value: i for i, value in enumerate(categories, FIRST_KNOWN_IDX)}


def build_all_vocabs(train_df: pd.DataFrame, sparse_cols: list[str]) -> Vocabs:
    return {col: build_vocab(train_df[col]) for col in sparse_cols}


def get_cardinalities(vocabs: Vocabs) -> dict[str, int]:
    return {col: len(vocab) + FIRST_KNOWN_IDX for col, vocab in vocabs.items()}


def encode_categorical(series: pd.Series, vocab: Vocab) -> pd.Series:
    missing = series.isna()
    mapped = series.astype(object).map(vocab)
    return mapped.fillna(OOV_IDX).mask(missing, MISSING_IDX).astype(np.int64)


def encode_all_categoricals(df: pd.DataFrame, sparse_cols: list[str], vocabs: Vocabs) -> pd.DataFrame:
    out = df.copy()
    for col in sparse_cols:
        out[col] = encode_categorical(df[col], vocabs[col])
    return out


def save_vocabs(path: str | Path, vocabs: Vocabs) -> None:
    """Save string-keyed per-column vocabularies to UTF-8 JSON, preserving order."""
    for column, vocab in vocabs.items():
        for category in vocab:
            if not isinstance(category, str):
                raise ValueError(f"{column}: expected a string category, got {category!r}")
    result = {
        "version": 1,
        "vocabs": vocabs
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocabs(path: str | Path) -> Vocabs:
    """Read a version 1 JSON file and return its original per-column mappings."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Unsupported vocabulary version")
    vocabs = data.get("vocabs")
    if not isinstance(vocabs, dict):
        raise ValueError("Missing or invalid vocabs")
    return vocabs
