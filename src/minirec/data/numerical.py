"""CORE — Data Pipeline. Apply imputation once to raw features before normalization."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Vector = NDArray[np.float64]
TRANSFORM = "signed_log1p_standardization"


def handle_missing_dense(df: pd.DataFrame, dense_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in dense_cols:
        flag = f"{col}_missing"
        if flag in out:
            raise ValueError(f"{flag} already exists. Start from raw data.")
        out[flag] = out[col].isna().astype("float32")
        out[col] = out[col].fillna(0)
    return out


def signed_log_transform(x: Vector) -> Vector:
    return np.sign(x) * np.log1p(np.abs(x))


def _validate(cols: list[str], mean: Vector, std: Vector) -> None:
    if not isinstance(cols, list) or not cols or not all(isinstance(c, str) and c for c in cols):
        raise ValueError("Expected a nonempty list of feature names")
    if len(set(cols)) != len(cols):
        raise ValueError("Duplicate features")
    for arr in (mean, std):
        if arr.shape != (len(cols),) or not np.isfinite(arr).all():
            raise ValueError("Invalid shape or non-finite statistics")
    if (std <= 0).any():
        raise ValueError("Standard deviations must be positive")


def fit_dense_normalizer(train_df: pd.DataFrame, dense_cols: list[str]) -> tuple[Vector, Vector]:
    if train_df.empty:
        raise ValueError("Empty training data")
    x = signed_log_transform(train_df[dense_cols].to_numpy(dtype=np.float64))
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    std[np.ptp(x, axis=0) == 0] = 1.0
    _validate(dense_cols, mean, std)
    return mean, std


def transform_dense(df: pd.DataFrame, dense_cols: list[str], mean: Vector, std: Vector) -> pd.DataFrame:
    _validate(dense_cols, mean, std)
    out = df.copy()
    x = signed_log_transform(df[dense_cols].to_numpy(dtype=np.float64))
    values = ((x - mean) / std).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Check missing values and input range")
    out[dense_cols] = values
    return out


def save_dense_normalizer(path: str | Path, dense_cols: list[str], mean: Vector, std: Vector) -> None:
    _validate(dense_cols, mean, std)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = dict(version=1, transform=TRANSFORM, dense_cols=dense_cols,
                    mean=mean.tolist(), std=std.tolist())
    path.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")


def load_dense_normalizer(path: str | Path) -> tuple[list[str], Vector, Vector]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or data.get("transform") != TRANSFORM:
        raise ValueError("Unsupported normalizer")
    try:
        cols = data["dense_cols"]
        mean = np.asarray(data["mean"], dtype=np.float64)
        std = np.asarray(data["std"], dtype=np.float64)
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed normalizer") from exc
    _validate(cols, mean, std)
    return cols, mean, std
