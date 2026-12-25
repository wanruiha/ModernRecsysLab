import json
import shutil

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from minirec.models.lr import LogisticRegression

from minirec.data.criteo import (
    DATA_PATH,
    DENSE_COLS,
    SPARSE_COLS,
    split_criteo,
)

from minirec.data.dataset import (
    CriteoDataset,
    ALL_DENSE_COLS,
)

from minirec.data.preprocessing import CriteoPreprocessor

from minirec.data.numerical import (
    save_dense_normalizer,
    load_dense_normalizer,
)

from minirec.data.categorical import (
    MISSING_IDX,
    OOV_IDX,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "lr"
    / "lr_wd_0.0001.pt"
)

BUNDLE_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "lr_v1"
)

DEVICE = torch.device("cpu")

BUNDLE_VERSION = 1


# ============================================================
# CORE — Model Bundle
# ============================================================

@dataclass
class ModelBundle:
    """All components required for model inference."""

    model: LogisticRegression
    preprocessor: CriteoPreprocessor
    metadata: dict[str, Any]


# ============================================================
# CORE — JSON Utilities
# ============================================================

def save_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    """Save a dictionary to JSON."""

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def load_json(
    path: Path,
) -> dict[str, Any]:
    """Load a dictionary from JSON."""

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# CORE — Export Bundle
# ============================================================

def export_bundle(
    checkpoint_path: Path,
    preprocessor: CriteoPreprocessor,
    bundle_dir: Path,
) -> None:
    """Export model weights and preprocessing artifacts."""

    bundle_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if (
        preprocessor.mean is None
        or preprocessor.std is None
        or preprocessor.vocabs is None
    ):
        raise RuntimeError(
            "Preprocessor has not been fitted"
        )

    # Save model checkpoint
    shutil.copy2(
        checkpoint_path,
        bundle_dir / "model.pt",
    )

    # TODO 1:
    # Save the fitted numerical normalizer.
    #
    # Reuse save_dense_normalizer(
    #     path,
    #     dense_cols,
    #     mean,
    #     std,
    # )
    #
    # Filename: dense_normalizer.json
    save_dense_normalizer(bundle_dir / 'dense_normalizer.json', 
                          preprocessor.dense_cols, preprocessor.mean, preprocessor.std)

    # TODO 2:
    # Save categorical vocabularies.
    #
    # Use save_json().
    # Filename: vocabs.json
    save_json(bundle_dir / 'vocabs.json', preprocessor.vocabs)
    

    # Save feature schema and model information
    metadata = {
        "bundle_version": BUNDLE_VERSION,
        "model_type": "logistic_regression",
        "dense_cols": preprocessor.dense_cols,
        "sparse_cols": preprocessor.sparse_cols,
        "all_dense_cols": ALL_DENSE_COLS,
        "num_dense": int(checkpoint["num_dense"]),
        "cardinalities": [
            int(value)
            for value in checkpoint["cardinalities"]
        ],
        "initial_ctr": float(checkpoint["initial_ctr"]),
        "missing_idx": MISSING_IDX,
        "oov_idx": OOV_IDX,
        "val_auc": float(checkpoint["val_auc"]),
        "val_logloss": float(checkpoint["val_logloss"]),
    }

    save_json(
        bundle_dir / "metadata.json",
        metadata,
    )


# ============================================================
# CORE — Load Bundle
# ============================================================

def load_bundle(
    bundle_dir: Path,
    device: torch.device,
) -> ModelBundle:
    """Restore the complete inference environment."""

    metadata = load_json(
        bundle_dir / "metadata.json"
    )

    if metadata["bundle_version"] != BUNDLE_VERSION:
        raise ValueError("Unsupported bundle version")

    if metadata["model_type"] != "logistic_regression":
        raise ValueError("Unsupported model type")

    checkpoint = torch.load(
        bundle_dir / "model.pt",
        map_location="cpu",
        weights_only=True,
    )

    # Verify checkpoint and metadata compatibility
    if (
        checkpoint["num_dense"] != metadata["num_dense"]
        or checkpoint["cardinalities"]
        != metadata["cardinalities"]
        or checkpoint["initial_ctr"]
        != metadata["initial_ctr"]
    ):
        raise ValueError(
            "Checkpoint and metadata do not match"
        )

    # TODO 3:
    # Reconstruct LogisticRegression.
    # Restore trained weights.
    # Move model to device.
    # Switch to evaluation mode.
    #     model = LogisticRegression(
    #     num_dense=checkpoint['num_dense'],
    #     cardinalities=checkpoint['cardinalities'],
    #     initial_ctr=checkpoint['initial_ctr']
    # )
    model = LogisticRegression(
        num_dense=checkpoint["num_dense"], 
        cardinalities=checkpoint["cardinalities"], 
        initial_ctr=checkpoint["initial_ctr"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load numerical parameters
    dense_cols, mean, std = load_dense_normalizer(
        bundle_dir / "dense_normalizer.json"
    )

    if dense_cols != metadata["dense_cols"]:
        raise ValueError(
            "Numerical feature order mismatch"
        )

    # Load categorical parameters
    vocabs = load_json(
        bundle_dir / "vocabs.json"
    )

    # TODO 4:
    # Reconstruct CriteoPreprocessor.
    #
    # IMPORTANT:
    # Do not call fit().
    #
    # Restore:
    #   preprocessor.mean
    #   preprocessor.std
    #   preprocessor.vocabs

    preprocessor = CriteoPreprocessor(
        metadata['dense_cols'],
        metadata['sparse_cols']
    )
    preprocessor.mean = mean
    preprocessor.std = std
    preprocessor.vocabs = vocabs

    bundle = ModelBundle(
        model=model,
        preprocessor=preprocessor,
        metadata=metadata,
    )

    validate_bundle(bundle)

    return bundle


# ============================================================
# CORE — Bundle Validation
# ============================================================

def validate_bundle(
    bundle: ModelBundle,
) -> None:
    """Validate model and preprocessing compatibility."""

    model = bundle.model
    preprocessor = bundle.preprocessor
    metadata = bundle.metadata

    if model.training:
        raise ValueError(
            "Model must be in evaluation mode"
        )

    if (
        preprocessor.mean is None
        or preprocessor.std is None
        or preprocessor.vocabs is None
    ):
        raise ValueError(
            "Incomplete preprocessing parameters"
        )

    # Validate feature schema
    if metadata["dense_cols"] != DENSE_COLS:
        raise ValueError("Dense feature schema mismatch")

    if metadata["sparse_cols"] != SPARSE_COLS:
        raise ValueError("Sparse feature schema mismatch")

    if metadata["all_dense_cols"] != ALL_DENSE_COLS:
        raise ValueError("Dense feature order mismatch")

    if metadata["missing_idx"] != MISSING_IDX:
        raise ValueError("MISSING index mismatch")

    if metadata["oov_idx"] != OOV_IDX:
        raise ValueError("OOV index mismatch")

    if set(preprocessor.vocabs) != set(SPARSE_COLS):
        raise ValueError("Vocabulary fields mismatch")

    # Validate dense feature count
    if model.dense_linear.in_features != len(ALL_DENSE_COLS):
        raise ValueError("Dense feature count mismatch")

    # Validate embedding table count
    if len(model.embeddings) != len(SPARSE_COLS):
        raise ValueError("Embedding table count mismatch")

    # TODO 5:
    # Validate every embedding table's cardinality.
    #
    # Each vocabulary needs two additional indices:
    # MISSING_IDX and OOV_IDX.
    #
    # Compare:
    #   len(preprocessor.vocabs[col]) + 2
    # with:
    #   model.embeddings[i].num_embeddings
    #
    # Raise ValueError if they do not match.

    for i, col in enumerate(SPARSE_COLS):

        vocab = preprocessor.vocabs[col]

        expected_cardinality = len(vocab) + 2

        actual_cardinality = (
            model.embeddings[i].num_embeddings
        )

        if expected_cardinality != actual_cardinality:
            raise ValueError(
                f"Cardinality mismatch for {col}: "
                f"expected={expected_cardinality}, "
                f"actual={actual_cardinality}"
            )

        expected_indices = set(
            range(2, len(vocab) + 2)
        )

        if set(vocab.values()) != expected_indices:
            raise ValueError(
                f"Invalid vocabulary indices for {col}"
            )


# ============================================================
# TEST — Artifact Files
# ============================================================

def test_bundle_files(
    bundle_dir: Path,
) -> None:
    """Verify that all required files exist."""

    expected_files = [
        "model.pt",
        "dense_normalizer.json",
        "vocabs.json",
        "metadata.json",
    ]

    for filename in expected_files:
        path = bundle_dir / filename

        assert path.is_file(), filename
        assert path.stat().st_size > 0, filename

    print("✅ Bundle file tests passed")


# ============================================================
# TEST — Preprocessor Restoration
# ============================================================

def test_preprocessor_restoration(
    original: CriteoPreprocessor,
    restored: CriteoPreprocessor,
    raw_df: pd.DataFrame,
) -> None:
    """Verify that serialization preserves preprocessing."""

    assert original.dense_cols == restored.dense_cols
    assert original.sparse_cols == restored.sparse_cols

    assert original.mean is not None
    assert original.std is not None
    assert restored.mean is not None
    assert restored.std is not None

    np.testing.assert_array_equal(
        original.mean,
        restored.mean,
    )

    np.testing.assert_array_equal(
        original.std,
        restored.std,
    )

    assert original.vocabs == restored.vocabs

    original_df = original.transform(raw_df)

    restored_df = restored.transform(raw_df)

    pd.testing.assert_frame_equal(
        original_df,
        restored_df,
    )

    print("✅ Preprocessor restoration tests passed")


# ============================================================
# TEST — Model Restoration
# ============================================================

def test_model_restoration(
    bundle: ModelBundle,
    checkpoint_path: Path,
) -> None:
    """Verify that every trained parameter is restored."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    expected_state = checkpoint["model_state_dict"]
    actual_state = bundle.model.state_dict()

    assert expected_state.keys() == actual_state.keys()

    for name, expected_tensor in expected_state.items():

        torch.testing.assert_close(
            actual_state[name].cpu(),
            expected_tensor.cpu(),
            rtol=0,
            atol=0,
        )

    assert not bundle.model.training

    assert (
        next(bundle.model.parameters()).device
        == DEVICE
    )

    print("✅ Model restoration tests passed")


# ============================================================
# TEST — Missing and OOV Features
# ============================================================

def test_missing_and_oov(
    bundle: ModelBundle,
    raw_df: pd.DataFrame,
) -> None:
    """Verify missing and unknown feature handling."""

    sample = raw_df.iloc[:2].copy()
    sample = sample.reset_index(drop=True)

    dense_col = DENSE_COLS[0]
    sparse_col = SPARSE_COLS[0]

    sample[dense_col] = sample[dense_col].astype(
        "float64"
    )

    sample[sparse_col] = sample[sparse_col].astype(
        "object"
    )

    sample.loc[0, dense_col] = np.nan
    sample.loc[0, sparse_col] = None

    sample.loc[1, sparse_col] = (
        "__UNSEEN_CATEGORY_FOR_TEST__"
    )

    processed = bundle.preprocessor.transform(sample)

    assert processed.loc[
        0, f"{dense_col}_missing"
    ] == 1

    assert processed.loc[
        0, sparse_col
    ] == MISSING_IDX

    assert processed.loc[
        1, sparse_col
    ] == OOV_IDX

    assert np.isfinite(
        processed[ALL_DENSE_COLS].to_numpy()
    ).all()

    print("✅ Missing and OOV tests passed")


# ============================================================
# TEST — Invalid Bundle
# ============================================================

def test_invalid_bundle(
    bundle: ModelBundle,
    bundle_dir: Path,
) -> None:
    """Verify that inconsistent artifacts are rejected."""

    # Test 1: Invalid vocabulary cardinality

    vocabs = bundle.preprocessor.vocabs

    assert vocabs is not None

    col = SPARSE_COLS[0]
    original_vocab = vocabs[col]

    vocabs[col] = {}

    try:
        validate_bundle(bundle)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid vocabulary was accepted"
        )
    finally:
        vocabs[col] = original_vocab

    # Test 2: Invalid feature order

    original_cols = bundle.metadata["sparse_cols"]

    bundle.metadata["sparse_cols"] = list(
        reversed(original_cols)
    )

    try:
        validate_bundle(bundle)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid feature order was accepted"
        )
    finally:
        bundle.metadata["sparse_cols"] = original_cols

    # Test 3: Invalid bundle version
    # Use a temporary directory to protect real artifacts.

    with TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir) / "invalid_bundle"

        shutil.copytree(bundle_dir, temp_path)

        metadata = load_json(
            temp_path / "metadata.json"
        )

        metadata["bundle_version"] = 999

        save_json(
            temp_path / "metadata.json",
            metadata,
        )

        try:
            load_bundle(temp_path, DEVICE)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid bundle version was accepted"
            )

    # Ensure the original bundle is still valid.
    validate_bundle(bundle)

    print("✅ Invalid bundle tests passed")


# ============================================================
# TEST — Validation Metric Consistency
# ============================================================

def test_validation_metrics(
    bundle: ModelBundle,
    raw_val_df: pd.DataFrame,
) -> None:
    """Check that the bundle reproduces validation metrics."""

    from minirec.training.train_lr import evaluate

    val_df = bundle.preprocessor.transform(
        raw_val_df
    )

    dataset = CriteoDataset(val_df)

    loader = DataLoader(
        dataset,
        batch_size=1024,
        shuffle=False,
    )

    metrics = evaluate(
        bundle.model,
        loader,
        nn.BCEWithLogitsLoss(),
        DEVICE,
    )

    assert abs(
        metrics["auc"] - bundle.metadata["val_auc"]
    ) < 1e-6

    assert abs(
        metrics["logloss"] - bundle.metadata["val_logloss"]
    ) < 1e-6

    print("✅ Validation metrics reproduced")
    print(f"Validation AUC: {metrics['auc']:.6f}")
    print(f"Validation LogLoss: {metrics['logloss']:.6f}")


# ============================================================
# MAIN — One-Time Bundle Export
# ============================================================

def main() -> None:
    """Export and verify the first LR serving bundle."""

    print("===== Preparing Training Data =====")

    raw_df = pd.read_parquet(DATA_PATH)

    train_df, val_df, _ = split_criteo(raw_df)

    print(f"Train samples: {len(train_df):,}")
    print(f"Validation samples: {len(val_df):,}")

    # Reconstruct the original training preprocessor.
    # This step is only needed during export.

    preprocessor = CriteoPreprocessor(
        dense_cols=DENSE_COLS,
        sparse_cols=SPARSE_COLS,
    )

    preprocessor.fit(train_df)

    print("\n===== Exporting Bundle =====")

    export_bundle(
        checkpoint_path=CHECKPOINT_PATH,
        preprocessor=preprocessor,
        bundle_dir=BUNDLE_DIR,
    )

    test_bundle_files(BUNDLE_DIR)

    print("\n===== Loading Bundle =====")

    bundle = load_bundle(
        bundle_dir=BUNDLE_DIR,
        device=DEVICE,
    )

    print("\n===== Running Tests =====")

    test_model_restoration(
        bundle,
        CHECKPOINT_PATH,
    )

    test_preprocessor_restoration(
        preprocessor,
        bundle.preprocessor,
        val_df.iloc[:100].copy(),
    )

    test_missing_and_oov(
        bundle,
        val_df,
    )

    test_invalid_bundle(
        bundle,
        BUNDLE_DIR,
    )

    test_validation_metrics(
        bundle,
        val_df,
    )

    print("\n===== Bundle Information =====")

    total_bytes = 0

    for path in sorted(BUNDLE_DIR.iterdir()):

        if not path.is_file():
            continue

        size = path.stat().st_size

        total_bytes += size

        print(
            f"{path.name:<30}"
            f"{size / 1024:>10.2f} KB"
        )

    print(
        f"\nTotal bundle size: "
        f"{total_bytes / 1024 / 1024:.2f} MB"
    )

    print(f"Bundle path: {BUNDLE_DIR}")

    print("\n✅ Model bundle ready!")


if __name__ == "__main__":
    main()