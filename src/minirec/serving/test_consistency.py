import json

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from minirec.data.criteo import (
    DATA_PATH,
    DENSE_COLS,
    SPARSE_COLS,
    split_criteo,
)

from minirec.training.tune_lr import (
    prepare_datasets,
)

from minirec.training.evaluate_lr import (
    CHECKPOINT_PATH,
    load_model,
)

from minirec.serving.bundle import (
    BUNDLE_DIR,
)

from minirec.serving.predictor import (
    CTRPredictor,
    FeatureRecord,
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cpu")

BATCH_SIZE = 512

ATOL = 1e-6
RTOL = 1e-5


# ============================================================
# TEST UTILITY — Simulate Online Requests
# ============================================================

def create_online_requests(
    raw_df: pd.DataFrame,
) -> list[FeatureRecord]:
    """Convert raw validation records into JSON requests."""

    records: list[FeatureRecord] = []

    feature_cols = DENSE_COLS + SPARSE_COLS

    raw_records = raw_df[feature_cols].to_dict(
        orient="records"
    )

    for row in raw_records:

        record: FeatureRecord = {}

        for col in DENSE_COLS:

            value = row[col]

            record[col] = (
                None
                if pd.isna(value)
                else float(value)
            )

        for col in SPARSE_COLS:

            value = row[col]

            record[col] = (
                None
                if pd.isna(value)
                else str(value)
            )

        records.append(record)

    # Simulate JSON serialization and deserialization.
    # Reject invalid JSON values such as NaN and Infinity.

    payload = json.dumps(
        records,
        allow_nan=False,
    )

    return json.loads(payload)


# ============================================================
# TEST — Request Format
# ============================================================

def test_request_format(
    records: list[FeatureRecord],
) -> None:
    """Verify that requests contain raw features only."""

    expected_features = set(
        DENSE_COLS + SPARSE_COLS
    )

    for record in records:

        assert "label" not in record

        assert len(record) == 39

        assert set(record) == expected_features

    print("✅ Request format tests passed")


# ============================================================
# TEST — Offline vs Online Consistency
# ============================================================

@torch.inference_mode()
def test_training_serving_consistency() -> None:
    """Compare offline and serving pipelines end to end."""

    print("===== Preparing Offline Pipeline =====")

    (
        _,
        val_dataset,
        _,
        _,
        _,
    ) = prepare_datasets()

    offline_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    offline_model, checkpoint = load_model(
        CHECKPOINT_PATH,
        DEVICE,
    )

    print(
        f"Validation samples: {len(val_dataset):,}"
    )

    print(
        f"Offline validation AUC: "
        f"{checkpoint['val_auc']:.6f}"
    )

    print("\n===== Preparing Serving Pipeline =====")

    predictor = CTRPredictor(
        bundle_dir=BUNDLE_DIR,
        device=DEVICE,
    )

    raw_df = pd.read_parquet(DATA_PATH)

    _, raw_val_df, _ = split_criteo(raw_df)

    assert len(raw_val_df) == len(val_dataset)

    online_records = create_online_requests(
        raw_val_df
    )

    test_request_format(online_records)

    print(
        f"Simulated requests: {len(online_records):,}"
    )

    print(f"Batch size: {BATCH_SIZE}")

    print("\n===== Comparing Pipelines =====")

    max_dense_error = 0.0
    max_logit_error = 0.0
    max_prediction_error = 0.0

    total_sparse_mismatches = 0
    total_sparse_values = 0

    total_samples = 0

    offline_predictions: list[float] = []
    online_predictions: list[float] = []

    for batch_idx, batch in enumerate(
        offline_loader
    ):

        offline_dense, offline_sparse, _ = batch

        offline_dense = offline_dense.to(DEVICE)
        offline_sparse = offline_sparse.to(DEVICE)

        batch_size = len(offline_dense)

        start = total_samples
        end = start + batch_size

        records = online_records[start:end]

        # ----------------------------------------------------
        # Level 1: Feature Consistency
        # ----------------------------------------------------

        online_dense, online_sparse = (
            predictor.prepare_features(records)
        )

        assert offline_dense.shape == online_dense.shape
        assert offline_sparse.shape == online_sparse.shape

        assert offline_dense.dtype == online_dense.dtype
        assert offline_sparse.dtype == online_sparse.dtype

        dense_error = (
            offline_dense - online_dense
        ).abs().max().item()

        sparse_mismatches = (
            offline_sparse != online_sparse
        ).sum().item()

        max_dense_error = max(
            max_dense_error,
            dense_error,
        )

        total_sparse_mismatches += int(
            sparse_mismatches
        )

        total_sparse_values += offline_sparse.numel()

        # Floating-point numerical features
        torch.testing.assert_close(
            offline_dense,
            online_dense,
            atol=ATOL,
            rtol=RTOL,
            msg=f"Dense mismatch in batch {batch_idx}",
        )

        # Integer categorical indices must match exactly
        assert torch.equal(
            offline_sparse,
            online_sparse,
        ), f"Sparse mismatch in batch {batch_idx}"

        # ----------------------------------------------------
        # Level 2: Logit Consistency
        # ----------------------------------------------------

        offline_logits = offline_model(
            offline_dense,
            offline_sparse,
        )

        online_logits = predictor.model(
            online_dense,
            online_sparse,
        )

        logit_error = (
            offline_logits - online_logits
        ).abs().max().item()

        max_logit_error = max(
            max_logit_error,
            logit_error,
        )

        torch.testing.assert_close(
            offline_logits,
            online_logits,
            atol=ATOL,
            rtol=RTOL,
            msg=f"Logit mismatch in batch {batch_idx}",
        )

        # ----------------------------------------------------
        # Level 3: End-to-End Prediction Consistency
        # ----------------------------------------------------

        offline_probs = torch.sigmoid(
            offline_logits
        )

        online_probs = torch.tensor(
            predictor.predict(records),
            dtype=torch.float32,
            device=DEVICE,
        )

        prediction_error = (
            offline_probs - online_probs
        ).abs().max().item()

        max_prediction_error = max(
            max_prediction_error,
            prediction_error,
        )

        torch.testing.assert_close(
            offline_probs,
            online_probs,
            atol=ATOL,
            rtol=RTOL,
            msg=f"Prediction mismatch in batch {batch_idx}",
        )

        offline_predictions.extend(
            offline_probs.cpu().tolist()
        )

        online_predictions.extend(
            online_probs.cpu().tolist()
        )

        total_samples += batch_size

        if (
            (batch_idx + 1) % 5 == 0
            or total_samples == len(val_dataset)
        ):
            print(
                f"Checked {total_samples:,} "
                f"/ {len(val_dataset):,} samples"
            )

    # --------------------------------------------------------
    # Final Checks
    # --------------------------------------------------------

    assert total_samples == len(val_dataset)

    assert total_sparse_mismatches == 0

    assert len(offline_predictions) == total_samples
    assert len(online_predictions) == total_samples

    offline_array = np.asarray(
        offline_predictions
    )

    online_array = np.asarray(
        online_predictions
    )

    assert np.isfinite(offline_array).all()
    assert np.isfinite(online_array).all()

    np.testing.assert_allclose(
        offline_array,
        online_array,
        atol=ATOL,
        rtol=RTOL,
    )

    mean_absolute_error = np.mean(
        np.abs(offline_array - online_array)
    )

    print("\n===== Consistency Report =====")

    print(f"Total samples: {total_samples:,}")

    print(
        f"Total sparse values: "
        f"{total_sparse_values:,}"
    )

    print(
        f"Sparse mismatches: "
        f"{total_sparse_mismatches:,}"
    )

    print(
        f"Max dense error: "
        f"{max_dense_error:.10f}"
    )

    print(
        f"Max logit error: "
        f"{max_logit_error:.10f}"
    )

    print(
        f"Max prediction error: "
        f"{max_prediction_error:.10f}"
    )

    print(
        f"Mean prediction error: "
        f"{mean_absolute_error:.10f}"
    )

    print(
        f"Offline predicted CTR: "
        f"{offline_array.mean():.6%}"
    )

    print(
        f"Serving predicted CTR: "
        f"{online_array.mean():.6%}"
    )

    print("\n===== Sample Predictions =====")

    print(
        f"{'Sample':>8}"
        f"{'Offline':>16}"
        f"{'Serving':>16}"
        f"{'Difference':>16}"
    )

    for i in range(min(5, total_samples)):

        difference = abs(
            offline_array[i] - online_array[i]
        )

        print(
            f"{i:>8}"
            f"{offline_array[i]:>16.8f}"
            f"{online_array[i]:>16.8f}"
            f"{difference:>16.10f}"
        )

    print(
        "\n✅ Training-Serving consistency passed!"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run offline-online consistency verification."""

    test_training_serving_consistency()


if __name__ == "__main__":
    main()