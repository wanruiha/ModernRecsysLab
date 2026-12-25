from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from minirec.serving.bundle import (
    BUNDLE_DIR,
    load_bundle,
)


# ============================================================
# Type Definitions
# ============================================================

FeatureValue = int | float | str | None

FeatureRecord = dict[str, FeatureValue]


# ============================================================
# CORE — CTR Predictor
# ============================================================

class CTRPredictor:
    """End-to-end CTR inference from raw features."""

    def __init__(
        self,
        bundle_dir: Path,
        device: torch.device,
    ) -> None:
        """Load the model bundle once at startup."""

        self.device = device

        # TODO 1:
        # Load the model bundle.
        # Store the model, preprocessor and metadata.

        bundle = load_bundle(bundle_dir, device)

        self.model = bundle.model
        self.preprocessor = bundle.preprocessor
        self.metadata = bundle.metadata

        self.dense_cols: list[str] = (
            self.metadata["dense_cols"]
        )

        self.sparse_cols: list[str] = (
            self.metadata["sparse_cols"]
        )

        self.all_dense_cols: list[str] = (
            self.metadata["all_dense_cols"]
        )

        self.required_cols = (
            self.dense_cols + self.sparse_cols
        )

    def prepare_features(
        self,
        records: list[FeatureRecord],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert raw feature records into model inputs."""

        if not records:
            raise ValueError("Empty input batch")

        # Validate required feature names.
        # A missing value (None) is allowed.
        # A missing feature key is rejected.

        for i, record in enumerate(records):

            missing_cols = (
                set(self.required_cols)
                - set(record.keys())
            )

            if missing_cols:
                raise ValueError(
                    f"Record {i} is missing features: "
                    f"{sorted(missing_cols)}"
                )

        df = pd.DataFrame(
            records,
            columns=self.required_cols,
        )

        # Convert raw numerical features.
        # Reject invalid numerical strings and infinity.

        for col in self.dense_cols:

            df[col] = pd.to_numeric(
                df[col],
                errors="raise",
            ).astype("float64")

            if np.isinf(df[col].to_numpy()).any():
                raise ValueError(
                    f"Infinite numerical value in {col}"
                )

        # Preserve categorical IDs as strings.
        for col in self.sparse_cols:

            df[col] = df[col].astype("string")

        # TODO 2:
        # Apply the fitted preprocessor.
        # Do not call fit().

        processed_df = self.preprocessor.transform(df)

        # TODO 3:
        # Create dense and sparse tensors.
        #
        # Dense:
        #   columns = self.all_dense_cols
        #   dtype = np.float32
        #   shape = [B, 26]
        #
        # Sparse:
        #   columns = self.sparse_cols
        #   dtype = np.int64
        #   shape = [B, 26]
        #
        # Use torch.from_numpy().
        # Use copy=True in to_numpy().
        # Move both tensors to self.device.

        dense = torch.from_numpy(
            processed_df[self.all_dense_cols].to_numpy(dtype=np.float32, copy=True)
            ).to(self.device)

        sparse = torch.from_numpy(
            processed_df[self.sparse_cols].to_numpy(dtype=np.int64, copy=True)
            ).to(self.device)

        return dense, sparse

    @torch.inference_mode()
    def predict(
        self,
        records: list[FeatureRecord],
    ) -> list[float]:
        """Predict CTR for a batch of raw records."""

        dense, sparse = self.prepare_features(
            records
        )

        # TODO 4:
        # Run model forward pass.
        # Convert logits to probabilities.

        logits = self.model(dense, sparse)

        probabilities = torch.sigmoid(logits)

        if not torch.isfinite(probabilities).all():
            raise RuntimeError(
                "Model returned non-finite predictions"
            )

        # TODO 5:
        # Return a Python list of floats.
        #
        # Hint:
        # tensor.cpu().tolist()

        return probabilities.cpu().tolist()

    def predict_one(
        self,
        record: FeatureRecord,
    ) -> float:
        """Predict CTR for one raw record."""

        return self.predict([record])[0]


# ============================================================
# TEST — Synthetic Request Generator
# ============================================================

def create_sample_record(
    predictor: CTRPredictor,
) -> FeatureRecord:
    """Create a synthetic request using known categories."""

    record: FeatureRecord = {}

    for i, col in enumerate(predictor.dense_cols):
        record[col] = float(i + 1)

    vocabs = predictor.preprocessor.vocabs

    assert vocabs is not None

    for col in predictor.sparse_cols:

        vocab = vocabs[col]

        record[col] = next(iter(vocab), None)

    return record


# ============================================================
# TEST 1 — Feature Preparation
# ============================================================

def test_feature_preparation(
    predictor: CTRPredictor,
) -> None:
    """Validate model input shapes and data types."""

    record = create_sample_record(predictor)

    records = [
        record.copy(),
        record.copy(),
        record.copy(),
    ]

    dense, sparse = predictor.prepare_features(
        records
    )

    assert dense.shape == (3, 26)
    assert sparse.shape == (3, 26)

    assert dense.dtype == torch.float32
    assert sparse.dtype == torch.int64

    assert dense.device == predictor.device
    assert sparse.device == predictor.device

    assert torch.isfinite(dense).all()

    for i, embedding in enumerate(
        predictor.model.embeddings
    ):
        assert (sparse[:, i] >= 0).all()

        assert (
            sparse[:, i] < embedding.num_embeddings
        ).all()

    print("✅ Feature preparation tests passed")


# ============================================================
# TEST 2 — Single Prediction
# ============================================================

def test_single_prediction(
    predictor: CTRPredictor,
) -> None:
    """Validate a single CTR prediction."""

    record = create_sample_record(predictor)

    prediction = predictor.predict_one(record)

    assert isinstance(prediction, float)

    assert np.isfinite(prediction)

    assert 0.0 <= prediction <= 1.0

    print("✅ Single prediction tests passed")


# ============================================================
# TEST 3 — Batch Prediction
# ============================================================

def test_batch_prediction(
    predictor: CTRPredictor,
) -> None:
    """Validate batch prediction consistency."""

    record_a = create_sample_record(predictor)

    record_b = record_a.copy()
    record_b["I1"] = 100.0

    record_c = record_a.copy()
    record_c["I1"] = 500.0
    record_c["C1"] = "__UNKNOWN_CATEGORY__"

    records = [record_a, record_b, record_c]

    batch_predictions = predictor.predict(records)

    assert isinstance(batch_predictions, list)
    assert len(batch_predictions) == 3

    assert all(
        isinstance(p, float)
        for p in batch_predictions
    )

    individual_predictions = [
        predictor.predict_one(record)
        for record in records
    ]

    np.testing.assert_allclose(
        batch_predictions,
        individual_predictions,
        rtol=1e-5,
        atol=1e-7,
    )

    print("✅ Batch prediction tests passed")


# ============================================================
# TEST 4 — Missing Values and OOV
# ============================================================

def test_missing_and_oov(
    predictor: CTRPredictor,
) -> None:
    """Validate missing and unseen feature handling."""

    record_a = create_sample_record(predictor)

    record_a["I1"] = None
    record_a["C1"] = None

    record_b = create_sample_record(predictor)

    record_b["C1"] = "__UNKNOWN_CATEGORY__"

    dense, sparse = predictor.prepare_features(
        [record_a, record_b]
    )

    missing_index = (
        predictor.all_dense_cols.index("I1_missing")
    )

    assert dense[0, missing_index].item() == 1.0
    assert dense[1, missing_index].item() == 0.0

    assert (
        sparse[0, 0].item()
        == predictor.metadata["missing_idx"]
    )

    assert (
        sparse[1, 0].item()
        == predictor.metadata["oov_idx"]
    )

    predictions = predictor.predict(
        [record_a, record_b]
    )

    assert len(predictions) == 2

    assert all(
        0.0 <= p <= 1.0
        for p in predictions
    )

    print("✅ Missing and OOV tests passed")


# ============================================================
# TEST 5 — Feature Order Independence
# ============================================================

def test_feature_order(
    predictor: CTRPredictor,
) -> None:
    """Verify that request key order does not affect CTR."""

    record = create_sample_record(predictor)

    reversed_record = dict(
        reversed(list(record.items()))
    )

    prediction_a = predictor.predict_one(record)

    prediction_b = predictor.predict_one(
        reversed_record
    )

    np.testing.assert_allclose(
        prediction_a,
        prediction_b,
        rtol=1e-6,
        atol=1e-8,
    )

    print("✅ Feature order tests passed")


# ============================================================
# TEST 6 — Invalid Requests
# ============================================================

def test_invalid_requests(
    predictor: CTRPredictor,
) -> None:
    """Reject incomplete and malformed requests."""

    valid_record = create_sample_record(predictor)

    missing_record = valid_record.copy()
    del missing_record["C1"]

    invalid_numeric = valid_record.copy()
    invalid_numeric["I1"] = "not_a_number"

    infinite_numeric = valid_record.copy()
    infinite_numeric["I1"] = float("inf")

    invalid_batches = [
        [],
        [missing_record],
        [valid_record, missing_record],
        [invalid_numeric],
        [infinite_numeric],
    ]

    for records in invalid_batches:
        try:
            predictor.predict(records)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid request was accepted"
            )

    print("✅ Invalid request tests passed")


# ============================================================
# TEST 7 — Mathematical Correctness
# ============================================================

def test_prediction_correctness(
    predictor: CTRPredictor,
) -> None:
    """Compare predictions with manually calculated LR."""

    record = create_sample_record(predictor)

    dense, sparse = predictor.prepare_features(
        [record]
    )

    model = predictor.model

    with torch.inference_mode():

        # Manually calculate dense contribution
        expected_logit = (
            dense[0] @ model.dense_linear.weight[0]
            + model.dense_linear.bias[0]
        )

        # Manually calculate sparse contribution
        for i, embedding in enumerate(
            model.embeddings
        ):

            index = sparse[0, i].item()

            expected_logit = (
                expected_logit
                + embedding.weight[index, 0]
            )

        expected_ctr = torch.sigmoid(
            expected_logit
        ).item()

    actual_ctr = predictor.predict_one(record)

    np.testing.assert_allclose(
        actual_ctr,
        expected_ctr,
        rtol=1e-5,
        atol=1e-7,
    )

    print("✅ Mathematical correctness tests passed")


# ============================================================
# TEST 8 — All Missing Features
# ============================================================

def test_all_missing(
    predictor: CTRPredictor,
) -> None:
    """Ensure fully missing records remain predictable."""

    record: FeatureRecord = {
        col: None
        for col in predictor.required_cols
    }

    dense, sparse = predictor.prepare_features(
        [record]
    )

    assert torch.isfinite(dense).all()

    assert (
        sparse == predictor.metadata["missing_idx"]
    ).all()

    prediction = predictor.predict_one(record)

    assert np.isfinite(prediction)
    assert 0.0 <= prediction <= 1.0

    print("✅ All-missing feature tests passed")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run predictor tests and demonstrate predictions."""

    print("===== Loading Model =====")

    predictor = CTRPredictor(
        bundle_dir=BUNDLE_DIR,
        device=torch.device("cpu"),
    )

    print(
        "Model type:",
        predictor.metadata["model_type"],
    )

    print("\n===== Running Tests =====")

    test_feature_preparation(predictor)
    test_single_prediction(predictor)
    test_batch_prediction(predictor)
    test_missing_and_oov(predictor)
    test_feature_order(predictor)
    test_invalid_requests(predictor)
    test_prediction_correctness(predictor)
    test_all_missing(predictor)

    print("\n===== Example Inference =====")

    record_a = create_sample_record(predictor)

    record_b = record_a.copy()
    record_b["I1"] = 100.0

    record_c = record_a.copy()
    record_c["I1"] = 1000.0

    record_d = record_a.copy()
    record_d["C1"] = "__UNKNOWN_CATEGORY__"

    records = [
        record_a,
        record_b,
        record_c,
        record_d,
    ]

    predictions = predictor.predict(records)

    for i, prediction in enumerate(predictions):

        print(
            f"Candidate {i + 1}: "
            f"pCTR = {prediction:.6%}"
        )

    print("\n===== Ranking Result =====")

    ranked_indices = sorted(
        range(len(predictions)),
        key=lambda i: predictions[i],
        reverse=True,
    )

    for rank, index in enumerate(
        ranked_indices,
        start=1,
    ):

        print(
            f"Rank {rank}: "
            f"Candidate {index + 1}, "
            f"pCTR = {predictions[index]:.6%}"
        )

    print("\n✅ All inference tests passed!")


if __name__ == "__main__":
    main()