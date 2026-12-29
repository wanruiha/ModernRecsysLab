import os
import time

import httpx
import numpy as np
import torch

from minirec.serving.bundle import BUNDLE_DIR

from minirec.serving.predictor import (
    CTRPredictor,
    FeatureRecord,
    create_sample_record,
)

from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cpu")

TIMEOUT = 30.0


# ============================================================
# TEST — Health Check
# ============================================================

def test_health(
    client: httpx.Client,
) -> None:
    """Verify remote service health."""

    response = client.get("/health")

    response.raise_for_status()

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_version"] == BUNDLE_DIR.name
    assert data["device"] == "cpu"

    print("✅ Remote health check passed")
    print(data)


# ============================================================
# TEST — Generate Candidates
# ============================================================

def create_candidates(
    predictor: CTRPredictor,
) -> list[FeatureRecord]:
    """Create synthetic ranking candidates."""

    record_a = create_sample_record(predictor)

    record_b = record_a.copy()
    record_b["I1"] = 100.0

    record_c = record_a.copy()
    record_c["I1"] = 1000.0

    record_d = record_a.copy()
    record_d["C1"] = "__UNKNOWN_CATEGORY__"

    record_e = record_a.copy()
    record_e["I1"] = None
    record_e["C1"] = None

    return [
        record_a,
        record_b,
        record_c,
        record_d,
        record_e,
    ]


# ============================================================
# TEST — Remote Prediction Consistency
# ============================================================

def test_remote_prediction(
    client: httpx.Client,
    predictor: CTRPredictor,
) -> None:
    """Compare local and AWS predictions."""

    records = create_candidates(predictor)

    local_predictions = predictor.predict(records)

    start = time.perf_counter()

    response = client.post(
        "/predict",
        json={"records": records},
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    response.raise_for_status()

    result = response.json()

    remote_predictions = result["predictions"]

    assert result["model_version"] == BUNDLE_DIR.name
    assert result["batch_size"] == len(records)
    assert len(remote_predictions) == len(records)

    print("\n===== Prediction Comparison =====")

    print(
        f"{'Candidate':>12}"
        f"{'Local':>15}"
        f"{'AWS':>15}"
        f"{'Error':>15}"
    )

    for i, (local, remote) in enumerate(
        zip(local_predictions, remote_predictions)
    ):
        print(
            f"{i + 1:>12}"
            f"{local:>15.8f}"
            f"{remote:>15.8f}"
            f"{abs(local - remote):>15.10f}"
        )

    np.testing.assert_allclose(
        local_predictions,
        remote_predictions,
        atol=1e-6,
        rtol=1e-5,
    )

    print(
        f"\nEnd-to-end latency: {latency_ms:.2f} ms"
    )

    print("✅ Remote prediction consistency passed")


# ============================================================
# TEST — Batch Prediction
# ============================================================

def test_remote_batch(
    client: httpx.Client,
    predictor: CTRPredictor,
) -> None:
    """Verify remote batch inference."""

    candidates = create_candidates(predictor)

    for batch_size in [1, 10, 100, 500]:

        records = [
            candidates[i % len(candidates)]
            for i in range(batch_size)
        ]

        start = time.perf_counter()

        response = client.post(
            "/predict",
            json={"records": records},
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        response.raise_for_status()

        result = response.json()

        assert result["batch_size"] == batch_size

        predictions = result["predictions"]

        assert len(predictions) == batch_size

        assert all(
            0.0 <= p <= 1.0
            for p in predictions
        )

        expected = predictor.predict(records)

        np.testing.assert_allclose(
            predictions,
            expected,
            atol=1e-6,
            rtol=1e-5,
        )

        print(
            f"Batch size: {batch_size:>4} | "
            f"Latency: {latency_ms:>9.2f} ms"
        )

    print("✅ Remote batch inference passed")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run remote inference integration tests."""

    ip = os.environ.get("INFERENCE_IP")

    if not ip:
        raise RuntimeError(
            "Please set INFERENCE_IP first"
        )

    base_url = f"http://{ip}:8000"

    print("===== Loading Local Model =====")

    predictor = CTRPredictor(
        bundle_dir=BUNDLE_DIR,
        device=DEVICE,
    )

    with httpx.Client(
        base_url=base_url,
        timeout=TIMEOUT,
    ) as client:

        print("\n===== Remote Health Check =====")

        test_health(client)

        test_remote_prediction(
            client,
            predictor,
        )

        print("\n===== Remote Batch Inference =====")

        test_remote_batch(
            client,
            predictor,
        )

    print("\n✅ AWS deployment verification passed!")


if __name__ == "__main__":
    main()