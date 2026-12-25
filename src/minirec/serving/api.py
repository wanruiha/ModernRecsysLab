from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

import numpy as np
import torch
import uvicorn

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
)

from fastapi.testclient import TestClient

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictStr,
)

from minirec.serving.bundle import BUNDLE_DIR

from minirec.serving.predictor import (
    CTRPredictor,
    FeatureRecord,
    create_sample_record,
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cpu")

MODEL_VERSION = BUNDLE_DIR.name

MAX_BATCH_SIZE = 1024

HOST = "127.0.0.1"

PORT = 8000


# ============================================================
# CORE — Request and Response Schema
# ============================================================

class PredictRequest(BaseModel):
    """Batch prediction request."""

    model_config = ConfigDict(extra="forbid", strict=True,)

    records: list[
        dict[str, StrictStr | FiniteFloat | None]
    ] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )


class PredictResponse(BaseModel):
    """Batch prediction response."""

    model_version: str

    predictions: list[float]

    batch_size: int


class HealthResponse(BaseModel):
    """Service readiness response."""

    status: str

    model_version: str

    device: str


# ============================================================
# CORE — Service Lifecycle
# ============================================================

@asynccontextmanager
async def lifespan(
    app: FastAPI,
) -> AsyncIterator[None]:
    """Initialize the predictor once per worker."""

    print("===== Starting CTR Service =====")

    # TODO 1:
    # Initialize CTRPredictor.
    # Store it in app.state.predictor.

    app.state.predictor = CTRPredictor(BUNDLE_DIR, DEVICE)

    print(f"Model version: {MODEL_VERSION}")
    print(f"Device: {DEVICE}")
    print("✅ Model loaded successfully")

    try:
        yield

    finally:
        print("Shutting down CTR Service")

        del app.state.predictor


# ============================================================
# CORE — FastAPI Application
# ============================================================

app = FastAPI(
    title="Modern Recsys Lab",
    description="CTR Prediction Service",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# CORE — Health Check
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse,
)
def health(
    request: Request,
) -> HealthResponse:
    """Check whether the model is ready."""

    predictor = getattr(
        request.app.state,
        "predictor",
        None,
    )

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready",
        )

    return HealthResponse(
        status="healthy",
        model_version=MODEL_VERSION,
        device=str(predictor.device),
    )


# ============================================================
# CORE — Batch Prediction
# ============================================================

@app.post(
    "/predict",
    response_model=PredictResponse,
)
def predict(
    payload: PredictRequest,
    request: Request,
) -> PredictResponse:
    """Predict CTR for a batch of candidates."""

    # TODO 2:
    # Retrieve the existing CTRPredictor
    # from request.app.state.
    #
    # Do not initialize a new predictor.

    predictor: CTRPredictor = request.app.state.predictor

    try:

        # Validate feature names and types.

        expected_cols = set(predictor.required_cols)

        for i, record in enumerate(payload.records):

            if set(record) != expected_cols:
                raise ValueError(
                    f"Invalid feature schema at record {i}"
                )

            for col in predictor.sparse_cols:

                value = record[col]

                if (
                    value is not None
                    and not isinstance(value, str)
                ):
                    raise ValueError(
                        f"{col} must be a string or null"
                    )

            for col in predictor.dense_cols:

                value = record[col]

                if isinstance(value, str):
                    raise ValueError(
                        f"{col} must be numerical or null"
                    )

        # TODO 3:
        # Predict the entire batch
        # with a single predictor call.

        predictions = predictor.predict(payload.records)

    except (ValueError, TypeError) as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    # TODO 4:
    # Construct and return PredictResponse.
    #
    # Include:
    #   model_version
    #   predictions
    #   batch_size

    #     return HealthResponse(
    #     status="healthy",
    #     model_version=MODEL_VERSION,
    #     device=str(predictor.device),
    # )

    return PredictResponse(
        model_version=MODEL_VERSION,
        predictions=predictions,
        batch_size=len(payload.records)
    )


# ============================================================
# TEST 1 — Health Endpoint
# ============================================================

def test_health(
    client: TestClient,
) -> None:
    """Verify service readiness."""

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["model_version"] == MODEL_VERSION

    assert data["device"] == str(DEVICE)

    print("✅ Health endpoint passed")


# ============================================================
# TEST 2 — Single Prediction
# ============================================================

def test_single_prediction(
    client: TestClient,
    predictor: CTRPredictor,
) -> None:
    """Verify single-request prediction."""

    record = create_sample_record(predictor)

    response = client.post(
        "/predict",
        json={"records": [record]},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["batch_size"] == 1

    assert data["model_version"] == MODEL_VERSION

    assert len(data["predictions"]) == 1

    prediction = data["predictions"][0]

    assert 0.0 <= prediction <= 1.0

    expected = predictor.predict_one(record)

    np.testing.assert_allclose(
        prediction,
        expected,
        rtol=1e-5,
        atol=1e-7,
    )

    print("✅ Single prediction endpoint passed")


# ============================================================
# TEST 3 — Batch Prediction
# ============================================================

def test_batch_prediction(
    client: TestClient,
    predictor: CTRPredictor,
) -> None:
    """Verify batch prediction and candidate order."""

    record_a = create_sample_record(predictor)

    record_b = record_a.copy()
    record_b["I1"] = 100

    record_c = record_a.copy()
    record_c["I1"] = 1000

    records = [
        record_a,
        record_b,
        record_c,
    ]

    response = client.post(
        "/predict",
        json={"records": records},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["batch_size"] == 3

    expected = predictor.predict(records)

    np.testing.assert_allclose(
        data["predictions"],
        expected,
        rtol=1e-5,
        atol=1e-7,
    )

    print("✅ Batch prediction endpoint passed")


# ============================================================
# TEST 4 — Missing and OOV
# ============================================================

def test_missing_and_oov(
    client: TestClient,
    predictor: CTRPredictor,
) -> None:
    """Verify missing and unknown values."""

    record = create_sample_record(predictor)

    record["I1"] = None
    record["C1"] = "__UNKNOWN_CATEGORY__"
    record["C2"] = None

    response = client.post(
        "/predict",
        json={"records": [record]},
    )

    assert response.status_code == 200

    prediction = response.json()["predictions"][0]

    assert 0.0 <= prediction <= 1.0

    expected = predictor.predict_one(record)

    np.testing.assert_allclose(
        prediction,
        expected,
        rtol=1e-5,
        atol=1e-7,
    )

    print("✅ Missing and OOV endpoint passed")


# ============================================================
# TEST 5 — Invalid Requests
# ============================================================

def test_invalid_requests(
    client: TestClient,
    predictor: CTRPredictor,
) -> None:
    """Reject malformed prediction requests."""

    record = create_sample_record(predictor)

    missing_feature = record.copy()
    del missing_feature["C1"]

    invalid_dense = record.copy()
    invalid_dense["I1"] = "invalid"

    invalid_sparse = record.copy()
    invalid_sparse["C1"] = 123

    extra_feature = record.copy()
    extra_feature["label"] = 1

    invalid_payloads = [
        {},
        {"records": []},
        {"records": [missing_feature]},
        {"records": [invalid_dense]},
        {"records": [invalid_sparse]},
        {"records": [extra_feature]},
        {"records": [record, missing_feature]},
        {"records": [record] * (MAX_BATCH_SIZE + 1)},
    ]

    for payload in invalid_payloads:

        response = client.post(
            "/predict",
            json=payload,
        )

        assert response.status_code == 422, (
            response.text
        )

    print("✅ Invalid request tests passed")


# ============================================================
# TEST 6 — Predictor Reuse
# ============================================================

def test_predictor_reuse(
    client: TestClient,
    predictor: CTRPredictor,
) -> None:
    """Verify that the same predictor is reused."""

    record = create_sample_record(predictor)

    original_id = id(app.state.predictor)

    for _ in range(5):

        response = client.post(
            "/predict",
            json={"records": [record]},
        )

        assert response.status_code == 200

        assert id(app.state.predictor) == original_id

    print("✅ Predictor reuse tests passed")


# ============================================================
# TEST — Run All Tests
# ============================================================

def run_tests() -> None:
    """Execute HTTP integration tests in-process."""

    print("\n===== Running API Tests =====")

    with TestClient(app) as client:

        predictor = app.state.predictor

        test_health(client)

        test_single_prediction(
            client,
            predictor,
        )

        test_batch_prediction(
            client,
            predictor,
        )

        test_missing_and_oov(
            client,
            predictor,
        )

        test_invalid_requests(
            client,
            predictor,
        )

        test_predictor_reuse(
            client,
            predictor,
        )

    assert not hasattr(
        app.state,
        "predictor",
    )

    print("\n✅ All API tests passed!")


# ============================================================
# MAIN — Start HTTP Server
# ============================================================

def main() -> None:
    """Run tests and start the local HTTP server."""

    run_tests()

    print("\n===== Starting HTTP Server =====")

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        workers=1,
    )


if __name__ == "__main__":
    main()