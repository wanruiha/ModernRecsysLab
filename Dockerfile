# ============================================================
# Base Image
# ============================================================

FROM python:3.12-slim


# ============================================================
# Environment
# ============================================================

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2


# ============================================================
# Working Directory
# ============================================================

WORKDIR /app


# ============================================================
# Install CPU-only PyTorch
# ============================================================

ARG TORCH_VERSION=2.16.0

RUN python -m pip install --upgrade pip \
    && python -m pip install \
        "torch==${TORCH_VERSION}+cpu" \
        --index-url https://download.pytorch.org/whl/cpu


# ============================================================
# Application Source
# ============================================================

COPY pyproject.toml ./

COPY src/ ./src/


# ============================================================
# Install Application Dependencies
# ============================================================

RUN python -m pip install -e ".[serving]" \
    && python -m pip check


# ============================================================
# Verify CPU-only Installation
# ============================================================

RUN python -c "import torch; \
    print('PyTorch:', torch.__version__); \
    print('CUDA Build:', torch.version.cuda); \
    assert torch.version.cuda is None, 'Expected CPU-only PyTorch'"


# ============================================================
# Model Bundle
# ============================================================

COPY artifacts/lr_v1/ ./artifacts/lr_v1/


# ============================================================
# Non-root Runtime User
# ============================================================

RUN useradd --create-home --uid 10001 appuser

USER appuser


# ============================================================
# Network
# ============================================================

EXPOSE 8000


# ============================================================
# Health Check
# ============================================================

HEALTHCHECK --interval=30s \
    --timeout=5s \
    --start-period=60s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1


# ============================================================
# Start Inference Service
# ============================================================

CMD ["python", "-m", "uvicorn", \
     "minirec.serving.api:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]