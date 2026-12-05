# GeoClear Production Container Image (Google Cloud Run / Linux x86_64)
# Supports FastAPI backend, custom HTML/CSS/JS GUI, Demonstration Mode, and CPU Live Inference.

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    HOST=0.0.0.0 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    GEOCLEAR_DEMO_ONLY=0 \
    GEOCLEAR_ALLOW_LOCAL_PATHS=0 \
    GEOCLEAR_SAVE_OUTPUTS=0 \
    GEOCLEAR_MAX_UPLOAD_MB=25 \
    GEOCLEAR_MAX_INFER_DIM=256

# Minimal OS runtime libraries for PyTorch OpenMP and rasterio wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libexpat1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged user
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Install CPU-only PyTorch first to minimize image size, then production deps
COPY requirements-prod.txt /app/requirements-prod.txt
RUN pip install --upgrade pip \
    && pip install --no-cache-dir torch>=2.1.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/requirements-prod.txt

# Copy production application source and verified precomputed demonstration artifacts
COPY server.py /app/server.py
COPY geoclear /app/geoclear
COPY static /app/static
COPY demo_artifacts /app/demo_artifacts

# Copy only the operational ECRformer model architecture code (no checkpoints or legacy models)
COPY models/ECRformer/ECRformer-master/models /app/models/ECRformer/ECRformer-master/models
COPY models/ECRformer/ECRformer-master/config /app/models/ECRformer/ECRformer-master/config
COPY models/ECRformer/ECRformer-master/util /app/models/ECRformer/ECRformer-master/util

# Create empty mount points for authorized checkpoints (e.g., GCS volume mount in Cloud Run)
RUN mkdir -p /app/models/ECRformer/ECRformer-master/pretrained \
             /app/models/DSen2-CR/checkpoints \
             /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8080}/healthz || exit 1

# Single worker ensures shared session store consistency and prevents PyTorch RAM multiplication
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --proxy-headers"]
