# SmogCast inference API (FastAPI + PatchTST, CPU)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 \
    MODEL_SOURCE=local

ARG MODEL_VERSION=dev
ENV MODEL_VERSION=${MODEL_VERSION}
WORKDIR /app

# CPU-only torch keeps the image ~1 GB instead of ~5 GB with CUDA wheels
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# uid 1000 is a non-root uid (Render, Kubernetes and most PaaS accept it)
RUN useradd --create-home --uid 1000 app
COPY params.yaml ./
COPY src/ src/
COPY models/patchtst/ models/patchtst/
COPY reports/reference_stats.json reports/
RUN mkdir -p logs && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health', timeout=4)"

CMD ["sh", "-c", "uvicorn src.serving.api:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
