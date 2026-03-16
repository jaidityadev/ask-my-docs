# Stage 1: Builder
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir --prefix=/install .

# Pre-download models so they're cached in the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" 2>/dev/null || true
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" 2>/dev/null || true

# Stage 2: Runtime
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages
COPY --from=builder /install /usr/local
COPY --from=builder /root/.cache /root/.cache

# Copy source code
COPY src/ src/
COPY eval/ eval/

# Non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

ENTRYPOINT ["uvicorn", "rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
