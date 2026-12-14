# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

# Downloads are large (torch alone is ~200 MB), so tolerate slow or flaky connections:
# wait up to 2 minutes for a stalled read and retry each download up to 10 times.
ENV PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

# The pip cache is a BuildKit cache mount: it is reused across builds but never stored in
# the image. A build that fails halfway keeps what it already downloaded for the next try.

# Install CPU-only torch first, in its own layer, so the default requirements.txt install
# doesn't pull the much larger CUDA build (no GPU inside the container), and so a change
# to requirements.txt doesn't download torch again.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY src/ src/

ENV PYTHONPATH=/app \
    DATA_DIR=/app/data \
    LLM_BASE_URL=http://host.docker.internal:1234/v1

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
