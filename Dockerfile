FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

# Install CPU-only torch first so the default requirements.txt install
# doesn't pull the much larger CUDA build (no GPU inside the container).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ src/

ENV PYTHONPATH=/app \
    DATA_DIR=/app/data \
    LLM_BASE_URL=http://host.docker.internal:1234/v1

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
