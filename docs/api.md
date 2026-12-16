# API & Docker

[← Back to README](../README.md)

`src/api/main.py` exposes the same RAG pipeline as the Streamlit UI as a FastAPI REST API.

## 1. Start your local LLM server

Run LM Studio (or another OpenAI-compatible server) on your **host machine** on port
1234. The container reaches it via `host.docker.internal`, which Docker Desktop
(Mac/Windows) resolves automatically; `docker-compose.yml` adds the Linux equivalent
(`extra_hosts: host-gateway`). If your LLM server binds only to `127.0.0.1`, configure
it to accept connections from beyond localhost.

## 2. Run it

```
docker compose up --build
```

This starts the API on `http://localhost:8000` and a Qdrant server on
`http://localhost:6333` (dashboard at `/dashboard`). Uploaded PDFs persist to `./data`
on the host and the vector index lives in the `qdrant_storage` Docker volume, so both
survive container restarts.

## 3. Use the API

```
# Health check
curl http://localhost:8000/health

# Upload and index a PDF
curl -X POST http://localhost:8000/upload -F "file=@data/raw_papers/EuroNCAP_AEB_C2C_Test_Protocol_v4.3.1.pdf"

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which car-to-car scenarios does the AEB C2C protocol test?"}'

# Ask by voice (16-bit PCM WAV); the response adds the "transcript" field
curl -X POST http://localhost:8000/ask-audio -F "file=@question.wav"

# Clear the vector store
curl -X DELETE http://localhost:8000/clear
```

Interactive API docs are at `http://localhost:8000/docs`.

## Errors

If the LLM cannot answer, `/ask` and `/ask-audio` return **503** with
`{"detail": {"status": "error" | "model_error", "message": "..."}}` instead of an
answer. `model_error` means the server is up but the model needs reloading (see
[Troubleshooting](troubleshooting.md)).

Settings are passed as environment variables (`docker run -e` or `docker-compose.yml`);
see [Configuration](../README.md#configuration).
