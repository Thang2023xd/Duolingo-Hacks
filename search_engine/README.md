# Minimal Search Engine (BM25 + FastAPI)

## Quickstart

- Install deps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Run server:

```bash
uvicorn app.main:app --reload --port 8000
```

- Open UI: `http://localhost:8000`

## Test

```bash
pytest -q
```

## Notes
- In-memory BM25 index persisted to `data/index.json`.
- Simple document ingestion via POST `/api/documents`.
- Search: GET `/api/search?q=...`.