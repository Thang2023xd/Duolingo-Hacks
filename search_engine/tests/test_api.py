import json
import os
import tempfile
import pytest
from fastapi.testclient import TestClient

from app.main import app, index, index_persistence


@pytest.fixture(autouse=True)
def _isolate_index(tmp_path, monkeypatch):
    # Redirect persistence to a temp file and reset in-memory index
    temp_file = tmp_path / "index.json"
    monkeypatch.setattr(index_persistence, "path", str(temp_file))
    # Clear index state
    index.doc_store.clear()
    index.doc_lengths.clear()
    index.inverted_index.clear()
    index._recompute_stats()
    yield


def test_ingest_and_search():
    client = TestClient(app)
    docs = [
        {"id": "1", "title": "Apple Banana", "content": "Apple fruit is tasty."},
        {"id": "2", "title": "Banana", "content": "Banana is yellow."},
        {"id": "3", "title": "Cherry", "content": "Cherry is red."},
    ]
    r = client.post("/api/documents", json=docs)
    assert r.status_code == 201
    assert r.json()["added"] == 3

    r = client.get("/api/search", params={"q": "apple", "k": 5})
    assert r.status_code == 200
    data = r.json()
    assert len(data) >= 1
    # first should be doc 1
    assert data[0]["id"] == "1"


def test_delete_document():
    client = TestClient(app)
    docs = [{"id": "1", "title": "T", "content": "C"}]
    client.post("/api/documents", json=docs)

    r = client.delete("/api/documents/1")
    assert r.status_code == 200
    assert r.json()["deleted"] is True

    r = client.get("/api/search", params={"q": "t"})
    assert r.status_code == 200
    assert r.json() == []