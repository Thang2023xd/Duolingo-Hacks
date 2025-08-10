from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
import os

from .bm25 import BM25Index, IndexPersistence

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "index.json")

app = FastAPI(title="Minimal BM25 Search Engine")

index_persistence = IndexPersistence(DATA_PATH)
index = index_persistence.load() or BM25Index()


class DocumentIn(BaseModel):
    id: str
    title: Optional[str] = ""
    content: Optional[str] = ""


class DocumentOut(BaseModel):
    id: str
    title: str
    snippet: str
    score: float


@app.get("/", response_class=HTMLResponse)
async def home_page() -> HTMLResponse:
    index_html_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "index.html")
    if not os.path.exists(index_html_path):
        return HTMLResponse(content="<h1>Search</h1>", status_code=200)
    with open(index_html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), status_code=200)


@app.post("/api/documents", status_code=201)
async def add_documents(docs: List[DocumentIn]):
    if not docs:
        raise HTTPException(status_code=400, detail="No documents provided")
    ids_seen = set()
    for doc in docs:
        if not doc.id:
            raise HTTPException(status_code=400, detail="Document id is required")
        if doc.id in ids_seen:
            raise HTTPException(status_code=400, detail="Duplicate ids in request")
        ids_seen.add(doc.id)
    for doc in docs:
        index.add_document(doc.id, doc.title or "", doc.content or "")
    index_persistence.save(index)
    return {"added": len(docs)}


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    existed = index.remove_document(doc_id)
    if existed:
        index_persistence.save(index)
        return {"deleted": True}
    raise HTTPException(status_code=404, detail="Document not found")


@app.get("/api/search", response_model=List[DocumentOut])
async def search(q: str = Query("", min_length=1), k: int = Query(10, ge=1, le=100)):
    results = index.score(q, top_k=k)
    response: List[DocumentOut] = []
    for doc_id, score in results:
        meta = index.doc_store.get(doc_id, {"title": "", "content": ""})
        content = meta.get("content", "")
        snippet = content[:240] + ("…" if len(content) > 240 else "")
        response.append(DocumentOut(id=doc_id, title=meta.get("title", ""), snippet=snippet, score=score))
    return response


# Static files (JS/CSS)
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")