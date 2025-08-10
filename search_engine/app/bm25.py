import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_PATTERN.findall(text or "")] 


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_store: Dict[str, Dict[str, str]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.inverted_index: Dict[str, Dict[str, int]] = defaultdict(dict)
        self.avgdl: float = 0.0
        self.num_docs: int = 0
        self.doc_freqs: Dict[str, int] = defaultdict(int)

    def _recompute_stats(self) -> None:
        self.num_docs = len(self.doc_store)
        self.avgdl = (sum(self.doc_lengths.values()) / self.num_docs) if self.num_docs else 0.0
        # doc_freqs can be recomputed if needed
        self.doc_freqs.clear()
        for term, postings in self.inverted_index.items():
            self.doc_freqs[term] = len(postings)

    def add_document(self, doc_id: str, title: str, content: str) -> None:
        text = f"{title}\n{content}" if title else content or ""
        tokens = tokenize(text)
        term_freqs = Counter(tokens)
        self.doc_store[doc_id] = {"title": title or "", "content": content or ""}
        self.doc_lengths[doc_id] = len(tokens)
        for term, tf in term_freqs.items():
            self.inverted_index[term][doc_id] = tf
        self._recompute_stats()

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self.doc_store:
            return False
        # remove from postings
        for term in list(self.inverted_index.keys()):
            postings = self.inverted_index[term]
            if doc_id in postings:
                del postings[doc_id]
                if not postings:
                    del self.inverted_index[term]
        # remove metadata
        del self.doc_store[doc_id]
        del self.doc_lengths[doc_id]
        self._recompute_stats()
        return True

    def _idf(self, term: str) -> float:
        # BM25 idf with +0.5 smoothing
        n_qi = self.doc_freqs.get(term, 0)
        if n_qi == 0 or self.num_docs == 0:
            return 0.0
        return math.log(1 + (self.num_docs - n_qi + 0.5) / (n_qi + 0.5))

    def score(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if not query.strip() or self.num_docs == 0:
            return []
        query_terms = tokenize(query)
        scores: Dict[str, float] = defaultdict(float)
        for term in query_terms:
            idf = self._idf(term)
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            for doc_id, tf in postings.items():
                dl = self.doc_lengths.get(doc_id, 0)
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / self.avgdl if self.avgdl else 0))
                bm25 = idf * ((tf * (self.k1 + 1)) / denom) if denom > 0 else 0.0
                scores[doc_id] += bm25
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def to_dict(self) -> Dict:
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_store": self.doc_store,
            "doc_lengths": self.doc_lengths,
            "inverted_index": {t: p for t, p in self.inverted_index.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "BM25Index":
        idx = cls(k1=data.get("k1", 1.5), b=data.get("b", 0.75))
        idx.doc_store = data.get("doc_store", {})
        idx.doc_lengths = {k: int(v) for k, v in data.get("doc_lengths", {}).items()}
        inverted = data.get("inverted_index", {})
        idx.inverted_index = defaultdict(dict, {t: {d: int(tf) for d, tf in p.items()} for t, p in inverted.items()})
        idx._recompute_stats()
        return idx


class IndexPersistence:
    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def save(self, index: BM25Index) -> None:
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(index.to_dict(), f)
        os.replace(tmp_path, self.path)

    def load(self) -> Optional[BM25Index]:
        if not os.path.exists(self.path):
            return None
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return BM25Index.from_dict(data)