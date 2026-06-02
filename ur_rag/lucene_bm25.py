# ur_rag/lucene_bm25.py
# #https://link.springer.com/content/pdf/10.1007/978-1-4899-7993-3_921-2.pdf, https://link.springer.com/rwe/10.1007/978-1-4899-7993-3_921-2
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import List, Sequence
import json
from pyserini.search.lucene import LuceneSearcher

from .rag_types import Document
from .retriever import Retriever


def _corpus_sig(docs: Sequence[str]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update((d or "").encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:12]


def _write_jsonl_collection_notused(corpus_texts: List[str], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "corpus.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for i, text in enumerate(corpus_texts):
            safe = (text or "").replace("\n", " ").strip()
            f.write(f'{{"id":"{i}","contents":{safe!r}}}\n')
    return path


#import json

def _write_jsonl_collection(corpus_texts: List[str], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "corpus.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for i, text in enumerate(corpus_texts):
            safe = (text or "").replace("\n", " ").strip()
            f.write(json.dumps({"id": str(i), "contents": safe}, ensure_ascii=False) + "\n")
    return path

def _build_lucene_index(collection_jsonl: str, index_dir: str, *, threads: int = 4) -> None:
    os.makedirs(index_dir, exist_ok=True)
    import subprocess

    cmd = [
        "python", "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", os.path.dirname(collection_jsonl),
        "--index", index_dir,
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", str(int(threads)),
        "--storeRaw",
        "--storePositions",
    ]
    subprocess.check_call(cmd)


@dataclass
class LuceneBM25Retriever(Retriever):
    """
    Standard sparse baseline: Lucene BM25 (via Pyserini / Anserini).
    """
    corpus_texts: List[str]
    index_dir: str

    # “standard defaults” (Okapi BM25 / Lucene BM25Similarity)
    k1: float = 1.2
    b: float = 0.75

    threads: int = 4

    def __post_init__(self) -> None:
        # Make index dir corpus-specific BEFORE build/open
        sig = _corpus_sig(self.corpus_texts)
        # Allow caller to pre-seed index_dir with a dataset tag; always append corpus sig.
        self.index_dir = f"{self.index_dir}.{sig}"

        # Build index if missing/empty
        if (not os.path.exists(self.index_dir)) or (not os.listdir(self.index_dir)):
            tmp_dir = os.path.join(self.index_dir, "_collection")
            jsonl_path = _write_jsonl_collection(self.corpus_texts, tmp_dir)
            _build_lucene_index(jsonl_path, self.index_dir, threads=self.threads)

        self.searcher = LuceneSearcher(self.index_dir)
        self.searcher.set_bm25(self.k1, self.b)

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        hits = self.searcher.search(query, k=int(top_k))
        out: List[Document] = []
        for h in hits:
            doc_id = h.docid
            try:
                idx = int(doc_id)
                text = self.corpus_texts[idx]
            except Exception:
                text = ""
            out.append(Document(id=str(doc_id), text=text, score=float(h.score)))
        return out
