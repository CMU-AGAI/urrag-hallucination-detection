"""Minimal custom RAG backend for UR-RAG.

Use with the CLI:

    ur_rag \\
        --cheap_policy  experiments/<run>/cheap_crag_unified.json \\
        --exp_policy    experiments/<run>/exp_crag_unified.json \\
        --cheap_backend examples.my_backend:create_backend \\
        --cheap_backend_cfg '{"endpoint":"http://localhost:8000/cheap"}' \\
        --exp_backend   examples.my_backend:create_backend \\
        --exp_backend_cfg   '{"endpoint":"http://localhost:8000/exp"}' \\
        --pretty "Who wrote 1984?"

Replace `_call_my_rag` below with a call to your real retrieval+generation stack.
"""

from __future__ import annotations

from typing import List

from ur_rag.rag_types import Document, RAGResult


def _call_my_rag(query: str, endpoint: str) -> dict:
    """REPLACE THIS with a call to your RAG service.

    Expected return shape:
        {
            "answer": "George Orwell",
            "documents": [{"id": "...", "text": "...", "score": 0.82}, ...],
            "retrieval_score": 0.82,             # in [0, 1] (or your retriever's scale)
            "semantic_entropy": 0.19,            # >= 0
            "samples": ["George Orwell", ...],   # the k sampled answers used to compute SE
        }
    """
    return {
        "answer": "George Orwell",
        "documents": [
            {
                "id": "wiki:1984",
                "text": "Nineteen Eighty-Four is a 1949 dystopian novel by George Orwell.",
                "score": 0.82,
            }
        ],
        "retrieval_score": 0.82,
        "semantic_entropy": 0.19,
        "samples": [
            "George Orwell",
            "George Orwell",
            "Orwell",
            "George Orwell",
        ],
    }


class MyBackend:
    def __init__(self, endpoint: str = "http://localhost:8000"):
        self.endpoint = endpoint

    def run(self, query: str) -> RAGResult:
        out = _call_my_rag(query, self.endpoint)

        docs: List[Document] = [
            Document(id=str(d["id"]), text=str(d["text"]), score=float(d["score"]))
            for d in out["documents"]
        ]

        return RAGResult(
            query=query,
            answer=out["answer"],
            documents=docs,
            retrieval_score=float(out["retrieval_score"]),
            semantic_entropy=float(out["semantic_entropy"]),
            samples=list(out.get("samples", [])),
            timings={},
            meta={"backend": "my-backend", "endpoint": self.endpoint},
        )


def create_backend(endpoint: str = "http://localhost:8000") -> MyBackend:
    """Factory used by `--cheap_backend examples.my_backend:create_backend`."""
    return MyBackend(endpoint=endpoint)
