from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Document:
    id: str
    text: str
    score: float


@dataclass
class RAGResult:
    query: str
    answer: Optional[str]
    documents: List[Document]
    retrieval_score: float
    semantic_entropy: float
    samples: List[str]

    # timing + metadata (safe defaults)
    timings: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
