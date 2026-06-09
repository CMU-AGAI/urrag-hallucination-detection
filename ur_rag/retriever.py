# ur_rag/retriever.py
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Sequence
import math

from .rag_types import Document


class Retriever(ABC):
    """Abstract retriever interface.

    Implementations must return a list of Documents with scores.
    Higher scores => better matches.
    """

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        raise NotImplementedError

    def compute_confidence(self, docs: Sequence[Document], top_k: int=5) -> float:
        """Generic confidence = softmax(top1). Reasonable for dense retrievers."""
        docs = list(docs)
        if not docs:
            return 0.0

        scores = [float(d.score) for d in docs]
        max_s = max(scores)
        exp_scores = [math.exp(s - max_s) for s in scores]
        Z = sum(exp_scores)
        if not math.isfinite(Z) or Z <= 0.0:
            return 0.0
        return exp_scores[0] / Z


@dataclass
class ListRetriever(Retriever):
    docs: Sequence[str]
    score_fn: Callable[[str, str], float] | None = None

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        scored: List[Document] = []
        if self.score_fn is None:
            for i, text in enumerate(self.docs):
                scored.append(Document(id=str(i), text=text, score=1.0))
        else:
            for i, text in enumerate(self.docs):
                s = float(self.score_fn(query, text))
                scored.append(Document(id=str(i), text=text, score=s))

        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_k]
