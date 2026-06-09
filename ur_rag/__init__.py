"""
CRC + Semantic Entropy + RAG controller toolkit.

This package provides:
- Data structures for CRC-ready examples
- Conformal Risk Control (CRC) calibration utilities
- A two-tier online controller combining retrieval and semantic entropy
- Minimal RAG backend and retriever interfaces

External dependencies:
- numpy
- torch (optional for offline-only analysis)
- transformers (optional for offline-only analysis)
"""

from .data import CheapExample, ExpExample, load_cheap_examples, load_exp_examples
from .offline import Thresholds, calibrate_thresholds, save_policy, load_policy

# Heavy dependencies (torch/transformers) are only required for online inference and
# some backend components. Keep lightweight offline tooling usable without them.
try:  # pragma: no cover
    from .online import CRCSEController
    from .online import CRAGUnifiedController
    from .rag_backend import RAGBackend, RAGBackendConfig
    from .retriever import Retriever, ListRetriever
    from .se_calculator import SemanticEntropyCalculator
    from .dense_adapters import (
        make_dpr_retriever,
        make_dpr_retriever_from_corpus,
    )
except ImportError:  # pragma: no cover
    CRCSEController = None  # type: ignore[assignment]
    CRAGUnifiedController = None  # type: ignore[assignment]
    RAGBackend = None  # type: ignore[assignment]
    RAGBackendConfig = None  # type: ignore[assignment]
    Retriever = None  # type: ignore[assignment]
    ListRetriever = None  # type: ignore[assignment]
    SemanticEntropyCalculator = None  # type: ignore[assignment]
    make_dpr_retriever = None  # type: ignore[assignment]
    make_dpr_retriever_from_corpus = None  # type: ignore[assignment]

__all__ = [
    "CheapExample",
    "ExpExample",
    "load_cheap_examples",
    "load_exp_examples",
    "Thresholds",
    "calibrate_thresholds",
    "save_policy",
    "load_policy",
    "CRCSEController",
    "CRAGUnifiedController",
    "RAGBackend",
    "RAGBackendConfig",
    "Retriever",
    "ListRetriever",
    "SemanticEntropyCalculator",
    "dense_adapter",
    "make_dpr_retriever",
    "make_dpr_retriever_from_corpus",
]
