"""Smoke tests for UR-RAG controllers using fully synthetic policies + backends.

These tests do not require any offline pickles, retrieval corpus, or LLM access.
They exercise the unified-policy decision tree on the cheap, expensive, and abstain
branches.

Run:
    pytest -q tests
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pytest

from ur_rag.data import UnifiedPolicy
from ur_rag.online import CRAGUnifiedController
from ur_rag.rag_types import Document, RAGResult


# ---------------------------------------------------------------------------
# Synthetic policy factory
# ---------------------------------------------------------------------------

def make_policy(*, tau_unified: float = 0.5) -> UnifiedPolicy:
    """Build a U0-style synthetic UnifiedPolicy for the smoke tests.

    With weights (1, 1, 0, 0), risk_se >= 1.0, and the threshold below, the policy
    ships iff `min(retrieval_score, 1 - SE / se_scale) >= 1 - tau_unified`.
    """
    return UnifiedPolicy(
        alpha=0.20,
        lambda_ret=1.0,
        lambda_se=1.0,
        se_quantile=0.8,
        se_scale=1.0,
        tau_unified=tau_unified,
        grid=np.array([0.0, 0.5, 1.0]),
        idx=1,
        bound=tau_unified,
        ret_lo=0.0,
        ret_hi=1.0,
        w_agree=0.0,
        w_sup=0.0,
    )


# ---------------------------------------------------------------------------
# Tiny synthetic backends
# ---------------------------------------------------------------------------

@dataclass
class FakeBackend:
    answer: str
    retrieval_score: float
    semantic_entropy: float

    def run(self, query: str) -> RAGResult:
        docs: List[Document] = [Document(id="d1", text="evidence", score=self.retrieval_score)]
        return RAGResult(
            query=query,
            answer=self.answer,
            documents=docs,
            retrieval_score=self.retrieval_score,
            semantic_entropy=self.semantic_entropy,
            samples=[self.answer, self.answer, self.answer, self.answer],
            timings={},
            meta={"backend": "fake"},
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture()
def policy() -> UnifiedPolicy:
    return make_policy(tau_unified=0.5)


def test_ships_cheap_when_cheap_passes(policy: UnifiedPolicy) -> None:
    cheap = FakeBackend(answer="A", retrieval_score=0.95, semantic_entropy=0.05)
    expensive = FakeBackend(answer="B", retrieval_score=0.95, semantic_entropy=0.05)
    ctrl = CRAGUnifiedController(
        cheap_policy=policy, exp_policy=policy,
        cheap_backend=cheap, expensive_backend=expensive,
    )
    out = ctrl.infer("q")
    assert out["tier"] == "cheap"
    assert out["escalated"] is False
    assert out["answer"] == "A"
    assert out["raw"]["expensive"] is None


def test_escalates_when_cheap_fails_exp_passes(policy: UnifiedPolicy) -> None:
    cheap = FakeBackend(answer="A", retrieval_score=0.10, semantic_entropy=0.90)
    expensive = FakeBackend(answer="B", retrieval_score=0.95, semantic_entropy=0.05)
    ctrl = CRAGUnifiedController(
        cheap_policy=policy, exp_policy=policy,
        cheap_backend=cheap, expensive_backend=expensive,
    )
    out = ctrl.infer("q")
    assert out["tier"] == "expensive"
    assert out["escalated"] is True
    assert out["answer"] == "B"


def test_abstains_when_both_fail(policy: UnifiedPolicy) -> None:
    cheap = FakeBackend(answer="A", retrieval_score=0.10, semantic_entropy=0.95)
    expensive = FakeBackend(answer="B", retrieval_score=0.10, semantic_entropy=0.95)
    ctrl = CRAGUnifiedController(
        cheap_policy=policy, exp_policy=policy,
        cheap_backend=cheap, expensive_backend=expensive,
    )
    out = ctrl.infer("q")
    assert out["tier"] == "abstain"
    assert out["answer"] is None


def test_unified_risk_monotone() -> None:
    """unified_risk should not decrease as either retrieval_score drops or SE rises."""
    p = make_policy()
    base = p.unified_risk(retrieval_score=0.80, se_score=0.20)
    worse_retrieval = p.unified_risk(retrieval_score=0.40, se_score=0.20)
    worse_se = p.unified_risk(retrieval_score=0.80, se_score=0.80)
    assert worse_retrieval >= base
    assert worse_se >= base
