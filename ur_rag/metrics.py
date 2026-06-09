"""
This is generic and works for:

SE-only: scores = semantic_entropy, low_is_good=True

Retrieval-only: scores = retrieval_score, low_is_good=False

Unified risk: scores = unified_risk, low_is_good=True
"""
# ur_rag/metrics.py
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import logging
logger = logging.getLogger(__name__)


@dataclass
class RiskCoverageCurve:
    coverage: np.ndarray   # shape (n,)
    risk: np.ndarray       # shape (n,)
    aurc: float            # scalar


def compute_risk_coverage_curve(scores, fails, low_is_good, ids=None) -> RiskCoverageCurve:
    scores = np.asarray(scores, dtype=float)
    fails = np.asarray(fails, dtype=int)

    assert scores.shape == fails.shape
    n = len(scores)
    if n == 0:
        raise ValueError("Need at least one example")

    if not np.all((fails == 0) | (fails == 1)):
        raise ValueError("fails must be a 0/1 array")

    # Stable tie-break: if ids not provided, use input order indices
    if ids is None:
        ids = np.arange(n, dtype=np.int64)
    else:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.shape != (n,):
            raise ValueError("ids must have shape (n,)")

    if low_is_good:
        scores2 = np.where(np.isfinite(scores), scores, np.inf)
        order = np.lexsort((ids, scores2))          # (score asc, id asc)
    else:
        scores2 = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.lexsort((ids, -scores2))         # (score desc, id asc)


    fails_sorted = fails[order]

    coverage = np.empty(n, dtype=float)
    risk = np.empty(n, dtype=float)

    cumulative_fails = 0
    for i in range(n):
        cumulative_fails += fails_sorted[i]
        shipped = i + 1
        coverage[i] = shipped / n
        risk[i] = cumulative_fails / shipped

    cov_ext = np.concatenate([[0.0], coverage])
    risk_ext = np.concatenate([[0.0], risk])

    aurc = float(np.trapezoid(risk_ext, cov_ext))
    return RiskCoverageCurve(coverage=coverage, risk=risk, aurc=aurc)
