# ur_rag/online.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List

import numpy as np

from .rag_backend import RAGBackend
from .rag_types import RAGResult
from .offline import Thresholds
from .data import UnifiedPolicy

try:
    from .verifier import EvidenceSupportScorer  # type: ignore
except Exception:  # pragma: no cover
    EvidenceSupportScorer = None  # type: ignore


# =========================
# Helpers (match offline/eval behavior)
# =========================

def _get_meta(res: RAGResult) -> Dict[str, Any]:
    m = getattr(res, "meta", None)
    return m if isinstance(m, dict) else {}


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    except Exception:
        return None


def _as_float_or_nan(x: Any) -> float:
    v = _safe_float(x)
    return float(v) if v is not None else float("nan")


def _to_public_optional(x: float) -> Optional[float]:
    return float(x) if np.isfinite(x) else None


def _sanitize_retrieval_score(x: Any) -> float:
    # Conservative: invalid retrieval behaves like "very bad retrieval".
    v = _safe_float(x)
    return float(v) if v is not None else -1e9


def _sanitize_semantic_entropy(x: Any) -> float:
    # Conservative: invalid/negative SE behaves like huge entropy.
    v = _safe_float(x)
    if v is None or v < 0.0:
        return 1e9
    return float(v)


def _se_is_valid_res(res: RAGResult) -> bool:
    """
    Match eval_policy._se_is_valid():
      - se_valid must be 1
      - se_n_clusters must not be 0 (allow -1)
      - semantic_entropy finite and >= 0
    """
    meta = _get_meta(res)
    se_valid = int(meta.get("se_valid", getattr(res, "se_valid", 1)))
    if se_valid != 1:
        return False
    ncl = int(meta.get("se_n_clusters", getattr(res, "se_n_clusters", -1)))
    if ncl == 0:
        return False
    s = _safe_float(getattr(res, "semantic_entropy", meta.get("semantic_entropy", None)))
    return (s is not None) and (s >= 0.0)


def _policy_expected_features(policy: UnifiedPolicy) -> Dict[str, bool]:
    # Interpret "expects" as weight > 0 (feature influences risk).
    w_sup = float(getattr(policy, "w_sup", 0.0))
    w_agree = float(getattr(policy, "w_agree", 0.0))
    return {
        "p_max_cluster": w_agree > 0.0,
        "pred_answer_support": w_sup > 0.0,
    }


def _missing_feature_warnings(
    *,
    policy: UnifiedPolicy,
    p_max_cluster: float,
    pred_answer_support: float,
    support_enabled: bool,
    has_pmax_from_backend: bool,
) -> List[str]:
    exp = _policy_expected_features(policy)
    warns: List[str] = []
    if exp["pred_answer_support"] and not support_enabled:
        warns.append("policy.w_sup>0 but support scorer disabled (pred_answer_support missing).")
    if exp["pred_answer_support"] and support_enabled and (not np.isfinite(pred_answer_support)):
        warns.append("policy.w_sup>0 but pred_answer_support unavailable for this query (missing/exception).")
    if exp["p_max_cluster"] and (not has_pmax_from_backend or not np.isfinite(p_max_cluster)):
        warns.append("policy.w_agree>0 but se_p_max_cluster missing from backend/meta.")
    return warns


def _unified_risk_if_available(
    policy: UnifiedPolicy,
    r: float,
    se: float,
    pmax: float,
    psup: float,
) -> Optional[float]:
    # Not all UnifiedPolicy implementations expose unified_risk().
    fn = getattr(policy, "unified_risk", None)
    if callable(fn):
        try:
            v = fn(r, se, p_max_cluster=pmax, pred_answer_support=psup)
            vv = _safe_float(v)
            return vv
        except Exception:
            return None
    return None


# =========================
# Controllers
# =========================

@dataclass
class CRCSEController:
    """
    Two-tier CRC+SE controller with decomposed thresholds.
    """
    cheap_thresholds: Thresholds
    exp_thresholds: Thresholds
    cheap_backend: RAGBackend
    expensive_backend: RAGBackend

    def _run_tier(self, backend: RAGBackend, query: str) -> RAGResult:
        res = backend.run(query)
        if not isinstance(res, RAGResult):
            raise TypeError("Backend.run must return RAGResult for production inference.")
        return res

    def infer(self, query: str) -> Dict[str, Any]:
        cheap_res = self._run_tier(self.cheap_backend, query)
        r1 = _sanitize_retrieval_score(getattr(cheap_res, "retrieval_score", None))
        s1 = _sanitize_semantic_entropy(getattr(cheap_res, "semantic_entropy", None))
        se_ok_1 = _se_is_valid_res(cheap_res)
        passes_1 = bool(se_ok_1 and self.cheap_thresholds.passes(r1, s1))

        if passes_1:
            return {
                "tier": "cheap",
                "escalated": False,
                "answer": cheap_res.answer,
                "documents": cheap_res.documents,
                "scores": {
                    "retrieval_score": r1,
                    "semantic_entropy": s1,
                },
                "debug": {
                    "cheap": {"se_ok": se_ok_1, "passes": passes_1},
                    "warnings": [],
                },
                "raw": {"cheap": cheap_res, "expensive": None},
            }

        exp_res = self._run_tier(self.expensive_backend, query)
        r2 = _sanitize_retrieval_score(getattr(exp_res, "retrieval_score", None))
        s2 = _sanitize_semantic_entropy(getattr(exp_res, "semantic_entropy", None))
        se_ok_2 = _se_is_valid_res(exp_res)
        passes_2 = bool(se_ok_2 and self.exp_thresholds.passes(r2, s2))

        if passes_2:
            return {
                "tier": "expensive",
                "escalated": True,
                "answer": exp_res.answer,
                "documents": exp_res.documents,
                "scores": {
                    "retrieval_score": r2,
                    "semantic_entropy": s2,
                },
                "debug": {
                    "cheap": {"se_ok": se_ok_1, "passes": False},
                    "expensive": {"se_ok": se_ok_2, "passes": True},
                    "warnings": [],
                },
                "raw": {"cheap": cheap_res, "expensive": exp_res},
            }

        return {
            "tier": "abstain",
            "escalated": True,
            "answer": None,
            "documents": exp_res.documents,
            "scores": {
                "retrieval_score": r2,
                "semantic_entropy": s2,
            },
            "debug": {
                "cheap": {"se_ok": se_ok_1, "passes": False},
                "expensive": {"se_ok": se_ok_2, "passes": False},
                "warnings": [],
            },
            "raw": {"cheap": cheap_res, "expensive": exp_res},
        }


@dataclass
class CRAGUnifiedController:
    """
    Two-tier controller using unified policy thresholds.

    Key alignment rules for paper/prod:
      - invalid SE => forced fail tier (escalate/abstain)
      - retrieval/SE sanitized conservatively
      - optional features are passed as NaN internally (to match offline math)
      - BUT we also emit warnings if the policy expects features (weight > 0)
        and those features are missing at inference time
    """

    cheap_policy: UnifiedPolicy
    exp_policy: UnifiedPolicy
    cheap_backend: RAGBackend
    expensive_backend: RAGBackend
    support_scorer: Optional["EvidenceSupportScorer"] = None

    def _run_tier(self, backend: RAGBackend, query: str) -> RAGResult:
        res = backend.run(query)
        if not isinstance(res, RAGResult):
            raise TypeError("Backend.run must return RAGResult for production inference.")
        return res

    def _pred_answer_support(self, res: RAGResult) -> Optional[float]:
        if self.support_scorer is None:
            return None
        docs = list(getattr(res, "documents", []) or [])
        ans = (getattr(res, "answer", "") or "").strip()
        if not ans:
            return None
        try:
            s = self.support_scorer.max_over_docs(docs, ans)
            return _safe_float(s.get("support"))
        except Exception:
            return None

    def _tier_features(
        self,
        res: RAGResult,
    ) -> Tuple[float, float, float, float, bool, bool]:
        r = _sanitize_retrieval_score(getattr(res, "retrieval_score", None))
        se = _sanitize_semantic_entropy(getattr(res, "semantic_entropy", None))
        meta = _get_meta(res)

        # pmax: from meta or res; we track whether backend provided it
        raw_pmax = meta.get("se_p_max_cluster", getattr(res, "se_p_max_cluster", None))
        has_pmax = raw_pmax is not None
        pmax = _as_float_or_nan(raw_pmax)

        psup = _as_float_or_nan(self._pred_answer_support(res))

        se_ok = _se_is_valid_res(res)
        return r, se, pmax, psup, se_ok, has_pmax

    def infer(self, query: str) -> Dict[str, Any]:
        warnings: List[str] = []

        # -------- Tier 1 --------
        cheap_res = self._run_tier(self.cheap_backend, query)
        r1, s1, pmax1, psup1, se_ok_1, has_pmax_1 = self._tier_features(cheap_res)

        warnings += _missing_feature_warnings(
            policy=self.cheap_policy,
            p_max_cluster=pmax1,
            pred_answer_support=psup1,
            support_enabled=(self.support_scorer is not None),
            has_pmax_from_backend=has_pmax_1,
        )

        passes_1 = bool(se_ok_1 and self.cheap_policy.passes(r1, s1, p_max_cluster=pmax1, pred_answer_support=psup1))
        risk_1 = _unified_risk_if_available(self.cheap_policy, r1, s1, pmax1, psup1)

        if passes_1:
            return {
                "tier": "cheap",
                "escalated": False,
                "answer": cheap_res.answer,
                "documents": cheap_res.documents,
                "scores": {
                    "retrieval_score": r1,
                    "semantic_entropy": s1,
                    "p_max_cluster": _to_public_optional(pmax1),
                    "pred_answer_support": _to_public_optional(psup1),
                    "unified_risk": risk_1,
                },
                "debug": {
                    "cheap": {
                        "se_ok": se_ok_1,
                        "passes": True,
                    },
                    "warnings": warnings,
                },
                "raw": {"cheap": cheap_res, "expensive": None},
            }

        # -------- Tier 2 --------
        exp_res = self._run_tier(self.expensive_backend, query)
        r2, s2, pmax2, psup2, se_ok_2, has_pmax_2 = self._tier_features(exp_res)

        warnings += _missing_feature_warnings(
            policy=self.exp_policy,
            p_max_cluster=pmax2,
            pred_answer_support=psup2,
            support_enabled=(self.support_scorer is not None),
            has_pmax_from_backend=has_pmax_2,
        )

        passes_2 = bool(se_ok_2 and self.exp_policy.passes(r2, s2, p_max_cluster=pmax2, pred_answer_support=psup2))
        risk_2 = _unified_risk_if_available(self.exp_policy, r2, s2, pmax2, psup2)

        if passes_2:
            return {
                "tier": "expensive",
                "escalated": True,
                "answer": exp_res.answer,
                "documents": exp_res.documents,
                "scores": {
                    "retrieval_score": r2,
                    "semantic_entropy": s2,
                    "p_max_cluster": _to_public_optional(pmax2),
                    "pred_answer_support": _to_public_optional(psup2),
                    "unified_risk": risk_2,
                },
                "debug": {
                    "cheap": {"se_ok": se_ok_1, "passes": False},
                    "expensive": {"se_ok": se_ok_2, "passes": True},
                    "warnings": warnings,
                },
                "raw": {"cheap": cheap_res, "expensive": exp_res},
            }

        return {
            "tier": "abstain",
            "escalated": True,
            "answer": None,
            "documents": exp_res.documents,
            "scores": {
                "retrieval_score": r2,
                "semantic_entropy": s2,
                "p_max_cluster": _to_public_optional(pmax2),
                "pred_answer_support": _to_public_optional(psup2),
                "unified_risk": risk_2,
            },
            "debug": {
                "cheap": {"se_ok": se_ok_1, "passes": False},
                "expensive": {"se_ok": se_ok_2, "passes": False},
                "warnings": warnings,
            },
            "raw": {"cheap": cheap_res, "expensive": exp_res},
        }
