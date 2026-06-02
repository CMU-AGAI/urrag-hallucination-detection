from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import pickle
import numpy as np

import logging
logger = logging.getLogger(__name__)

# ------------------------- Examples (rows) -----------------------------------


@dataclass
class CheapExample:
    """One example for the cheap tier (used for calibration + evaluation)."""

    id: str
    question: str
    retrieval_score: float
    semantic_entropy: float
    fail_ret: int
    fail_gen: int
    is_correct: int

    # Retrieval-quality diagnostics (optional if missing)
    entail_score: float = np.nan
    rougeL_recall: float = np.nan
    support_score: float = np.nan

    # Extra diagnostics (optional)
    evidence_f1: float = np.nan
    answer_f1: float = np.nan

    # NEW: generation-risk features (optional if missing)
    pred_answer_support: float = np.nan  # support(pred_answer | docs)
    se_n_clusters: int = -1
    se_p_max_cluster: float = np.nan
    se_p_top2_gap: float = np.nan
    avg_logp: float = np.nan
    min_logp: float = np.nan
    answer_len: int = -1
    refusal: int = -1

    # SE validity flags
    se_valid: int = 1
    se_bad: int = 0
    se_capped: int = 0
    fail_sys: int = 0

    # Logged token accounting (optional; used by posthoc cost analysis)
    llm_prompt_tokens: float = np.nan
    llm_completion_tokens: float = np.nan
    llm_total_tokens: float = np.nan


@dataclass
class ExpExample:
    """One example for the expensive tier (used for calibration + evaluation)."""

    id: str
    question: str
    retrieval_score: float
    semantic_entropy: float
    fail_ret: int
    fail_gen: int
    is_correct: int

    entail_score: float = np.nan
    rougeL_recall: float = np.nan
    support_score: float = np.nan

    evidence_f1: float = np.nan
    answer_f1: float = np.nan

    pred_answer_support: float = np.nan
    se_n_clusters: int = -1
    se_p_max_cluster: float = np.nan
    se_p_top2_gap: float = np.nan
    avg_logp: float = np.nan
    min_logp: float = np.nan
    answer_len: int = -1
    refusal: int = -1

    se_valid: int = 1
    se_bad: int = 0
    se_capped: int = 0
    fail_sys: int = 0

    llm_prompt_tokens: float = np.nan
    llm_completion_tokens: float = np.nan
    llm_total_tokens: float = np.nan


# ------------------------- Unified Policy ------------------------------------


@dataclass
class UnifiedPolicy:
    """
    Unified policy with better generative risk signals.

    Base:
      risk_ret = 1 - retrieval_score
      risk_se  = min(1, SE / se_scale)

    Added gen-risk signals (optional at runtime):
      risk_agree   = 1 - p_max_cluster          (high if samples disagree)
      risk_support = 1 - pred_answer_support     (high if answer not supported by docs)

    unified_risk = max(
        lambda_ret * risk_ret,
        max(lambda_se * risk_se, w_agree * risk_agree, w_sup * risk_support)
    )

    Ship if unified_risk <= tau_unified.
    """

    alpha: float
    lambda_ret: float
    lambda_se: float
    se_quantile: float
    se_scale: float
    tau_unified: float
    grid: Any
    idx: int
    bound: float
    ret_lo: float = 0.0
    ret_hi: float = 1.0

    w_agree: float = 0.0
    w_sup: float = 0.0

    # ---------- runtime gating ----------

    def unified_risk(
        self,
        retrieval_score: float,
        se_score: float,
        *,
        p_max_cluster: Optional[float] = None,
        pred_answer_support: Optional[float] = None,
    ) -> float:
        r = float(retrieval_score)
        s = float(se_score)

        # Retrieval risk (normalize to [0,1] using calibration stats)
        denom = float(self.ret_hi) - float(self.ret_lo)
        if not np.isfinite(denom) or denom <= 1e-12:
            r_norm = min(1.0, max(0.0, r))
        else:
            r_norm = (r - float(self.ret_lo)) / denom
            r_norm = min(1.0, max(0.0, r_norm))

        risk_ret = 1.0 - r_norm

        # SE risk (robust to NaN/inf)
        se_scale = self.se_scale if float(self.se_scale) > 0.0 else 1.0
        if not np.isfinite(s) or s < 0.0:
            # invalid SE => max generation risk
            risk_se = 1.0
        else:
            risk_se = min(1.0, s / se_scale)

        # Agreement risk (optional)
        risk_agree = 0.0
        if p_max_cluster is not None and not np.isnan(p_max_cluster):
            pm = float(p_max_cluster)
            pm = min(1.0, max(0.0, pm))
            risk_agree = 1.0 - pm

        # Pred-answer support risk (optional)
        risk_sup = 0.0
        if pred_answer_support is not None and not np.isnan(pred_answer_support):
            ps = float(pred_answer_support)
            ps = min(1.0, max(0.0, ps))
            risk_sup = 1.0 - ps

        risk_gen = max(self.lambda_se * risk_se, self.w_agree * risk_agree, self.w_sup * risk_sup)
        return max(self.lambda_ret * risk_ret, risk_gen)

    def passes(
        self,
        retrieval_score: float,
        se_score: float,
        *,
        p_max_cluster: Optional[float] = None,
        pred_answer_support: Optional[float] = None,
    ) -> bool:
        """Ship if unified_risk <= tau_unified."""
        return (
            self.unified_risk(
                retrieval_score,
                se_score,
                p_max_cluster=p_max_cluster,
                pred_answer_support=pred_answer_support,
            )
            <= self.tau_unified
        )

    # ---------- JSON (de)serialization ----------

    def to_dict(self) -> Dict[str, Any]:
        def to_py(x):
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, (np.floating, np.integer)):
                return x.item()
            if isinstance(x, list):
                return [to_py(v) for v in x]
            if isinstance(x, tuple):
                return [to_py(v) for v in x]
            if isinstance(x, dict):
                return {k: to_py(v) for k, v in x.items()}
            return x

        return {
            "method": "crag_unified_v2",
            "alpha": float(self.alpha),
            "lambda_ret": float(self.lambda_ret),
            "lambda_se": float(self.lambda_se),
            "w_agree": float(self.w_agree),
            "w_sup": float(self.w_sup),
            "se_quantile": float(self.se_quantile),
            "se_scale": float(self.se_scale),
            "tau_unified": float(self.tau_unified),
            "grid": to_py(self.grid),
            "idx": int(self.idx),
            "bound": float(self.bound),
            "ret_lo": float(self.ret_lo),
            "ret_hi": float(self.ret_hi),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnifiedPolicy":
        method = data.get("method", "crag_unified")
        if method not in ("crag_unified", "crag_unified_v1", "crag_unified_v2"):
            raise ValueError(f"Not a CRAG unified policy dict: {method}")

        # NOTE: keep your defaults as-is, but correct the comment mismatch:
        # If missing, we default to 0.0 (safer backward-compat than 1.0)
        return cls(
            alpha=float(data["alpha"]),
            lambda_ret=float(data["lambda_ret"]),
            lambda_se=float(data["lambda_se"]),
            w_agree=float(data.get("w_agree", 0.0)),
            w_sup=float(data.get("w_sup", 0.0)),
            se_quantile=float(data["se_quantile"]),
            se_scale=float(data["se_scale"]),
            tau_unified=float(data["tau_unified"]),
            grid=np.array(data["grid"], dtype=float),
            idx=int(data["idx"]),
            bound=float(data["bound"]),
            ret_lo=float(data.get("ret_lo", 0.0)),
            ret_hi=float(data.get("ret_hi", 1.0)),
        )


# ------------------------- Loaders -------------------------------------------


def _safe_float(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v
    except Exception:
        return float(default)


def load_cheap_examples(path: str) -> List[CheapExample]:
    with open(path, "rb") as f:
        raw = pickle.load(f)

    out: List[CheapExample] = []
    for row in raw:
        out.append(
            CheapExample(
                id=str(row["id"]),
                question=str(row["question"]),
                retrieval_score=_safe_float(row["retrieval_score"]),
                semantic_entropy=_safe_float(row.get("semantic_entropy", np.nan)),
                fail_ret=int(row["fail_ret"]),
                fail_gen=int(row["fail_gen"]),
                is_correct=int(row["is_correct"]),
                entail_score=_safe_float(row.get("entail_score", np.nan)),
                rougeL_recall=_safe_float(row.get("rougeL_recall", np.nan)),
                support_score=_safe_float(row.get("support_score", np.nan)),
                evidence_f1=_safe_float(row.get("evidence_f1", np.nan)),
                answer_f1=_safe_float(row.get("answer_f1", np.nan)),
                pred_answer_support=_safe_float(row.get("pred_answer_support", np.nan)),
                se_n_clusters=int(row.get("se_n_clusters", -1)),
                se_p_max_cluster=_safe_float(row.get("se_p_max_cluster", np.nan)),
                se_p_top2_gap=_safe_float(row.get("se_p_top2_gap", np.nan)),
                avg_logp=_safe_float(row.get("avg_logp", np.nan)),
                min_logp=_safe_float(row.get("min_logp", np.nan)),
                answer_len=int(row.get("answer_len", -1)),
                refusal=int(row.get("refusal", -1)),
                se_valid=int(row.get("se_valid", 1)),
                se_bad=int(row.get("se_bad", 0)),
                se_capped=int(row.get("se_capped", 0)),
                fail_sys=int(row.get("fail_sys", 0)),
                llm_prompt_tokens=_safe_float(row.get("llm_prompt_tokens", np.nan)),
                llm_completion_tokens=_safe_float(row.get("llm_completion_tokens", np.nan)),
                llm_total_tokens=_safe_float(row.get("llm_total_tokens", np.nan)),

            )
        )
    return out


def load_exp_examples(path: str) -> List[ExpExample]:
    with open(path, "rb") as f:
        raw = pickle.load(f)

    out: List[ExpExample] = []
    for row in raw:
        out.append(
            ExpExample(
                id=str(row["id"]),
                question=str(row["question"]),
                retrieval_score=float(row["retrieval_score"]),
                semantic_entropy=_safe_float(row.get("semantic_entropy", np.nan)),
                fail_ret=int(row["fail_ret"]),
                fail_gen=int(row["fail_gen"]),
                is_correct=int(row["is_correct"]),
                entail_score=_safe_float(row.get("entail_score", np.nan)),
                rougeL_recall=_safe_float(row.get("rougeL_recall", np.nan)),
                support_score=_safe_float(row.get("support_score", np.nan)),
                evidence_f1=_safe_float(row.get("evidence_f1", np.nan)),
                answer_f1=_safe_float(row.get("answer_f1", np.nan)),
                pred_answer_support=_safe_float(row.get("pred_answer_support", np.nan)),
                se_n_clusters=int(row.get("se_n_clusters", -1)),
                se_p_max_cluster=_safe_float(row.get("se_p_max_cluster", np.nan)),
                se_p_top2_gap=_safe_float(row.get("se_p_top2_gap", np.nan)),
                avg_logp=_safe_float(row.get("avg_logp", np.nan)),
                min_logp=_safe_float(row.get("min_logp", np.nan)),
                answer_len=int(row.get("answer_len", -1)),
                refusal=int(row.get("refusal", -1)),
                se_valid=int(row.get("se_valid", 1)),
                se_bad=int(row.get("se_bad", 0)),
                se_capped=int(row.get("se_capped", 0)),
                fail_sys=int(row.get("fail_sys", 0)),
                llm_prompt_tokens=_safe_float(row.get("llm_prompt_tokens", np.nan)),
                llm_completion_tokens=_safe_float(row.get("llm_completion_tokens", np.nan)),
                llm_total_tokens=_safe_float(row.get("llm_total_tokens", np.nan)),
            )
        )
    return out
