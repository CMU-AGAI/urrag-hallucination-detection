# ur_rag/se_calculator.py
from __future__ import annotations

from typing import List, Dict, Any, Tuple
import numpy as np

# We try several import paths so this works in your repo and in different layouts.
try:
    from semantic_uncertainty.uncertainty.uncertainty_measures.semantic_entropy import (
        EntailmentDeberta,
        get_semantic_ids,
        logsumexp_by_id,
        predictive_entropy_rao,
    )
except Exception:  # pragma: no cover
    try:
        from uncertainty.uncertainty_measures.semantic_entropy import (  # type: ignore
            EntailmentDeberta,
            get_semantic_ids,
            logsumexp_by_id,
            predictive_entropy_rao,
        )
    except Exception:  # pragma: no cover
        from semantic_entropy import (  # type: ignore
            EntailmentDeberta,
            get_semantic_ids,
            logsumexp_by_id,
            predictive_entropy_rao,
        )


class SemanticEntropyCalculator:
    """
    JLKO semantic entropy wrapper.

    Inputs:
      - answers: list[str]
      - log_probs: list[float] representing log p(answer|prompt) (recommended: avg token logprob)

    Output:
      - scalar semantic entropy (higher = more uncertain)

    Stats:
      - se_n_clusters
      - se_p_max_cluster
      - se_p_top2_gap
      - se_valid, se_bad, se_capped
    """

    def __init__(self, strict_entailment: bool = False, *, max_se: float = 1e6) -> None:
        self.strict_entailment = bool(strict_entailment)
        self.max_se = float(max_se)
        self._entail_model = EntailmentDeberta()

    def _sanitize_log_probs(self, log_probs: List[float]) -> np.ndarray:
        ll = np.asarray(log_probs, dtype=float)
        ll = np.where(np.isnan(ll), -np.inf, ll)
        ll = np.where(np.isposinf(ll), 0.0, ll)  # defensive
        return ll

    def _bad_output(self) -> Tuple[float, Dict[str, Any]]:
        return float(self.max_se), {
            "se_valid": 0,
            "se_bad": 1,
            "se_capped": 1,
            "se_n_clusters": 0,
            "se_p_max_cluster": float("nan"),
            "se_p_top2_gap": float("nan"),
        }

    def compute(self, answers: List[str], log_probs: List[float]) -> float:
        se, _ = self.compute_with_stats(answers, log_probs)
        return float(se)

    def compute_with_stats(self, answers: List[str], log_probs: List[float]) -> Tuple[float, Dict[str, Any]]:
        if not answers:
            return self._bad_output()

        if len(answers) != len(log_probs):
            raise ValueError(
                f"answers and log_probs must have same length, got {len(answers)} and {len(log_probs)}"
            )

        ll = self._sanitize_log_probs(log_probs)

        # if all -inf => no probability mass
        if not np.any(np.isfinite(ll)):
            return self._bad_output()

        # cluster by semantic equivalence (NLI entailment)
        try:
            semantic_ids = get_semantic_ids(
                answers,
                model=self._entail_model,
                strict_entailment=self.strict_entailment,
                example=None,
            )
        except Exception:
            return self._bad_output()

        # aggregate prob mass per semantic cluster (log-space)
        clustered_log_probs = logsumexp_by_id(
            semantic_ids=semantic_ids,
            log_likelihoods=ll,
            agg="sum_normalized",
        )

        # predictive entropy over cluster distribution
        se = float(predictive_entropy_rao(clustered_log_probs))

        # avoid "-0.0" noise
        if abs(se) < 1e-12:
            se = 0.0

        if not np.isfinite(se):
            return self._bad_output()

        # derive cluster probability stats
        with np.errstate(over="ignore", invalid="ignore"):
            probs = np.exp(np.asarray(clustered_log_probs, dtype=float))

        s = float(np.nansum(probs))
        if not np.isfinite(s) or s <= 0.0:
            return self._bad_output()

        probs = probs / s
        n_clusters = int(len(probs))
        if n_clusters <= 0:
            return self._bad_output()

        ps = np.sort(probs)[::-1]
        p_max = float(ps[0])
        gap = float(ps[0] - ps[1]) if len(ps) >= 2 else float(ps[0])

        # cap SE for calibration stability
        se_capped = 1 if se > self.max_se else 0
        if se > self.max_se:
            se = self.max_se

        stats: Dict[str, Any] = {
            "se_n_clusters": n_clusters,
            "se_p_max_cluster": p_max,
            "se_p_top2_gap": gap,
            "se_valid": 1,
            "se_bad": 0,
            "se_capped": int(se_capped),
        }

        return float(se), stats
