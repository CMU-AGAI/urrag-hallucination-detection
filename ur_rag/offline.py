from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Union

import numpy as np

from .crc_math import (
    build_ret_loss_matrix,
    build_se_loss_matrix,
    build_unified_loss_matrix,
    get_lhat,
)
from .data import CheapExample, UnifiedPolicy
import logging
logger = logging.getLogger(__name__)


# -------------------------
# Internal helpers
# -------------------------

def _to_py(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, list):
        return [_to_py(v) for v in x]
    if isinstance(x, tuple):
        return [_to_py(v) for v in x]
    if isinstance(x, dict):
        return {k: _to_py(v) for k, v in x.items()}
    return x


def _sanitize_retrieval_scores(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Replace non-finite retrieval scores (NaN/Inf) with a low finite floor.

    Returns:
      r_sanitized: np.ndarray
      bad_mask: boolean mask where original r was non-finite
    """
    bad = ~np.isfinite(r)
    if not np.any(bad):
        return r, bad

    finite_vals = r[~bad]
    if finite_vals.size == 0:
        raise ValueError("All retrieval_score values are NaN/Inf; cannot proceed.")

    r_floor = float(finite_vals.min()) - 1.0
    r2 = r.copy()
    r2[bad] = r_floor
    return r2, bad


def _finite_unique_grid(x: np.ndarray, *, name: str) -> np.ndarray:
    """
    Build a finite-only sorted unique grid. Raises if empty.
    """
    xf = x[np.isfinite(x)]
    if xf.size == 0:
        raise ValueError(f"{name} has no finite values; cannot build grid.")
    grid = np.unique(xf)
    grid.sort()
    return grid


# -------------------------
# Policies / Thresholds
# -------------------------

@dataclass
class Thresholds:
    alpha_ret: float
    alpha_se: float
    tau_ret: float
    tau_se: float
    ret_grid: Any
    se_grid: Any
    idx_ret: int
    idx_se: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha_ret": float(self.alpha_ret),
            "alpha_se": float(self.alpha_se),
            "tau_ret": float(self.tau_ret),
            "tau_se": float(self.tau_se),
            "ret_grid": _to_py(self.ret_grid),
            "se_grid": _to_py(self.se_grid),
            "idx_ret": int(self.idx_ret),
            "idx_se": int(self.idx_se),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Thresholds":
        return cls(
            alpha_ret=float(data["alpha_ret"]),
            alpha_se=float(data["alpha_se"]),
            tau_ret=float(data["tau_ret"]),
            tau_se=float(data["tau_se"]),
            ret_grid=np.array(data["ret_grid"], dtype=float),
            se_grid=np.array(data["se_grid"], dtype=float),
            idx_ret=int(data["idx_ret"]),
            idx_se=int(data["idx_se"]),
        )

    def passes(self, retrieval_score: float, se_score: float) -> bool:
        return (float(retrieval_score) >= float(self.tau_ret)) and (float(se_score) <= float(self.tau_se))


def calibrate_thresholds(
    cheap_examples: List[CheapExample],
    alpha_ret: float = 0.1,
    alpha_se: float = 0.1,
) -> Thresholds:
    """
    Two-stage decomposed gate calibration:

      1) retrieval: ship if r >= tau_ret
      2) generation: ship if SE <= tau_se

    SE calibrated only on examples that:
      - have good retrieval (fail_ret == 0)
      - would pass retrieval gate (r >= tau_ret)
      - have valid, finite SE (se_valid==1 and finite)
    """
    if not cheap_examples:
        raise ValueError("Need at least one cheap example for calibration")

    r = np.array([e.retrieval_score for e in cheap_examples], dtype=float)
    se = np.array([e.semantic_entropy for e in cheap_examples], dtype=float)

    fail_ret = np.array([e.fail_ret for e in cheap_examples], dtype=int)
    fail_gen = np.array([e.fail_gen for e in cheap_examples], dtype=int)

    se_valid = np.array([int(getattr(e, "se_valid", 1)) for e in cheap_examples], dtype=int)
    se_ncl = np.array([int(getattr(e, "se_n_clusters", -1)) for e in cheap_examples], dtype=int)

    # sanitize retrieval scores
    r, bad_r = _sanitize_retrieval_scores(r)
    if np.any(bad_r):
        # conservative: invalid retrieval score -> treat as retrieval failure for calibration
        fail_ret = fail_ret.copy()
        fail_ret[bad_r] = 1

    # ----- Retrieval CRC -----
    ret_grid = _finite_unique_grid(r, name="ret_scores")
    loss_ret = build_ret_loss_matrix(r, fail_ret, ret_grid)

    idx_ret, bound_ret = get_lhat(
        loss_ret,
        alpha=alpha_ret,
        B=1.0,
        ship_increases_with_threshold=False,
    )
    tau_ret = float(ret_grid[idx_ret])
    if bound_ret > alpha_ret:
        # no threshold meets the risk bound -> r >= +inf is never true, tier ships nothing
        tau_ret = float("inf")
    print(f"[offline] retrieval CRC: idx={idx_ret}, tau_ret={tau_ret:.4f}, bound≈{bound_ret:.4f}")

    # ----- SE CRC -----
    valid_se_mask = (se_valid == 1) & np.isfinite(se) & (se >= 0.0) & (se < 1e6 - 1e-6)
    # optionally require at least 1 cluster
    valid_se_mask = valid_se_mask & (se_ncl != 0)

    mask_good_ret = (fail_ret == 0) & (r >= tau_ret) & valid_se_mask
    if not np.any(mask_good_ret):
        tau_se = float("inf")
        se_grid = np.array([tau_se], dtype=float)
        idx_se = 0
        bound_se = 0.0
        print("[offline] SE CRC: no valid SE examples; setting tau_se=+inf (SE gate disabled).")
    else:
        se_good = se[mask_good_ret]
        fail_gen_good = fail_gen[mask_good_ret]

        se_grid = _finite_unique_grid(se_good, name="se_scores(mask_good_ret)")
        loss_se = build_se_loss_matrix(se_good, fail_gen_good, se_grid)

        idx_se, bound_se = get_lhat(
            loss_se,
            alpha=alpha_se,
            B=1.0,
            ship_increases_with_threshold=True,
        )
        tau_se = float(se_grid[idx_se])
        if bound_se > alpha_se:
            # no threshold meets the risk bound -> se <= -inf is never true, tier ships nothing
            tau_se = float("-inf")
        print(f"[offline] SE CRC: idx={idx_se}, tau_se={tau_se:.4f}, bound≈{bound_se:.4f}")

    return Thresholds(
        alpha_ret=float(alpha_ret),
        alpha_se=float(alpha_se),
        tau_ret=float(tau_ret),
        tau_se=float(tau_se),
        ret_grid=ret_grid,
        se_grid=se_grid,
        idx_ret=int(idx_ret),
        idx_se=int(idx_se),
    )


def calibrate_unified_thresholds(
    cheap_examples: List[CheapExample],
    alpha: float = 0.1,
    lambda_ret: float = 1.0,
    lambda_se: float = 1.0,
    se_quantile: float = 0.8,
    *,
    w_agree: float = 1.0,
    w_sup: float = 1.0,
) -> UnifiedPolicy:
    """
    Calibrate a 1D threshold on unified risk.

    Keeps existing functionality, but adds safety:
      - sanitize NaN/Inf retrieval scores
      - ensure unified/grid is finite before calling CRC math
    """
    if not cheap_examples:
        raise ValueError("Need at least one example for calibration")

    r = np.array([e.retrieval_score for e in cheap_examples], dtype=float)
    se = np.array([e.semantic_entropy for e in cheap_examples], dtype=float)
    fail_ret = np.array([e.fail_ret for e in cheap_examples], dtype=int)
    fail_gen = np.array([e.fail_gen for e in cheap_examples], dtype=int)

    se_valid = np.array([int(getattr(e, "se_valid", 1)) for e in cheap_examples], dtype=int)
    se_ncl = np.array([int(getattr(e, "se_n_clusters", -1)) for e in cheap_examples], dtype=int)

    # sanitize retrieval scores
    r, bad_r = _sanitize_retrieval_scores(r)
    if np.any(bad_r):
        # conservative: invalid retrieval score => retrieval failure for unified calibration
        fail_ret = fail_ret.copy()
        fail_ret[bad_r] = 1

    # --- retrieval normalization ---
    ret_lo = float(np.quantile(r, 0.05)) if r.size else 0.0
    ret_hi = float(np.quantile(r, 0.95)) if r.size else 1.0
    if not np.isfinite(ret_lo):
        ret_lo = 0.0
    if not np.isfinite(ret_hi):
        ret_hi = 1.0
    if ret_hi <= ret_lo + 1e-12:
        ret_lo, ret_hi = 0.0, 1.0

    r_norm = (r - ret_lo) / (ret_hi - ret_lo)
    r_norm = np.clip(r_norm, 0.0, 1.0)
    risk_ret = 1.0 - r_norm

    # --- SE scale on valid SE only ---
    valid_se_mask = (se_valid == 1) & np.isfinite(se) & (se >= 0.0) & (se < 1e6 - 1e-6)
    valid_se_mask = valid_se_mask & (se_ncl != 0)

    se_for_scale = se[valid_se_mask]
    if se_for_scale.size == 0:
        S_scale = 1.0
        print("[offline] unified CRAG: no valid SE for scale; using se_scale=1.0")
    else:
        S_scale = float(np.quantile(se_for_scale, se_quantile))
        if not np.isfinite(S_scale) or S_scale <= 0.0:
            m = float(np.mean(se_for_scale))
            S_scale = m if np.isfinite(m) and m > 0.0 else 1.0

    # risk_se: invalid SE => treat as max risk (1.0)
    risk_se = np.ones_like(se, dtype=float)
    finite_se = np.isfinite(se) & (se >= 0.0)
    risk_se[finite_se] = np.clip(se[finite_se] / S_scale, 0.0, 1.0)

    # --- optional gen-risk features ---
    pmax = np.array([getattr(e, "se_p_max_cluster", np.nan) for e in cheap_examples], dtype=float)
    psup = np.array([getattr(e, "pred_answer_support", np.nan) for e in cheap_examples], dtype=float)

    risk_agree = np.zeros_like(risk_se)
    finite_pmax = np.isfinite(pmax)
    if np.any(finite_pmax):
        pm = np.clip(pmax[finite_pmax], 0.0, 1.0)
        risk_agree[finite_pmax] = 1.0 - pm

    risk_sup = np.zeros_like(risk_se)
    finite_psup = np.isfinite(psup)
    if np.any(finite_psup):
        sp = np.clip(psup[finite_psup], 0.0, 1.0)
        risk_sup[finite_psup] = 1.0 - sp

    risk_gen = np.maximum.reduce(
        [
            lambda_se * risk_se,
            w_agree * risk_agree,
            w_sup * risk_sup,
        ]
    )

    unified = np.maximum(lambda_ret * risk_ret, risk_gen)

    # failure if retrieval OR generation fails
    fail = np.where((fail_ret == 1) | (fail_gen == 1), 1, 0)

    # finite-safe grid (prevents NaN/Inf crash)
    grid = _finite_unique_grid(unified, name="unified_scores")

    loss = build_unified_loss_matrix(unified, fail, grid)

    idx, bound = get_lhat(
        loss,
        alpha=float(alpha),
        B=1.0,
        ship_increases_with_threshold=True,
    )

    tau_unified = float(grid[idx])
    if bound > alpha:
        # no threshold meets the risk bound -> unified_risk <= -inf is never true, tier ships nothing
        tau_unified = float("-inf")

    print(
        f"[offline] unified CRAG: alpha={alpha:.3f}, idx={idx}, tau_unified={tau_unified:.4f}, "
        f"bound≈{bound:.4f}, se_scale={S_scale:.4f}, w_agree={w_agree:.3f}, w_sup={w_sup:.3f}"
    )

    return UnifiedPolicy(
        alpha=float(alpha),
        lambda_ret=float(lambda_ret),
        lambda_se=float(lambda_se),
        se_quantile=float(se_quantile),
        se_scale=float(S_scale),
        tau_unified=float(tau_unified),
        grid=grid,
        idx=int(idx),
        bound=float(bound),
        ret_lo=float(ret_lo),
        ret_hi=float(ret_hi),
        w_agree=float(w_agree),
        w_sup=float(w_sup),
    )


def compute_unified_scores_for_examples(
    examples: Sequence[CheapExample],
    lambda_ret: float,
    lambda_se: float,
    se_quantile: float,
    *,
    w_agree: float = 1.0,
    w_sup: float = 1.0,
    se_scale: float | None = None,
    ret_lo: float | None = None,
    ret_hi: float | None = None,
) -> np.ndarray:
    """
    Compute unified scores for a set of examples (used for AURC, plots, etc.).

    Keeps existing functionality, but adds safety:
      - sanitize NaN/Inf retrieval scores
      - does NOT touch fail_ret (not available here)
    """
    r = np.array([e.retrieval_score for e in examples], dtype=float)
    se = np.array([e.semantic_entropy for e in examples], dtype=float)

    # sanitize retrieval scores
    r, _bad_r = _sanitize_retrieval_scores(r)

    se_valid = np.array([int(getattr(e, "se_valid", 1)) for e in examples], dtype=int)
    se_ncl = np.array([int(getattr(e, "se_n_clusters", -1)) for e in examples], dtype=int)

    if not (0.0 < float(se_quantile) <= 1.0):
        raise ValueError("se_quantile must be in (0, 1]")

    valid_se_mask = (se_valid == 1) & np.isfinite(se) & (se >= 0.0) & (se < 1e6 - 1e-6)
    valid_se_mask = valid_se_mask & (se_ncl != 0)

    if se_scale is None:
        se_for_scale = se[valid_se_mask]
        if se_for_scale.size:
            scale = float(np.quantile(se_for_scale, se_quantile))
            if not np.isfinite(scale) or scale <= 0.0:
                m = float(np.mean(se_for_scale))
                scale = m if np.isfinite(m) and m > 0.0 else 1.0
        else:
            scale = 1.0
    else:
        scale = float(se_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0

    # normalize retrieval
    if ret_lo is None or ret_hi is None:
        _lo = float(np.quantile(r, 0.05)) if r.size else 0.0
        _hi = float(np.quantile(r, 0.95)) if r.size else 1.0
    else:
        _lo = float(ret_lo)
        _hi = float(ret_hi)

    if not np.isfinite(_lo):
        _lo = 0.0
    if not np.isfinite(_hi):
        _hi = 1.0
    if _hi <= _lo + 1e-12:
        _lo, _hi = 0.0, 1.0

    r_norm = (r - _lo) / (_hi - _lo)
    r_norm = np.clip(r_norm, 0.0, 1.0)
    risk_ret = 1.0 - r_norm

    # invalid SE => risk_se=1
    risk_se = np.ones_like(se, dtype=float)
    finite_se = np.isfinite(se) & (se >= 0.0)
    risk_se[finite_se] = np.minimum(1.0, se[finite_se] / scale)

    # optional agreement risk
    pmax = np.array([getattr(e, "se_p_max_cluster", np.nan) for e in examples], dtype=float)
    risk_agree = np.zeros_like(risk_se)
    finite_pmax = np.isfinite(pmax)
    if np.any(finite_pmax):
        risk_agree[finite_pmax] = 1.0 - np.clip(pmax[finite_pmax], 0.0, 1.0)

    # optional support risk
    psup = np.array([getattr(e, "pred_answer_support", np.nan) for e in examples], dtype=float)
    risk_sup = np.zeros_like(risk_se)
    finite_psup = np.isfinite(psup)
    if np.any(finite_psup):
        risk_sup[finite_psup] = 1.0 - np.clip(psup[finite_psup], 0.0, 1.0)

    risk_gen = np.maximum.reduce(
        [
            lambda_se * risk_se,
            w_agree * risk_agree,
            w_sup * risk_sup,
        ]
    )

    unified = np.maximum(lambda_ret * risk_ret, risk_gen)
    return unified


# ------------------------- Policy I/O helpers -------------------------

PolicyType = Union[Thresholds, UnifiedPolicy]


def save_policy(thresholds: Thresholds, path: str) -> None:
    """Save Thresholds policy JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"method": "crc_thresholds", **thresholds.to_dict()}, f, indent=2)
    print(f"[offline] wrote policy to {path}")


def load_policy(path: str) -> Thresholds:
    """Load Thresholds policy JSON."""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if "alpha_ret" in d and "tau_ret" in d:
        if "method" in d:
            d = {k: v for k, v in d.items() if k != "method"}
        return Thresholds.from_dict(d)
    raise ValueError(f"Not a Thresholds policy: {path}")


def save_unified_policy(policy: UnifiedPolicy, path: str) -> None:
    """Save UnifiedPolicy JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"method": "crag_unified", **policy.to_dict()}, f, indent=2)
    print(f"[offline] wrote unified policy to {path}")


def load_unified_policy(path: str) -> UnifiedPolicy:
    """Load UnifiedPolicy JSON."""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if "method" in d and str(d["method"]).startswith("crag_unified"):
        d = {k: v for k, v in d.items() if k != "method"}
    return UnifiedPolicy.from_dict(d)
