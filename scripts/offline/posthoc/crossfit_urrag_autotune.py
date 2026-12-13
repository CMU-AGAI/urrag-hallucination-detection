"""
For each cell (run_dir):
  - K=5 outer cross-fit on matched cheap+exp examples.
  - Within each train fold:
      * 50/50 inner split (inner-fit / inner-val).
      * Grid-search 4 weights (lambda_ret, lambda_se, w_agree, w_sup):
          - se_scale fit on inner-fit (with the cell's se_quantile=0.8).
          - For each weight combo: compute unified score on inner-fit, calibrate
            CRC threshold per inner-alpha, evaluate (cov, risk) on inner-val.
          - Score combo by risk-vs-coverage AUC on inner-val (lower better).
      * Pick best combo
  - Aggregate across folds (sample-weighted).

Output JSON: {alpha -> {ur_rag_autotune: summary, learned_fusion: summary},
              chosen_weights_per_fold, ...}.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from scripts.offline.eval_policy import simulate_two_tier as simulate_urrag_two_tier
from scripts.offline.posthoc.crossfit_lf_vs_urrag_alpha_sweep import (
    _build_lf_artifact,
    _lf_policy_from_artifact,
)
from scripts.offline.posthoc.learned_fusion_baseline import (
    _simulate_two_tier as simulate_learned_two_tier,
    _valid_label_examples,
)
from ur_rag.crc_math import get_lhat
from ur_rag.data import (
    CheapExample,
    ExpExample,
    UnifiedPolicy,
    load_cheap_examples,
    load_exp_examples,
)
from ur_rag.offline import (
    _finite_unique_grid,
    _sanitize_retrieval_scores,
    build_unified_loss_matrix,
)


# ---------- helpers ----------

def _by_id(examples):
    return {ex.id: ex for ex in examples}


def _fold_ids(ids: Sequence[str], *, folds: int, seed: int) -> List[set]:
    arr = np.array(list(ids), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(arr)
    return [set(x.tolist()) for x in np.array_split(arr, folds)]


def _inner_split(examples: Sequence, fit_frac: float, seed: int) -> Tuple[List, List]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(examples))
    rng.shuffle(idx)
    n_fit = max(1, min(len(idx) - 1, int(round(len(idx) * fit_frac))))
    fit_set = set(idx[:n_fit].tolist())
    fit = [ex for i, ex in enumerate(examples) if i in fit_set]
    val = [ex for i, ex in enumerate(examples) if i not in fit_set]
    return fit, val


# ---------- score computation with precomputed components ----------

@dataclass
class ScoreComponents:
    """Pre-computed risk components per example, so weight-grid eval is pure numpy."""
    risk_ret: np.ndarray
    risk_se: np.ndarray
    risk_agree: np.ndarray
    risk_sup: np.ndarray
    fail_ret: np.ndarray
    fail_gen: np.ndarray
    fail_any: np.ndarray
    se_invalid: np.ndarray
    ret_lo: float
    ret_hi: float
    se_scale: float


def _components(
    examples: Sequence[CheapExample | ExpExample],
    *,
    se_quantile: float,
    ret_lo: float | None = None,
    ret_hi: float | None = None,
    se_scale: float | None = None,
) -> ScoreComponents:
    r = np.array([float(getattr(e, "retrieval_score", np.nan)) for e in examples], dtype=float)
    se = np.array([float(getattr(e, "semantic_entropy", np.nan)) for e in examples], dtype=float)
    se_valid = np.array([int(getattr(e, "se_valid", 1)) for e in examples], dtype=int)
    se_ncl = np.array([int(getattr(e, "se_n_clusters", -1)) for e in examples], dtype=int)
    pmax = np.array([float(getattr(e, "se_p_max_cluster", np.nan)) for e in examples], dtype=float)
    psup = np.array([float(getattr(e, "pred_answer_support", np.nan)) for e in examples], dtype=float)
    fail_ret = np.array([int(getattr(e, "fail_ret", 0)) for e in examples], dtype=int)
    fail_gen = np.array([int(getattr(e, "fail_gen", 0)) for e in examples], dtype=int)

    r, bad_r = _sanitize_retrieval_scores(r)
    if np.any(bad_r):
        fail_ret = fail_ret.copy()
        fail_ret[bad_r] = 1

    valid_se_mask = (se_valid == 1) & np.isfinite(se) & (se >= 0.0) & (se < 1e6 - 1e-6) & (se_ncl != 0)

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
        scale = float(se_scale) if (np.isfinite(se_scale) and se_scale > 0.0) else 1.0

    if ret_lo is None or ret_hi is None:
        _lo = float(np.quantile(r, 0.05)) if r.size else 0.0
        _hi = float(np.quantile(r, 0.95)) if r.size else 1.0
    else:
        _lo, _hi = float(ret_lo), float(ret_hi)
    if not np.isfinite(_lo): _lo = 0.0
    if not np.isfinite(_hi): _hi = 1.0
    if _hi <= _lo + 1e-12:
        _lo, _hi = 0.0, 1.0

    r_norm = np.clip((r - _lo) / (_hi - _lo), 0.0, 1.0)
    risk_ret = 1.0 - r_norm

    risk_se = np.ones_like(se, dtype=float)
    finite_se = np.isfinite(se) & (se >= 0.0)
    risk_se[finite_se] = np.minimum(1.0, se[finite_se] / scale)

    risk_agree = np.zeros_like(risk_se)
    finite_pmax = np.isfinite(pmax)
    if np.any(finite_pmax):
        risk_agree[finite_pmax] = 1.0 - np.clip(pmax[finite_pmax], 0.0, 1.0)

    risk_sup = np.zeros_like(risk_se)
    finite_psup = np.isfinite(psup)
    if np.any(finite_psup):
        risk_sup[finite_psup] = 1.0 - np.clip(psup[finite_psup], 0.0, 1.0)

    se_invalid = ~valid_se_mask
    fail_any = ((fail_ret == 1) | (fail_gen == 1)).astype(int)

    return ScoreComponents(
        risk_ret=risk_ret, risk_se=risk_se, risk_agree=risk_agree, risk_sup=risk_sup,
        fail_ret=fail_ret, fail_gen=fail_gen, fail_any=fail_any,
        se_invalid=se_invalid, ret_lo=_lo, ret_hi=_hi, se_scale=scale,
    )


def _unified_from_components(
    comp: ScoreComponents, *, lambda_ret: float, lambda_se: float, w_agree: float, w_sup: float
) -> np.ndarray:
    risk_gen = np.maximum.reduce([
        lambda_se * comp.risk_se,
        w_agree   * comp.risk_agree,
        w_sup     * comp.risk_sup,
    ])
    return np.maximum(lambda_ret * comp.risk_ret, risk_gen)


def _calibrate_unified_threshold_from_components(
    comp: ScoreComponents,
    *,
    alpha: float,
    lambda_ret: float, lambda_se: float, w_agree: float, w_sup: float,
) -> Tuple[float, int, float, np.ndarray, np.ndarray]:
    """Returns (tau, idx, bound, unified_scores, grid)."""
    unified = _unified_from_components(
        comp, lambda_ret=lambda_ret, lambda_se=lambda_se, w_agree=w_agree, w_sup=w_sup
    )
    grid = _finite_unique_grid(unified, name="unified_scores")
    loss = build_unified_loss_matrix(unified, comp.fail_any, grid)
    idx, bound = get_lhat(loss, alpha=float(alpha), B=1.0, ship_increases_with_threshold=True)
    tau = float(grid[idx])
    if bound > alpha:
        # no threshold meets the risk bound -> tier ships nothing
        tau = float("-inf")
    return tau, int(idx), float(bound), unified, grid

# ---------- weight grid + AUC objective ----------

def _grid() -> List[Dict[str, float]]:
    lr = [0.1, 0.25, 0.5, 1.0, 2.0]
    ls = [0.25, 0.5, 1.0, 2.0]
    wa = [0.0, 0.5, 1.0, 2.0]
    ws = [0.0, 0.5, 1.0, 2.0]
    return [
        dict(lambda_ret=a, lambda_se=b, w_agree=c, w_sup=d)
        for a, b, c, d in itertools.product(lr, ls, wa, ws)
    ]


def _quick_metrics_from_threshold(
    comp_val: ScoreComponents,
    weights: Dict[str, float],
    tau: float,
) -> Tuple[float, float]:
    """One-tier coverage/risk on a held-out set given a (tau, weights) policy.

    SE-invalid entries cannot ship (set unified=inf to enforce abstention).
    """
    unified = _unified_from_components(comp_val, **weights)
    unified = unified.astype(float).copy()
    unified[comp_val.se_invalid] = np.inf
    shipped = unified <= tau
    n = float(unified.size)
    cov = float(shipped.sum()) / n if n else 0.0
    risk = float(((shipped) & (comp_val.fail_any == 1)).sum()) / n if n else 0.0
    return cov, risk


def _auc_for_weights(
    comp_fit: ScoreComponents,
    comp_val: ScoreComponents,
    weights: Dict[str, float],
    inner_alphas: Sequence[float],
) -> float:
    """Sweep CRC thresholds at inner_alphas on comp_fit, evaluate (cov,risk) on comp_val,
    return risk-vs-coverage AUC over the sweep (lower is better).
    Uses a simple trapezoid rule; if cov is non-monotone we sort by cov first.
    """
    points: List[Tuple[float, float]] = []
    unified_fit = _unified_from_components(comp_fit, **weights)
    grid = _finite_unique_grid(unified_fit, name="unified_scores_inner")
    if grid.size == 0:
        return float("inf")
    loss = build_unified_loss_matrix(unified_fit, comp_fit.fail_any, grid)
    for a in inner_alphas:
        idx, bound = get_lhat(loss, alpha=float(a), B=1.0, ship_increases_with_threshold=True)
        tau = float(grid[idx]) if bound <= a else float("-inf")
        cov, risk = _quick_metrics_from_threshold(comp_val, weights, tau)
        points.append((cov, risk))
    if not points:
        return float("inf")
    pts = sorted(set(points))
    if len(pts) < 2:
        return float("inf")
    cov_arr = np.array([p[0] for p in pts])
    risk_arr = np.array([p[1] for p in pts])
    # trapezoid AUC (risk vs coverage); narrower coverage range is fine, we compare same grid across weights
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(risk_arr, cov_arr))


def _select_weights_per_fold(
    cheap_train: Sequence[CheapExample],
    exp_train: Sequence[ExpExample],
    *,
    se_quantile: float,
    fit_frac: float,
    seed: int,
    inner_alphas: Sequence[float],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Pick (cheap_weights, exp_weights) by inner-CV on the train fold."""
    cheap_fit, cheap_val = _inner_split(cheap_train, fit_frac=fit_frac, seed=seed)
    exp_fit,   exp_val   = _inner_split(exp_train,   fit_frac=fit_frac, seed=seed + 100_000)

    cheap_comp_fit = _components(cheap_fit, se_quantile=se_quantile)
    cheap_comp_val = _components(
        cheap_val, se_quantile=se_quantile,
        se_scale=cheap_comp_fit.se_scale,
        ret_lo=cheap_comp_fit.ret_lo, ret_hi=cheap_comp_fit.ret_hi,
    )
    exp_comp_fit = _components(exp_fit, se_quantile=se_quantile)
    exp_comp_val = _components(
        exp_val, se_quantile=se_quantile,
        se_scale=exp_comp_fit.se_scale,
        ret_lo=exp_comp_fit.ret_lo, ret_hi=exp_comp_fit.ret_hi,
    )

    grid = _grid()
    best_cheap = (float("inf"), None)
    best_exp = (float("inf"), None)
    for w in grid:
        a_cheap = _auc_for_weights(cheap_comp_fit, cheap_comp_val, w, inner_alphas)
        if a_cheap < best_cheap[0]:
            best_cheap = (a_cheap, w)
        a_exp = _auc_for_weights(exp_comp_fit, exp_comp_val, w, inner_alphas)
        if a_exp < best_exp[0]:
            best_exp = (a_exp, w)
    assert best_cheap[1] is not None and best_exp[1] is not None
    return best_cheap[1], best_exp[1]


# ---------- build a UnifiedPolicy with chosen weights, calibrated on the full train fold ----------

def _calibrate_unified_with_weights(
    examples: Sequence[CheapExample],
    *,
    alpha: float,
    se_quantile: float,
    weights: Dict[str, float],
) -> UnifiedPolicy:
    comp = _components(examples, se_quantile=se_quantile)
    tau, idx, bound, _unified, grid = _calibrate_unified_threshold_from_components(
        comp, alpha=alpha, **weights
    )
    return UnifiedPolicy(
        alpha=float(alpha),
        lambda_ret=float(weights["lambda_ret"]),
        lambda_se=float(weights["lambda_se"]),
        se_quantile=float(se_quantile),
        se_scale=float(comp.se_scale),
        tau_unified=float(tau),
        grid=grid,
        idx=int(idx),
        bound=float(bound),
        ret_lo=float(comp.ret_lo),
        ret_hi=float(comp.ret_hi),
        w_agree=float(weights["w_agree"]),
        w_sup=float(weights["w_sup"]),
    )


def _weighted_summary(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    total_n = float(sum(float(r["n"]) for r in rows))
    out: Dict[str, float] = {"n": total_n}
    for key in [
        "coverage", "total_shipped_risk", "error_on_shipped",
        "retrieval_shipped_risk", "generation_shipped_risk",
        "tier1_rate", "tier2_rate", "abstain_rate",
    ]:
        vals = np.array([float(r.get(key, np.nan)) for r in rows], dtype=float)
        ns = np.array([float(r["n"]) for r in rows], dtype=float)
        if total_n and np.all(np.isfinite(vals)):
            out[key] = float(np.sum(vals * ns) / total_n)
        else:
            out[key] = float("nan")
    return out


# ---------- main ----------

def main() -> None:
    p = argparse.ArgumentParser(description="B1: per-cell auto-tune of UR-RAG fusion weights.")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--alphas", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40")
    p.add_argument("--inner_alphas", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40")
    p.add_argument("--se_quantile", type=float, default=0.8)
    p.add_argument("--fit_frac", type=float, default=0.5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--feature_set", default="plus")  # for LF baseline
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    inner_alphas = [float(a) for a in args.inner_alphas.split(",") if a.strip()]

    print(f"[autotune-B1] run_dir={args.run_dir}")
    print(f"[autotune-B1] outer alphas={alphas}; inner alphas={inner_alphas}")

    cheap_all = _valid_label_examples(load_cheap_examples(f"{args.run_dir}/cheap_rag_crc.pkl"))
    exp_all = _valid_label_examples(load_exp_examples(f"{args.run_dir}/exp_rag_crc.pkl"))
    cheap_by_id = _by_id(cheap_all)
    exp_by_id = _by_id(exp_all)
    ids = sorted(set(cheap_by_id) & set(exp_by_id))
    if len(ids) < args.folds:
        raise ValueError(f"Need at least {args.folds} matched examples; got {len(ids)}")

    fold_assignments = _fold_ids(ids, folds=args.folds, seed=args.seed)
    seen: set = set()
    for fa in fold_assignments:
        if seen & fa: raise RuntimeError("Folds not disjoint.")
        seen |= fa
    if seen != set(ids): raise RuntimeError("Folds do not partition.")

    chosen_per_fold: List[Dict] = []
    fold_state = []

    # First pass: pick weights per fold (expensive: 320-grid x 2 tiers).
    for fold_idx, val_ids in enumerate(fold_assignments):
        train_ids = set(ids) - val_ids
        cheap_cal = [cheap_by_id[i] for i in ids if i in train_ids]
        exp_cal   = [exp_by_id[i]   for i in ids if i in train_ids]
        cheap_val = [cheap_by_id[i] for i in ids if i in val_ids]
        exp_val   = [exp_by_id[i]   for i in ids if i in val_ids]

        w_cheap, w_exp = _select_weights_per_fold(
            cheap_cal, exp_cal,
            se_quantile=args.se_quantile, fit_frac=args.fit_frac,
            seed=args.seed + fold_idx, inner_alphas=inner_alphas,
        )
        cheap_lf_art = _build_lf_artifact(
            cheap_cal, feature_set=args.feature_set, se_quantile=args.se_quantile,
            fit_frac=args.fit_frac, seed=args.seed + fold_idx,
        )
        exp_lf_art = _build_lf_artifact(
            exp_cal, feature_set=args.feature_set, se_quantile=args.se_quantile,
            fit_frac=args.fit_frac, seed=args.seed + 100_000 + fold_idx,
        )
        chosen_per_fold.append({
            "fold": fold_idx,
            "cheap_weights": w_cheap,
            "exp_weights": w_exp,
        })
        fold_state.append({
            "fold_idx": fold_idx,
            "cheap_cal": cheap_cal, "exp_cal": exp_cal,
            "cheap_val": cheap_val, "exp_val": exp_val,
            "w_cheap": w_cheap, "w_exp": w_exp,
            "cheap_lf_art": cheap_lf_art, "exp_lf_art": exp_lf_art,
        })
        print(f"[autotune-B1] fold {fold_idx} chose: cheap={w_cheap}  exp={w_exp}")

    # Second pass: for each outer alpha, evaluate auto-tuned UR + LF on each fold.
    by_alpha = {}
    for alpha in alphas:
        ur_rows = []; lf_rows = []
        for st in fold_state:
            ur_cheap_pol = _calibrate_unified_with_weights(
                st["cheap_cal"], alpha=alpha,
                se_quantile=args.se_quantile, weights=st["w_cheap"],
            )
            ur_exp_pol = _calibrate_unified_with_weights(
                st["exp_cal"], alpha=alpha,
                se_quantile=args.se_quantile, weights=st["w_exp"],
            )
            ur_metrics = simulate_urrag_two_tier(
                cheap_examples={ex.id: ex for ex in st["cheap_val"]},
                exp_examples={ex.id: ex for ex in st["exp_val"]},
                cheap_policy=ur_cheap_pol, exp_policy=ur_exp_pol,
            )
            ur_metrics["fold"] = float(st["fold_idx"])
            ur_metrics["cheap_bound"] = float(ur_cheap_pol.bound)
            ur_metrics["exp_bound"] = float(ur_exp_pol.bound)
            ur_rows.append(ur_metrics)

            lf_cheap = _lf_policy_from_artifact(st["cheap_lf_art"], alpha=alpha)
            lf_exp = _lf_policy_from_artifact(st["exp_lf_art"], alpha=alpha)
            lf_metrics = simulate_learned_two_tier(
                st["cheap_val"], st["exp_val"], lf_cheap, lf_exp
            )
            lf_metrics["fold"] = float(st["fold_idx"])
            lf_metrics["cheap_bound"] = float(lf_cheap.bound)
            lf_metrics["exp_bound"] = float(lf_exp.bound)
            lf_rows.append(lf_metrics)

        by_alpha[f"{alpha:.4f}"] = {
            "alpha": alpha,
            "ur_rag_autotune": {"fold_metrics": ur_rows, "summary": _weighted_summary(ur_rows)},
            "learned_fusion":  {"fold_metrics": lf_rows, "summary": _weighted_summary(lf_rows)},
        }
        ur_s = by_alpha[f"{alpha:.4f}"]["ur_rag_autotune"]["summary"]
        lf_s = by_alpha[f"{alpha:.4f}"]["learned_fusion"]["summary"]
        print(f"[autotune-B1] alpha={alpha:.3f}  UR-AT cov={ur_s['coverage']:.4f} risk={ur_s['total_shipped_risk']:.4f}  "
              f"LF cov={lf_s['coverage']:.4f} risk={lf_s['total_shipped_risk']:.4f}")

    out = {
        "method": "crossfit_urrag_autotune_B1",
        "run_dir": args.run_dir,
        "se_quantile": args.se_quantile,
        "fit_frac": args.fit_frac,
        "folds": args.folds,
        "seed": args.seed,
        "feature_set": args.feature_set,
        "alphas": alphas,
        "inner_alphas": inner_alphas,
        "n_matched": len(ids),
        "chosen_weights_per_fold": chosen_per_fold,
        "by_alpha": by_alpha,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[autotune-B1] wrote {args.out_json}")


if __name__ == "__main__":
    main()
