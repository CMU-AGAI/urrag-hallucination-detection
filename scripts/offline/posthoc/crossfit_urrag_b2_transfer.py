"""B2: Cross-cell weight transfer.

For each held-out cell:
  - Read B1's chosen weights from each of the OTHER cells (5 folds x 2 tiers each).
  - Aggregate via per-component median across all (other_cell, fold, tier) picks.
    Median is robust to fold-level jitter and provides a single transferable
    weight vector per tier.
  - Apply this transferred weight vector to the held-out cell using the existing
    cross-fit alpha sweep machinery (same data partitioning as B1).

Output JSON per held-out cell: {alpha -> {ur_rag_transfer, learned_fusion}, transferred_weights}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from scripts.offline.eval_policy import simulate_two_tier as simulate_urrag_two_tier
from scripts.offline.posthoc.crossfit_lf_vs_urrag_alpha_sweep import (
    _build_lf_artifact,
    _lf_policy_from_artifact,
)
from scripts.offline.posthoc.crossfit_urrag_autotune import (
    _by_id,
    _calibrate_unified_with_weights,
    _fold_ids,
)
from scripts.offline.posthoc.learned_fusion_baseline import (
    _simulate_two_tier as simulate_learned_two_tier,
    _valid_label_examples,
)
from ur_rag.data import load_cheap_examples, load_exp_examples


def _aggregate_weights_median(folds: Sequence[Dict], tier: str) -> Dict[str, float]:
    """Per-component median across all folds (and across cells if mixed)."""
    keys = ["lambda_ret", "lambda_se", "w_agree", "w_sup"]
    arr = {k: [] for k in keys}
    for f in folds:
        w = f[f"{tier}_weights"]
        for k in keys:
            arr[k].append(float(w[k]))
    return {k: float(np.median(arr[k])) for k in keys}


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


def main() -> None:
    p = argparse.ArgumentParser(description="B2: cross-cell weight transfer.")
    p.add_argument("--run_dir", required=True, help="Held-out cell's run_dir")
    p.add_argument("--other_b1_jsons", required=True,
                   help="Comma-separated paths to OTHER cells' B1 autotune JSONs")
    p.add_argument("--alphas", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40")
    p.add_argument("--se_quantile", type=float, default=0.8)
    p.add_argument("--fit_frac", type=float, default=0.5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--feature_set", default="plus")
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    other_paths = [s for s in args.other_b1_jsons.split(",") if s.strip()]
    if len(other_paths) < 1:
        raise ValueError("Need at least one other-cell B1 json for transfer.")

    # Aggregate transferred weights from the union of other cells' chosen folds.
    pooled_folds: List[Dict] = []
    for op in other_paths:
        d = json.loads(Path(op).read_text())
        pooled_folds.extend(d["chosen_weights_per_fold"])
    cheap_w = _aggregate_weights_median(pooled_folds, "cheap")
    exp_w   = _aggregate_weights_median(pooled_folds, "exp")
    print(f"[B2] transferred weights from {len(other_paths)} other cells "
          f"({len(pooled_folds)} fold-tier samples each)")
    print(f"[B2]   cheap weights = {cheap_w}")
    print(f"[B2]   exp weights   = {exp_w}")

    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]

    cheap_all = _valid_label_examples(load_cheap_examples(f"{args.run_dir}/cheap_rag_crc.pkl"))
    exp_all   = _valid_label_examples(load_exp_examples(f"{args.run_dir}/exp_rag_crc.pkl"))
    cheap_by_id = _by_id(cheap_all)
    exp_by_id   = _by_id(exp_all)
    ids = sorted(set(cheap_by_id) & set(exp_by_id))
    if len(ids) < args.folds:
        raise ValueError(f"Need at least {args.folds} matched examples; got {len(ids)}")

    fold_assignments = _fold_ids(ids, folds=args.folds, seed=args.seed)

    # Build LF artifacts per fold (same as B1 / sweep) so the LF curve is comparable.
    fold_state = []
    for fold_idx, val_ids in enumerate(fold_assignments):
        train_ids = set(ids) - val_ids
        cheap_cal = [cheap_by_id[i] for i in ids if i in train_ids]
        exp_cal   = [exp_by_id[i]   for i in ids if i in train_ids]
        cheap_val = [cheap_by_id[i] for i in ids if i in val_ids]
        exp_val   = [exp_by_id[i]   for i in ids if i in val_ids]
        cheap_lf_art = _build_lf_artifact(
            cheap_cal, feature_set=args.feature_set, se_quantile=args.se_quantile,
            fit_frac=args.fit_frac, seed=args.seed + fold_idx,
        )
        exp_lf_art = _build_lf_artifact(
            exp_cal, feature_set=args.feature_set, se_quantile=args.se_quantile,
            fit_frac=args.fit_frac, seed=args.seed + 100_000 + fold_idx,
        )
        fold_state.append({
            "fold_idx": fold_idx,
            "cheap_cal": cheap_cal, "exp_cal": exp_cal,
            "cheap_val": cheap_val, "exp_val": exp_val,
            "cheap_lf_art": cheap_lf_art, "exp_lf_art": exp_lf_art,
        })

    by_alpha = {}
    for alpha in alphas:
        ur_rows = []; lf_rows = []
        for st in fold_state:
            # Calibrate UR-RAG with TRANSFERRED weights on this fold's train data.
            ur_cheap_pol = _calibrate_unified_with_weights(
                st["cheap_cal"], alpha=alpha,
                se_quantile=args.se_quantile, weights=cheap_w,
            )
            ur_exp_pol = _calibrate_unified_with_weights(
                st["exp_cal"], alpha=alpha,
                se_quantile=args.se_quantile, weights=exp_w,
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
            "ur_rag_transfer": {"fold_metrics": ur_rows, "summary": _weighted_summary(ur_rows)},
            "learned_fusion":  {"fold_metrics": lf_rows, "summary": _weighted_summary(lf_rows)},
        }
        ur_s = by_alpha[f"{alpha:.4f}"]["ur_rag_transfer"]["summary"]
        lf_s = by_alpha[f"{alpha:.4f}"]["learned_fusion"]["summary"]
        print(f"[B2] alpha={alpha:.3f}  UR-T cov={ur_s['coverage']:.4f} risk={ur_s['total_shipped_risk']:.4f}  "
              f"LF cov={lf_s['coverage']:.4f} risk={lf_s['total_shipped_risk']:.4f}")

    out = {
        "method": "crossfit_urrag_B2_cross_cell_transfer",
        "run_dir": args.run_dir,
        "other_b1_jsons": other_paths,
        "transferred_cheap_weights": cheap_w,
        "transferred_exp_weights": exp_w,
        "alphas": alphas,
        "n_matched": len(ids),
        "by_alpha": by_alpha,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[B2] wrote {args.out_json}")


if __name__ == "__main__":
    main()
