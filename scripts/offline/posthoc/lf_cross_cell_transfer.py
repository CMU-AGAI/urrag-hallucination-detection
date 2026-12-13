"""LF cross-cell transfer (leave one cell out).

Same question as B2 for UR-RAG, but for the learned-fusion baseline: if LF cannot be
refitted on the target cell, how well does it transfer?

For each held-out cell the logistic model and its shipping threshold are fitted on the
pooled questions of the source cells (half for the model, half for the threshold):
    global : all other cells
    wd     : the other cells of the same family (single-hop / multi-hop)
The held-out cell gives no calibration data and is evaluated on all its matched questions.

Writes <out_dir>/lf_transfer_<scope>_<cell>.json.

Run from the repo root:
    python -m scripts.offline.posthoc.lf_cross_cell_transfer --out_dir results/crossfit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.offline.posthoc.crossfit_lf_vs_urrag_alpha_sweep import (
    _build_lf_artifact,
    _lf_policy_from_artifact,
)
from scripts.offline.posthoc.learned_fusion_baseline import (
    _simulate_two_tier,
    _valid_label_examples,
)
from ur_rag.data import load_cheap_examples, load_exp_examples


def load_cell(run_dir):
    """Cheap and expensive examples of one run, restricted to ids present in both tiers."""
    cheap = {ex.id: ex for ex in _valid_label_examples(load_cheap_examples(f"{run_dir}/cheap_rag_crc.pkl"))}
    exp = {ex.id: ex for ex in _valid_label_examples(load_exp_examples(f"{run_dir}/exp_rag_crc.pkl"))}
    ids = sorted(set(cheap) & set(exp))
    return [cheap[i] for i in ids], [exp[i] for i in ids]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="configs/paper_cells.json")
    p.add_argument("--alphas", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40")
    p.add_argument("--feature_set", default="plus")
    p.add_argument("--se_quantile", type=float, default=0.8)
    p.add_argument("--fit_frac", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="results/crossfit")
    args = p.parse_args()

    with open(args.cells) as f:
        cells = json.load(f)["cells"]
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    for cell, info in cells.items():
        data[cell] = load_cell(info["run_dir"])
        print(f"[lf_transfer] loaded {cell}: n={len(data[cell][0])}")

    for held_cell, info in cells.items():
        for scope in ("global", "wd"):
            sources = [c for c in cells if c != held_cell]
            if scope == "wd":
                sources = [c for c in sources if cells[c]["family"] == info["family"]]
            if not sources:
                continue

            pooled_cheap = []
            pooled_exp = []
            for c in sources:
                pooled_cheap.extend(data[c][0])
                pooled_exp.extend(data[c][1])

            cheap_art = _build_lf_artifact(
                pooled_cheap, feature_set=args.feature_set, se_quantile=args.se_quantile,
                fit_frac=args.fit_frac, seed=args.seed,
            )
            exp_art = _build_lf_artifact(
                pooled_exp, feature_set=args.feature_set, se_quantile=args.se_quantile,
                fit_frac=args.fit_frac, seed=args.seed + 100_000,
            )

            cheap_val, exp_val = data[held_cell]
            by_alpha = {}
            for alpha in alphas:
                cheap_pol = _lf_policy_from_artifact(cheap_art, alpha=alpha)
                exp_pol = _lf_policy_from_artifact(exp_art, alpha=alpha)
                metrics = _simulate_two_tier(cheap_val, exp_val, cheap_pol, exp_pol)
                metrics["cheap_tau"] = float(cheap_pol.tau)
                metrics["exp_tau"] = float(exp_pol.tau)
                metrics["cheap_bound"] = float(cheap_pol.bound)
                metrics["exp_bound"] = float(exp_pol.bound)
                by_alpha[f"{alpha:.4f}"] = {"alpha": alpha, "lf_transfer": {"summary": metrics}}

            out = {
                "method": f"lf_transfer_{scope}",
                "held_cell": held_cell,
                "scope": scope,
                "source_cells": sources,
                "n_pooled": len(pooled_cheap),
                "n_matched": len(cheap_val),
                "alphas": alphas,
                "feature_set": args.feature_set,
                "by_alpha": by_alpha,
            }
            out_path = out_dir / f"lf_transfer_{scope}_{held_cell}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
            print(f"[lf_transfer] wrote {out_path}")


if __name__ == "__main__":
    main()
