"""Token cost of the two-tier cascade for the 13 paper cells (U0, alpha = 0.20).

Cost is counted per question from the logged token counts:

    cascade   = tier1_tokens + tier2_tokens   if Tier-1 does not ship the answer
              = tier1_tokens                  otherwise
    reference = tier1_tokens + tier2_tokens   (both tiers run on every question)

Tier-2 is charged every time it runs, also when the query ends in abstention.
The Tier-1 decision is the cross-fit one (K = 5, same folds and settings as
scripts/offline/posthoc/crossfit_lf_vs_urrag_alpha_sweep.py).

Only cells with token counts logged in both tiers are reported. We DO NOT report
wall-clock latency, NLI compute, or GPU hours: those are not logged.

Run from repo root:
    python -m scripts.audit.token_cost_diag --out_csv results/tables/token_cost_alpha020.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.offline.eval_policy import _policy_passes
from scripts.offline.posthoc.crossfit_lf_vs_urrag_alpha_sweep import _fold_ids
from scripts.offline.posthoc.learned_fusion_baseline import _valid_label_examples
from ur_rag.data import load_cheap_examples, load_exp_examples
from ur_rag.offline import calibrate_unified_thresholds

ALPHA = 0.20
DATASET_NAMES = {"triviaqa": "TriviaQA", "squad": "SQuAD", "hotpotqa": "HotpotQA", "nqopen": "NQ-open"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="configs/paper_cells.json")
    p.add_argument("--out_csv", default="results/tables/token_cost_alpha020.csv")
    args = p.parse_args()

    with open(args.cells) as f:
        cells = json.load(f)["cells"]

    rows = []
    for cell, info in cells.items():
        run_dir = info["run_dir"]
        cheap = {ex.id: ex for ex in _valid_label_examples(load_cheap_examples(f"{run_dir}/cheap_rag_crc.pkl"))}
        exp = {ex.id: ex for ex in _valid_label_examples(load_exp_examples(f"{run_dir}/exp_rag_crc.pkl"))}
        ids = sorted(set(cheap) & set(exp))

        tier1_tokens = np.array([cheap[i].llm_total_tokens for i in ids], dtype=float)
        tier2_tokens = np.array([exp[i].llm_total_tokens for i in ids], dtype=float)
        if not (np.all(tier1_tokens > 0) and np.all(tier2_tokens > 0)):
            print(f"[token_cost] skip {cell}: token counts were not logged for both tiers")
            continue

        # Tier-1 decision of every question, taken from the fold where it is held out
        tier1_ships = {}
        for val_ids in _fold_ids(ids, folds=5, seed=0):
            train = [cheap[i] for i in ids if i not in val_ids]
            policy = calibrate_unified_thresholds(
                train, alpha=ALPHA, lambda_ret=1.0, lambda_se=1.0, se_quantile=0.8, w_agree=1.0, w_sup=1.0
            )
            for i in val_ids:
                tier1_ships[i] = _policy_passes(cheap[i], policy)
        tier2_runs = np.array([not tier1_ships[i] for i in ids])

        cascade_tokens = tier1_tokens + tier2_runs * tier2_tokens
        both_tiers_tokens = tier1_tokens + tier2_tokens

        dataset, model, retriever = cell.split("_")
        rows.append({
            "dataset": DATASET_NAMES[dataset],
            "config": model.upper() + ("+R1" if retriever == "bm25" else "+R2"),
            "family": info["family"],
            "tier1": "API" if model == "m2" else "local HF",
            "n": len(ids),
            "tier1_tokens": tier1_tokens.mean(),
            "tier2_tokens": tier2_tokens.mean(),
            "tier2_executed_pct": 100 * tier2_runs.mean(),
            "cascade_tokens": cascade_tokens.mean(),
            "both_tiers_tokens": both_tiers_tokens.mean(),
            "ratio_pct": 100 * cascade_tokens.sum() / both_tiers_tokens.sum(),
        })

    table = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    print("\nTokens per question at alpha = 0.20 (U0); ratio = cascade / both tiers")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    groups = [
        ("single-hop", table["family"] == "single"),
        ("multi-hop", table["family"] == "multi"),
        ("all cells", table["family"].notna()),
        ("API->API only", table["tier1"] == "API"),
    ]
    print("\nMean over cells")
    for name, mask in groups:
        sub = table[mask]
        print(f"  {name:<14} ({len(sub)}): tier1 {sub['tier1_tokens'].mean():.0f}  tier2 {sub['tier2_tokens'].mean():.0f}  "
              f"tier2 executed {sub['tier2_executed_pct'].mean():.1f}%  cascade {sub['cascade_tokens'].mean():.0f}  "
              f"both tiers {sub['both_tiers_tokens'].mean():.0f}  ratio {sub['ratio_pct'].mean():.1f}% "
              f"(min {sub['ratio_pct'].min():.1f}, max {sub['ratio_pct'].max():.1f})")

if __name__ == "__main__":
    main()
