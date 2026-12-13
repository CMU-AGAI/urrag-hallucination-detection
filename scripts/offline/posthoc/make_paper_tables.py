"""Build the cross-fit tables of the paper from the JSON files written by run_crossfit_cells.py.

Tables (printed and saved as CSV in --out_dir):
    auc_13cells.csv           risk-coverage AUC per cell for U0, B1, B2-global, B2-wd and LF
    auc_gap_bootstrap.csv     mean / median / 95% bootstrap CI of the AUC gap to LF
    matched_coverage.csv      shipped risk at coverage 0.70 / 0.80 / 0.90
    lf_transfer_auc.csv       LF fitted on other cells vs LF fitted on the cell vs B2-wd
    validity.csv              held-out shipped risk against the target alpha
    fallback_counts.csv       calibrations where no threshold met the target (tier ships nothing)
    routing_alpha020.csv      where queries end up at alpha = 0.20 and how often Tier-2 runs
    channel_attribution.csv   which channel sets the unified score

All curves that are compared in one row are integrated over the same coverage range.

Run from the repo root:
    python -m scripts.offline.posthoc.make_paper_tables --crossfit_dir results/crossfit --out_dir results/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
METHODS = ["U0", "B1", "B2g", "B2wd", "LF"]
FAMILIES = [("single-hop", "single"), ("multi-hop", "multi"), ("all", None)]
DATASET_NAMES = {"triviaqa": "TriviaQA", "squad": "SQuAD", "hotpotqa": "HotpotQA", "nqopen": "NQ-open"}

# method -> (file prefix, key inside by_alpha)
SOURCES = {
    "U0": ("uvar_U0", "ur_rag"),
    "B1": ("autotune_B1", "ur_rag_autotune"),
    "B2g": ("transfer_B2_global", "ur_rag_transfer"),
    "B2wd": ("transfer_B2_wd", "ur_rag_transfer"),
    "LF": ("uvar_U0", "learned_fusion"),
    "LFgT": ("lf_transfer_global", "lf_transfer"),
    "LFwdT": ("lf_transfer_wd", "lf_transfer"),
}


def cell_label(cell):
    """triviaqa_m1_dpr -> ("TriviaQA", "M1+R2").  R1 = BM25, R2 = DPR."""
    dataset, model, retriever = cell.split("_")
    return DATASET_NAMES[dataset], model.upper() + ("+R1" if retriever == "bm25" else "+R2")


def load_cell(crossfit_dir, cell):
    """results[method][alpha] = {"summary": pooled metrics, "folds": per-fold metrics}"""
    results = {}
    for method, (prefix, key) in SOURCES.items():
        with open(crossfit_dir / f"{prefix}_{cell}.json") as f:
            by_alpha = json.load(f)["by_alpha"]
        results[method] = {}
        for alpha in ALPHAS:
            entry = by_alpha[f"{alpha:.4f}"][key]
            # the LF transfer files have one evaluation per cell and no folds
            folds = entry.get("fold_metrics", [entry["summary"]])
            results[method][alpha] = {"summary": entry["summary"], "folds": folds}
    return results


def curve(results, method):
    cov = np.array([results[method][a]["summary"]["coverage"] for a in ALPHAS])
    risk = np.array([results[method][a]["summary"]["total_shipped_risk"] for a in ALPHAS])
    order = np.argsort(cov)
    return cov[order], risk[order]


def auc_on_common_range(results, methods):
    """AUC (in pp) of each risk-coverage curve over the coverage range reached by all of them."""
    curves = {m: curve(results, m) for m in methods}
    lo = max(cov.min() for cov, risk in curves.values())
    hi = min(cov.max() for cov, risk in curves.values())
    grid = np.linspace(lo, hi, 50)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    auc = {m: 100.0 * float(trapezoid(np.interp(grid, cov, risk), grid)) for m, (cov, risk) in curves.items()}
    return lo, hi, auc


def bootstrap_ci(values, rng, n_boot=10000):
    values = np.asarray(values, dtype=float)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = values[rng.integers(0, len(values), len(values))].mean()
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.empty(len(pvalues))
    running_max = 0.0
    for rank, i in enumerate(np.argsort(pvalues)):
        running_max = max(running_max, (len(pvalues) - rank) * pvalues[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def show(title, df, out_path):
    df.to_csv(out_path, index=False)
    print("\n" + title)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="configs/paper_cells.json")
    p.add_argument("--crossfit_dir", default="results/crossfit")
    p.add_argument("--out_dir", default="results/tables")
    args = p.parse_args()

    with open(args.cells) as f:
        cells = json.load(f)["cells"]
    crossfit_dir = Path(args.crossfit_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    family = {cell: info["family"] for cell, info in cells.items()}
    results = {cell: load_cell(crossfit_dir, cell) for cell in cells}

    # ---- AUC per cell (five curves on one coverage range) ----
    rows = []
    for cell in cells:
        dataset, config = cell_label(cell)
        lo, hi, auc = auc_on_common_range(results[cell], METHODS)
        row = {"dataset": dataset, "config": config, "family": family[cell], "cov_lo": lo, "cov_hi": hi}
        row.update(auc)
        for m in ["B1", "B2g", "B2wd"]:
            row[f"{m}-LF"] = auc[m] - auc["LF"]
        row["B1-U0"] = auc["B1"] - auc["U0"]
        rows.append(row)
    auc_table = pd.DataFrame(rows)
    show("Risk-coverage AUC (pp, lower is better)", auc_table, out_dir / "auc_13cells.csv")
    print(f"B2-wd below B2-global on {(auc_table['B2wd'] < auc_table['B2g']).sum()}/{len(auc_table)} cells, "
          f"U0 below B1 on {(auc_table['U0'] < auc_table['B1']).sum()}/{len(auc_table)}")

    # ---- gap to LF: mean, median, range, bootstrap CI over cells ----
    rows = []
    for gap in ["B2wd-LF", "B1-LF", "B2g-LF"]:
        # one generator per gap, used for all cells, then single-hop, then multi-hop
        rng = np.random.default_rng(0)
        for name, fam in [("all", None), ("single-hop", "single"), ("multi-hop", "multi")]:
            values = auc_table[gap] if fam is None else auc_table.loc[auc_table["family"] == fam, gap]
            ci_low, ci_high = bootstrap_ci(values, rng)
            rows.append({"gap": gap, "cells": name, "n": len(values), "mean": values.mean(), "median": values.median(),
                         "min": values.min(), "max": values.max(), "ci_low": ci_low, "ci_high": ci_high})
    show("AUC gap to LF (pp, positive = UR-RAG above LF), 95% bootstrap CI over cells",
         pd.DataFrame(rows), out_dir / "auc_gap_bootstrap.csv")

    # ---- shipped risk at matched coverage ----
    rows = []
    for cell in cells:
        dataset, config = cell_label(cell)
        for target in [0.70, 0.80, 0.90]:
            row = {"dataset": dataset, "config": config, "family": family[cell], "coverage": target}
            for m in METHODS:
                cov, risk = curve(results[cell], m)
                # empty when the curve does not reach this coverage
                row[m] = 100.0 * np.interp(target, cov, risk) if cov.min() <= target <= cov.max() else np.nan
            row["B2wd-LF"] = row["B2wd"] - row["LF"]
            rows.append(row)
    show("Shipped risk (pp) at matched coverage", pd.DataFrame(rows), out_dir / "matched_coverage.csv")

    # ---- LF transfer (four curves on one coverage range) ----
    rows = []
    for cell in cells:
        dataset, config = cell_label(cell)
        lo, hi, auc = auc_on_common_range(results[cell], ["LF", "LFgT", "LFwdT", "B2wd"])
        rows.append({"dataset": dataset, "config": config, "family": family[cell], "cov_lo": lo, "cov_hi": hi,
                     "LF": auc["LF"], "LFgT": auc["LFgT"], "LFwdT": auc["LFwdT"], "B2wd": auc["B2wd"],
                     "LFgT-LF": auc["LFgT"] - auc["LF"], "LFwdT-LF": auc["LFwdT"] - auc["LF"],
                     "B2wd-LFwdT": auc["B2wd"] - auc["LFwdT"]})
    lf_table = pd.DataFrame(rows)
    show("LF cross-cell transfer, AUC (pp)", lf_table, out_dir / "lf_transfer_auc.csv")
    for name, fam in FAMILIES:
        sub = lf_table if fam is None else lf_table[lf_table["family"] == fam]
        print(f"  {name:<10} mean LFgT-LF {sub['LFgT-LF'].mean():+.2f}  LFwdT-LF {sub['LFwdT-LF'].mean():+.2f}  "
              f"B2wd-LFwdT {sub['B2wd-LFwdT'].mean():+.2f}")

    # ---- validity: held-out shipped risk against alpha ----
    # one point per (method, cell, alpha): mean over the folds of the cascade shipped risk
    rows = []
    for method in METHODS:
        for cell in cells:
            for alpha in ALPHAS:
                point = results[cell][method][alpha]
                n = int(point["summary"]["n"])
                rows.append({
                    "method": method, "cell": cell, "alpha": alpha, "n": n,
                    "fold_mean_risk": np.mean([fold["total_shipped_risk"] for fold in point["folds"]]),
                    "n_wrong_shipped": int(round(point["summary"]["total_shipped_risk"] * n)),
                    "certified": all(fold["cheap_bound"] <= alpha and fold["exp_bound"] <= alpha for fold in point["folds"]),
                })
    points = pd.DataFrame(rows)
    points["above"] = points["fold_mean_risk"] > points["alpha"]

    rows = []
    for alpha in ALPHAS:
        row = {"alpha": alpha}
        for method in ["B2wd", "U0", "LF"]:
            sub = points[(points["method"] == method) & (points["alpha"] == alpha)]
            row[f"{method}_mean"] = 100 * sub["fold_mean_risk"].mean()
            row[f"{method}_cells_above"] = int(sub["above"].sum())
            row[f"{method}_max"] = 100 * sub["fold_mean_risk"].max()
        rows.append(row)
    show("Held-out shipped risk (pp) vs target alpha", pd.DataFrame(rows), out_dir / "validity.csv")

    # exact binomial test of "risk <= alpha" on the pooled held-out questions, certified targets only
    for method in METHODS:
        sub = points[points["method"] == method]
        tested = sub[sub["certified"]]
        pvalues = binom.sf(tested["n_wrong_shipped"] - 1, tested["n"], tested["alpha"])
        above = tested["above"].to_numpy()
        worst = (sub["fold_mean_risk"] - sub["alpha"]).max()
        print(f"  {method:<5} above target in {int(sub['above'].sum())}/{len(sub)} (cell, alpha) pairs, "
              f"worst excess {100 * worst:+.2f} pp; of the {len(tested)} certified pairs "
              f"{int((above & (pvalues < 0.05)).sum())} are significant at 0.05 and "
              f"{int((above & (holm_adjust(pvalues) < 0.05)).sum())} after Holm correction")

    # ---- how often calibration found no threshold that meets alpha ----
    rows = []
    for method in SOURCES:
        for alpha in ALPHAS:
            bounds = []
            for cell in cells:
                for fold in results[cell][method][alpha]["folds"]:
                    bounds += [fold["cheap_bound"], fold["exp_bound"]]
            rows.append({"method": method, "alpha": alpha, "tier_calibrations": len(bounds),
                         "no_certified_threshold": int(sum(b > alpha for b in bounds))})
    fallback = pd.DataFrame(rows)
    fallback.to_csv(out_dir / "fallback_counts.csv", index=False)
    print("\nTier calibrations without a certified threshold (these tiers ship nothing)")
    counts = fallback.pivot(index="method", columns="alpha", values="no_certified_threshold").loc[list(SOURCES)]
    counts["out_of"] = fallback.groupby("method")["tier_calibrations"].first()
    print(counts.to_string())

    # ---- routing at alpha = 0.20 (U0) ----
    rows = []
    for cell in cells:
        dataset, config = cell_label(cell)
        s = results[cell]["U0"][0.20]["summary"]
        # Tier-2 runs on every query Tier-1 does not ship, also when it ends in abstention
        tier2_executed = s["tier2_rate"] + s["abstain_rate"]
        rows.append({"dataset": dataset, "config": config, "family": family[cell],
                     "cheap_ship": 100 * s["tier1_rate"], "tier2_ship": 100 * s["tier2_rate"],
                     "abstain": 100 * s["abstain_rate"], "coverage": 100 * s["coverage"],
                     "tier2_executed": 100 * tier2_executed, "avg_calls": 1.0 + tier2_executed})
    routing = pd.DataFrame(rows)
    show("Routing at alpha = 0.20, U0 (% of queries)", routing, out_dir / "routing_alpha020.csv")
    for name, fam in FAMILIES:
        sub = routing if fam is None else routing[routing["family"] == fam]
        print(f"  {name:<10} mean: cheap {sub['cheap_ship'].mean():.1f}  tier2 ship {sub['tier2_ship'].mean():.1f}  "
              f"abstain {sub['abstain'].mean():.1f}  tier2 executed {sub['tier2_executed'].mean():.1f}  "
              f"avg calls {sub['avg_calls'].mean():.3f}")

    # ---- channel attribution (U0 weights) ----
    rows = []
    for cell in cells:
        dataset, config = cell_label(cell)
        with open(crossfit_dir / f"channel_trigger_audit_{cell}.json") as f:
            audit = json.load(f)
        row = {"dataset": dataset, "config": config, "family": family[cell]}
        for tier in ["cheap", "exp"]:
            for channel in ["ret", "se", "agree", "sup"]:
                row[f"{tier}_{channel}"] = 100 * audit[tier]["trigger_fraction"][channel]
        rows.append(row)
    channels = pd.DataFrame(rows)
    show("Channel that sets the unified score (% of questions)", channels, out_dir / "channel_attribution.csv")
    for name, fam in FAMILIES:
        sub = channels if fam is None else channels[channels["family"] == fam]
        print(f"  {name:<10} mean: " + "  ".join(f"{c} {sub[c].mean():.1f}" for c in channels.columns[3:]))


if __name__ == "__main__":
    main()
