#!/usr/bin/env python
# scripts/offline/retrieval_metrics.py
"""
Compute retrieval-quality metrics from a CRC-ready pickle.

We use:
  * retrieval_score  (higher is better)
  * fail_ret         (1 if gold NOT in retrieved docs; 0 otherwise)

Metrics:
  * recall_at_k      = 1 - mean(fail_ret)
  * ROC curve + AUC  treating retrieval_score as a classifier for "good retrieval".
"""

from __future__ import annotations

import argparse
from typing import Tuple
import matplotlib.pyplot as plt
import numpy as np

from ur_rag.data import load_cheap_examples, load_exp_examples
from ur_rag.metrics import compute_risk_coverage_curve

def compute_recall_at_k(fail_ret: np.ndarray) -> float:
    # Here fail_ret is defined relative to the fixed K used during data collection.
    return float(1.0 - fail_ret.mean())


def compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute ROC curve and AUC.

    labels: 1 = good retrieval (fail_ret == 0)
            0 = bad retrieval  (fail_ret == 1)
    """
    # Sort by score descending
    order = np.argsort(-scores)
    scores_sorted = scores[order]
    labels_sorted = labels[order]

    # Total positives/negatives
    P = labels_sorted.sum()
    N = len(labels_sorted) - P
    if P == 0 or N == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    # Cumulative true positives / false positives
    tps = np.cumsum(labels_sorted)
    fps = np.cumsum(1 - labels_sorted)

    # TPR and FPR at each threshold
    tpr = tps / P
    fpr = fps / N

    # Add (0,0) at the beginning
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])

    # NumPy 2 removed np.trapz in favor of np.trapezoid.
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    auc = float(trapz(tpr, fpr))
    return fpr, tpr, auc


def analyze(path: str, tier_name: str, plot_prefix: str | None) -> None:

    if tier_name == "cheap":
        examples = load_cheap_examples(path)
    else:
        examples = load_exp_examples(path)

    scores = np.array([ex.retrieval_score for ex in examples], dtype=float)
    fail_ret = np.array([ex.fail_ret for ex in examples], dtype=float)
    labels = 1.0 - fail_ret  # 1 = good retrieval, 0 = bad

    recall_at_k = compute_recall_at_k(fail_ret)
    fpr, tpr, auc = compute_roc_auc(scores, labels)

    # --- Retrieval-only risk–coverage curve + AURC (answer-level failures) ---
    is_wrong = np.array([1 - ex.is_correct for ex in examples], dtype=int)

    curve = compute_risk_coverage_curve(
        scores=scores,
        fails=is_wrong,
        low_is_good=False,   # higher retrieval_score = better
    )

    print(f"[retrieval_metrics] tier={tier_name} AURC={curve.aurc:.4f}")
    print("  [Retrieval-only] first 10 risk–coverage points:")
    for c, r in zip(curve.coverage[:10], curve.risk[:10]):
        print(f"    coverage={c:.3f}, risk={r:.3f}")


    print(f"[retrieval_metrics] tier={tier_name} n={len(examples)}")
    print(f"  recall_at_k = {recall_at_k:.3f}")
    print(f"  ROC AUC     = {auc:.3f}")
    print("  Example ROC points (first 10):")
    for i in range(min(10, len(fpr))):
        print(f"    FPR={fpr[i]:.3f}, TPR={tpr[i]:.3f}")

    # --- Plot retrieval-only risk–coverage curve if requested ---
    if plot_prefix is not None:
        import os

        os.makedirs(os.path.dirname(plot_prefix), exist_ok=True)
        out_path = f"{plot_prefix}_ret_{tier_name}.png"

        plt.figure(figsize=(6, 5))
        plt.plot(curve.coverage, curve.risk)
        plt.xlabel("Coverage")
        plt.ylabel("Risk (P(error | shipped))")
        plt.title(f"Retrieval-only Risk–Coverage ({tier_name})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

        print(f"[retrieval_metrics] Saved retrieval-only risk–coverage plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cheap_pkl", help="CRC-ready cheap-tier pickle")
    parser.add_argument("--exp_pkl", help="CRC-ready exp-tier pickle")
    parser.add_argument(
        "--plot_prefix",
        type=str,
        default=None,
        help="If set, save retrieval risk–coverage PNGs using this path prefix.",
    )
    args = parser.parse_args()


    if not args.cheap_pkl and not args.exp_pkl:
        raise SystemExit("Provide at least one of --cheap_pkl or --exp_pkl")

    if args.cheap_pkl:
        analyze(args.cheap_pkl, "cheap", args.plot_prefix)
    if args.exp_pkl:
        analyze(args.exp_pkl, "exp", args.plot_prefix)



if __name__ == "__main__":  # pragma: no cover
    main()
