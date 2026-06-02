#!/usr/bin/env python
# scripts/offline/eval_se_gating_no_crc.py
from __future__ import annotations

import argparse
from typing import List
import matplotlib.pyplot as plt
import numpy as np
import hashlib
from ur_rag.data import load_cheap_examples, load_exp_examples
from ur_rag.metrics import compute_risk_coverage_curve

def compute_metrics_for_threshold(
    se: np.ndarray,
    is_wrong: np.ndarray,
    fail_ret: np.ndarray,
    fail_gen: np.ndarray,
    tau_se: float,
) -> dict:
    """
    Ship if se <= tau_se.
    """
    shipped = se <= tau_se

    n = len(se)
    if n == 0:
        return {}

    coverage = shipped.mean()

    if coverage == 0.0:
        # No answers shipped at this threshold.
        return {
            "tau_se": float(tau_se),
            "coverage": 0.0,
            "total_shipped_risk": 0.0,
            "error_on_shipped": 0.0,
            "retrieval_shipped_risk": 0.0,
            "generation_shipped_risk": 0.0,
        }

    # total_shipped_risk = P(error AND ship)
    total_shipped_risk = np.logical_and(is_wrong == 1, shipped).mean()

    # error_on_shipped = P(error | ship)
    error_on_shipped = total_shipped_risk / coverage

    retrieval_shipped_risk = np.logical_and(fail_ret == 1, shipped).mean()
    generation_shipped_risk = np.logical_and(fail_gen == 1, shipped).mean()

    return {
        "tau_se": float(tau_se),
        "coverage": float(coverage),
        "total_shipped_risk": float(total_shipped_risk),
        "error_on_shipped": float(error_on_shipped),
        "retrieval_shipped_risk": float(retrieval_shipped_risk),
        "generation_shipped_risk": float(generation_shipped_risk),
    }


def sweep_thresholds(
    se: np.ndarray,
    is_wrong: np.ndarray,
    fail_ret: np.ndarray,
    fail_gen: np.ndarray,
    max_points: int = 50,
) -> List[dict]:
    """
    Sweep over a subset of unique SE values (low to high) to get
    a coarse risk–coverage curve.
    """
    se_grid = np.unique(se)
    se_grid.sort()

    if len(se_grid) > max_points:
        # Take an evenly spaced subset of thresholds
        idxs = np.linspace(0, len(se_grid) - 1, num=max_points, dtype=int)
        se_grid = se_grid[idxs]

    results = []
    for tau_se in se_grid:
        metrics = compute_metrics_for_threshold(
            se=se,
            is_wrong=is_wrong,
            fail_ret=fail_ret,
            fail_gen=fail_gen,
            tau_se=tau_se,
        )
        results.append(metrics)
    return results


def select_by_target_risk(
    sweep: List[dict],
    alpha: float,
) -> dict | None:
    """
    Optional: pick the smallest tau_se whose empirical total_shipped_risk <= alpha.
    This is a simple plugin estimate, NOT CRC.
    """
    feasible = [m for m in sweep if m["total_shipped_risk"] <= alpha]
    if not feasible:
        return None
    # Prefer largest coverage among feasible thresholds
    feasible.sort(key=lambda m: (-m["coverage"], m["tau_se"]))
    return feasible[0]


def _id_to_int64(x, fallback: int) -> np.int64:
    """
    Convert arbitrary ids (strings like HotpotQA hex, ints, etc.) into a stable int64.
    """
    if x is None:
        return np.int64(fallback)
    if isinstance(x, (int, np.integer)):
        return np.int64(x)

    s = str(x).encode("utf-8")
    # stable 64-bit from sha1
    h = hashlib.sha1(s).digest()[:8]  # 8 bytes = 64 bits
    return np.int64(int.from_bytes(h, byteorder="big", signed=False) & ((1 << 63) - 1))



def analyze(path: str, tier_name: str, alpha: float | None, plot_prefix: str | None) -> None:
    if tier_name == "cheap":
        examples = load_cheap_examples(path)
    else:
        examples = load_exp_examples(path)
    before = len(examples)
    def _se_valid(ex):
        if int(getattr(ex, "se_valid", 1)) != 1:
            return False
        ncl = int(getattr(ex, "se_n_clusters", -1))
        if ncl == 0:
            return False
        s = float(getattr(ex, "semantic_entropy", float("nan")))
        return np.isfinite(s) and s >= 0.0

    examples = [ex for ex in examples if getattr(ex, "fail_ret", 0) in (0, 1) and _se_valid(ex)]
    dropped = before - len(examples)
    if dropped:
        print(f"[se_gating_no_crc] dropped={dropped} (unlabeled fail_ret or invalid SE)")

    se = np.array([ex.semantic_entropy for ex in examples], dtype=float)
    is_wrong = np.array([1 - ex.is_correct for ex in examples], dtype=int)
    fail_ret = np.array([ex.fail_ret for ex in examples], dtype=int)
    fail_gen = np.array([ex.fail_gen for ex in examples], dtype=int)

    # --- SE-only R–C + AURC ---
    # ids = np.array([int(getattr(ex, 'id', i)) for i, ex in enumerate(examples)], dtype=np.int64)
    ids = np.array([_id_to_int64(getattr(ex, "id", None), i) for i, ex in enumerate(examples)], dtype=np.int64)
    curve = compute_risk_coverage_curve(
        scores=se,
        fails=is_wrong,
        low_is_good=True,   # lower SE = more confident / better
        ids=ids,
    )

    print(f"[se_gating_no_crc] tier={tier_name} AURC={curve.aurc:.4f}")
    # Optional: show first few points of the curve for debugging
    print("  [SE-only] first 10 risk–coverage points:")
    for c, r in zip(curve.coverage[:10], curve.risk[:10]):
        print(f"    coverage={c:.3f}, risk={r:.3f}")

    # --- Plot SE-only risk–coverage curve if requested ---
    if plot_prefix is not None:
        import os

        os.makedirs(os.path.dirname(plot_prefix), exist_ok=True)
        out_path = f"{plot_prefix}_se_{tier_name}.png"

        plt.figure(figsize=(6, 5))
        plt.plot(curve.coverage, curve.risk)
        plt.xlabel("Coverage")
        plt.ylabel("Risk (P(error | shipped))")
        plt.title(f"SE-only Risk–Coverage ({tier_name})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

        print(f"[se_gating_no_crc] Saved SE-only risk–coverage plot to {out_path}")


    sweep = sweep_thresholds(se, is_wrong, fail_ret, fail_gen, max_points=50)

    print(f"[se_gating_no_crc] tier={tier_name} n={len(examples)}")
    print("  tau_se, coverage, total_shipped_risk, error_on_shipped, "
          "retrieval_shipped_risk, generation_shipped_risk")
    for m in sweep:
        print(
            f"  {m['tau_se']:.4f}, "
            f"{m['coverage']:.3f}, "
            f"{m['total_shipped_risk']:.3f}, "
            f"{m['error_on_shipped']:.3f}, "
            f"{m['retrieval_shipped_risk']:.3f}, "
            f"{m['generation_shipped_risk']:.3f}"
        )

    if alpha is not None:
        best = select_by_target_risk(sweep, alpha)
        if best is None:
            print(f"\n  No SE threshold achieves total_shipped_risk <= {alpha:.3f}")
        else:
            print(
                f"\n  Best SE-only plugin threshold at target alpha={alpha:.3f}: "
                f"tau_se={best['tau_se']:.4f}, "
                f"coverage={best['coverage']:.3f}, "
                f"total_shipped_risk={best['total_shipped_risk']:.3f}, "
                f"error_on_shipped={best['error_on_shipped']:.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SE-only heuristic gating (no CRC) on a CRC-ready pickle."
    )
    parser.add_argument("--cheap_pkl", help="CRC-ready cheap-tier pickle (VAL recommended)")
    parser.add_argument("--exp_pkl", help="CRC-ready exp-tier pickle (VAL recommended)")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Optional target risk level for selecting a single plugin threshold.",
    )
    parser.add_argument(
        "--plot_prefix",
        type=str,
        default=None,
        help="If set, save SE-only risk–coverage PNGs using this path prefix.",
    )

    args = parser.parse_args()

    if not args.cheap_pkl and not args.exp_pkl:
        raise SystemExit("Provide at least one of --cheap_pkl or --exp_pkl")

    if args.cheap_pkl:
        analyze(args.cheap_pkl, "cheap", args.alpha, args.plot_prefix)
    if args.exp_pkl:
        analyze(args.exp_pkl, "exp", args.alpha, args.plot_prefix)




if __name__ == "__main__":  # pragma: no cover
    main()
