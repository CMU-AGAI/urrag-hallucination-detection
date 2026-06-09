#!/usr/bin/env python
"""
This script gives you a CSV grid over (λ_ret, se_quantile) with all key metrics.
Needed to answer “how robust is unified C-RAG to these hyperparameters?”

“How robust is this to changing λ_ret/λ_se?”

Use sweep CSV:

Plot coverage vs λ_ret for each se_quantile
- how much coverage or risk changes compared to the default (λ_ret=1, se_q=0.9).

If coverage and shipped risk are stable across λ_ret, you can argue robustness.

If certain extreme weights (e.g., λ_ret=4) trash performance, that’s also useful: you can say “over-emphasizing retrieval risk hurts coverage with little gain in risk, so moderate λ is best.”

Compare AURC across settings

AURC is a single scalar; if it varies only slightly, that’s a strong robustness argument.

Look at decomposition
Use retrieval_shipped_risk vs generation_shipped_risk:
As λ_ret increases, you should see retrieval risk drop (we’re stricter on bad retrieval), maybe at the cost of slightly higher generation risk or lower coverage.


"""
# scripts/offline/sweep_unified_hparams.py

import argparse
import csv
import itertools

from ur_rag.data import (
    load_cheap_examples,
    load_exp_examples,
)
from ur_rag.offline import (
    calibrate_unified_thresholds,
    compute_unified_scores_for_examples,  # you add this helper to offline.py
)
from ur_rag.metrics import compute_risk_coverage_curve
from eval_policy import simulate_two_tier  # using the wrapper we just added


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cheap_cal_pkl", required=True)
    p.add_argument("--exp_cal_pkl", required=True)
    p.add_argument("--cheap_val_pkl", required=True)
    p.add_argument("--exp_val_pkl", required=True)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--out_csv", required=True)
    args = p.parse_args()

    cheap_cal = load_cheap_examples(args.cheap_cal_pkl)
    exp_cal = load_exp_examples(args.exp_cal_pkl)
    cheap_val = load_cheap_examples(args.cheap_val_pkl)
    exp_val = load_exp_examples(args.exp_val_pkl)

    # convert lists to dicts keyed by ID (same pattern as eval_policy.main)
    cheap_val_dict = {ex.id: ex for ex in cheap_val}
    exp_val_dict = {ex.id: ex for ex in exp_val}

    lambda_ret_grid = [0.5, 1.0, 2.0, 4.0]
    se_quantile_grid = [0.7, 0.75, 0.8, 0.85]

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "lambda_ret",
            "lambda_se",
            "se_quantile",
            "coverage",
            "total_shipped_risk",
            "retrieval_shipped_risk",
            "generation_shipped_risk",
            "tier1_rate",
            "tier2_rate",
            "abstain_rate",
            "aurc_unified",
        ])

        for lambda_ret, se_q in itertools.product(lambda_ret_grid, se_quantile_grid):
            lambda_se = 1.0  # keep SE weight fixed; vary retrieval trust

            # 1) Calibrate unified thresholds with these hparams
            cheap_policy = calibrate_unified_thresholds(
                cheap_examples=cheap_cal,
                alpha=args.alpha,
                lambda_ret=lambda_ret,
                lambda_se=lambda_se,
                se_quantile=se_q,
            )

            exp_policy = calibrate_unified_thresholds(
                cheap_examples=exp_cal,
                alpha=args.alpha,
                lambda_ret=lambda_ret,
                lambda_se=lambda_se,
                se_quantile=se_q,
            )

            # 2) Evaluate two-tier unified policy on validation
            metrics = simulate_two_tier(
                cheap_examples=cheap_val_dict,
                exp_examples=exp_val_dict,
                cheap_policy=cheap_policy,
                exp_policy=exp_policy,
            )

            # 3) Compute AURC for unified risk on cheap tier
            unified_scores = compute_unified_scores_for_examples(
                cheap_val,
                lambda_ret=lambda_ret,
                lambda_se=lambda_se,
                se_quantile=se_q,
                se_scale=cheap_policy.se_scale,
                ret_lo=cheap_policy.ret_lo,
                ret_hi=cheap_policy.ret_hi,
            )


            fails = [1 - ex.is_correct for ex in cheap_val]
            curve = compute_risk_coverage_curve(
                scores=unified_scores,
                fails=fails,
                low_is_good=True,
            )

            writer.writerow([
                lambda_ret,
                lambda_se,
                se_q,
                metrics["coverage"],
                metrics["total_shipped_risk"],
                metrics["retrieval_shipped_risk"],
                metrics["generation_shipped_risk"],
                metrics["tier1_rate"],
                metrics["tier2_rate"],
                metrics["abstain_rate"],
                curve.aurc,
            ])



if __name__ == "__main__":
    main()
