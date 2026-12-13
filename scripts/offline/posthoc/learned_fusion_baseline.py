"""

This script does not rerun retrieval or generation. It uses the existing
CAL/VAL pickles, fits a lightweight logistic-regression risk model on a
proper subset of CAL, calibrates a shipping threshold on the remaining CAL
examples with the same Hoeffding-UCB shipped-risk rule, and evaluates the
two-tier cascade on VAL.

------------

  python scripts/offline/posthoc/learned_fusion_baseline.py \
    --run_dir experiments/triviaqa/unified_rag_20260208-014948_seed0_a0.20_lr1.0_ls1.0_q0.8.DPR_cluster_hfopenai_dpr_03072026_1 \
    --alpha 0.20 --feature_set core --resamples 20 --seed 0 \
    --out_json experiments/triviaqa/learned_fusion_core_m1_dpr_u0.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ur_rag.crc_math import get_lhat
from ur_rag.data import CheapExample, ExpExample, load_cheap_examples, load_exp_examples


Example = CheapExample | ExpExample


@dataclass
class FeatureStats:
    ret_lo: float
    ret_hi: float
    se_scale: float


@dataclass
class LearnedTierPolicy:
    model: object
    stats: FeatureStats
    tau: float
    bound: float
    idx: int
    feature_set: str


def _se_is_valid(ex: Example) -> bool:
    if int(getattr(ex, "se_valid", 1)) != 1:
        return False
    ncl = int(getattr(ex, "se_n_clusters", -1))
    if ncl == 0:
        return False
    s = float(getattr(ex, "semantic_entropy", float("nan")))
    return math.isfinite(s) and s >= 0.0


def _failure(ex: Example) -> int:
    return int(getattr(ex, "is_correct", 0) == 0)


def _fit_stats(examples: Sequence[Example], se_quantile: float) -> FeatureStats:
    r = np.array([float(getattr(ex, "retrieval_score", np.nan)) for ex in examples], dtype=float)
    finite_r = r[np.isfinite(r)]
    if finite_r.size == 0:
        ret_lo, ret_hi = 0.0, 1.0
    else:
        ret_lo = float(np.quantile(finite_r, 0.05))
        ret_hi = float(np.quantile(finite_r, 0.95))
        if not np.isfinite(ret_lo):
            ret_lo = 0.0
        if not np.isfinite(ret_hi) or ret_hi <= ret_lo + 1e-12:
            ret_hi = 1.0
            ret_lo = 0.0

    se_vals = []
    for ex in examples:
        s = float(getattr(ex, "semantic_entropy", np.nan))
        if _se_is_valid(ex) and np.isfinite(s) and s >= 0.0 and s < 1e6:
            se_vals.append(s)
    if not se_vals:
        se_scale = 1.0
    else:
        se_scale = float(np.quantile(np.array(se_vals, dtype=float), se_quantile))
        if not np.isfinite(se_scale) or se_scale <= 0.0:
            se_scale = 1.0
    return FeatureStats(ret_lo=ret_lo, ret_hi=ret_hi, se_scale=se_scale)


def _features(examples: Sequence[Example], stats: FeatureStats, feature_set: str) -> np.ndarray:
    rows = []
    denom = stats.ret_hi - stats.ret_lo
    if not np.isfinite(denom) or denom <= 1e-12:
        denom = 1.0
    se_scale = stats.se_scale if stats.se_scale > 0.0 else 1.0

    for ex in examples:
        r = float(getattr(ex, "retrieval_score", np.nan))
        if not np.isfinite(r):
            risk_ret = 1.0
        else:
            r_norm = np.clip((r - stats.ret_lo) / denom, 0.0, 1.0)
            risk_ret = 1.0 - r_norm

        s = float(getattr(ex, "semantic_entropy", np.nan))
        if not _se_is_valid(ex) or not np.isfinite(s) or s < 0.0:
            risk_se = 1.0
            se_invalid = 1.0
        else:
            risk_se = float(np.clip(s / se_scale, 0.0, 1.0))
            se_invalid = 0.0

        pmax = float(getattr(ex, "se_p_max_cluster", np.nan))
        risk_agree = 0.0 if not np.isfinite(pmax) else 1.0 - float(np.clip(pmax, 0.0, 1.0))

        psup = float(getattr(ex, "pred_answer_support", np.nan))
        risk_sup = 0.0 if not np.isfinite(psup) else 1.0 - float(np.clip(psup, 0.0, 1.0))

        if feature_set == "minimal":
            row = [risk_ret, risk_se]
            rows.append(row)
            continue

        row = [risk_ret, risk_se, risk_agree, risk_sup, se_invalid]
        if feature_set == "plus":
            row.extend(
                [
                    float(getattr(ex, "answer_len", np.nan)),
                    float(getattr(ex, "avg_logp", np.nan)),
                    float(getattr(ex, "min_logp", np.nan)),
                ]
            )
        rows.append(row)
    return np.array(rows, dtype=float)


def _valid_label_examples(examples: Sequence[Example]) -> List[Example]:
    """Match eval_policy label hygiene before fitting/calibrating posthoc baselines."""
    return [
        ex
        for ex in examples
        if getattr(ex, "fail_ret", 0) in (0, 1)
        and int(getattr(ex, "fail_sys", 0)) != 1
    ]


def _risk_scores(policy: LearnedTierPolicy, examples: Sequence[Example]) -> np.ndarray:
    x = _features(examples, policy.stats, policy.feature_set)
    scores = policy.model.predict_proba(x)[:, 1].astype(float)
    # Match existing conservative deployment semantics: invalid SE cannot ship.
    invalid = np.array([not _se_is_valid(ex) for ex in examples], dtype=bool)
    scores[invalid] = np.inf
    return scores


def _calibrate_threshold(scores: np.ndarray, failures: np.ndarray, alpha: float) -> Tuple[float, int, float]:
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return float("inf"), 0, 0.0
    grid = np.unique(finite)
    grid.sort()
    shipped = scores[:, None] <= grid[None, :]
    losses = shipped & (failures[:, None] == 1)
    idx, bound = get_lhat(losses.astype(float), alpha=alpha, B=1.0, ship_increases_with_threshold=True)
    if bound > alpha:
        # no threshold meets the risk bound -> score <= -inf is never true, tier ships nothing
        return float("-inf"), int(idx), float(bound)
    return float(grid[idx]), int(idx), float(bound)


def _split_fit_cal(examples: Sequence[Example], fit_frac: float, seed: int) -> Tuple[List[Example], List[Example]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(examples))
    rng.shuffle(idx)
    n_fit = max(1, min(len(idx) - 1, int(round(len(idx) * fit_frac))))
    fit_idx = set(idx[:n_fit].tolist())
    fit = [ex for i, ex in enumerate(examples) if i in fit_idx]
    cal = [ex for i, ex in enumerate(examples) if i not in fit_idx]
    return fit, cal


def _fit_tier_policy(
    cal_examples: Sequence[Example],
    *,
    alpha: float,
    feature_set: str,
    se_quantile: float,
    fit_frac: float,
    seed: int,
) -> LearnedTierPolicy:
    fit_ex, threshold_cal_ex = _split_fit_cal(cal_examples, fit_frac=fit_frac, seed=seed)
    stats = _fit_stats(fit_ex, se_quantile=se_quantile)
    x_fit = _features(fit_ex, stats, feature_set)
    y_fit = np.array([_failure(ex) for ex in fit_ex], dtype=int)
    if np.unique(y_fit).size < 2:
        raise ValueError("Logistic regression needs both correct and incorrect examples in the fit split.")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
    )
    model.fit(x_fit, y_fit)

    cal_scores = model.predict_proba(_features(threshold_cal_ex, stats, feature_set))[:, 1].astype(float)
    invalid = np.array([not _se_is_valid(ex) for ex in threshold_cal_ex], dtype=bool)
    cal_scores[invalid] = np.inf
    failures = np.array([_failure(ex) for ex in threshold_cal_ex], dtype=int)
    tau, idx, bound = _calibrate_threshold(cal_scores, failures, alpha=alpha)
    return LearnedTierPolicy(
        model=model,
        stats=stats,
        tau=tau,
        bound=bound,
        idx=idx,
        feature_set=feature_set,
    )


def _simulate_two_tier(
    cheap_val: Sequence[CheapExample],
    exp_val: Sequence[ExpExample],
    cheap_policy: LearnedTierPolicy,
    exp_policy: LearnedTierPolicy,
) -> Dict[str, float]:
    exp_by_id = {ex.id: ex for ex in exp_val}
    cheap_scores = _risk_scores(cheap_policy, cheap_val)
    exp_scores_by_id = {ex.id: sc for ex, sc in zip(exp_val, _risk_scores(exp_policy, exp_val))}

    n = len(cheap_val)
    shipped = incorrect = tier1 = tier2 = abstain = 0
    ret_fail = gen_fail = 0

    for cheap, sc1 in zip(cheap_val, cheap_scores):
        if sc1 <= cheap_policy.tau:
            shipped += 1
            tier1 += 1
            if _failure(cheap):
                incorrect += 1
                if int(getattr(cheap, "fail_ret", 0)) == 1:
                    ret_fail += 1
                elif int(getattr(cheap, "fail_gen", 0)) == 1:
                    gen_fail += 1
            continue

        exp = exp_by_id.get(cheap.id)
        sc2 = exp_scores_by_id.get(cheap.id, np.inf)
        if exp is not None and sc2 <= exp_policy.tau:
            shipped += 1
            tier2 += 1
            if _failure(exp):
                incorrect += 1
                if int(getattr(exp, "fail_ret", 0)) == 1:
                    ret_fail += 1
                elif int(getattr(exp, "fail_gen", 0)) == 1:
                    gen_fail += 1
            continue
        abstain += 1

    return {
        "n": float(n),
        "coverage": shipped / n,
        "total_shipped_risk": incorrect / n,
        "error_on_shipped": (incorrect / shipped) if shipped else 0.0,
        "retrieval_shipped_risk": ret_fail / n,
        "generation_shipped_risk": gen_fail / n,
        "tier1_rate": tier1 / n,
        "tier2_rate": tier2 / n,
        "abstain_rate": abstain / n,
    }


def _summary(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in ["coverage", "total_shipped_risk", "error_on_shipped", "tier1_rate", "tier2_rate", "abstain_rate"]:
        vals = np.array([float(r[key]) for r in rows], dtype=float)
        out[key + "_mean"] = float(vals.mean())
        out[key + "_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Learned logistic-fusion baseline from existing CAL/VAL artifacts.")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--alpha", type=float, default=0.20)
    p.add_argument("--feature_set", choices=["minimal", "core", "plus"], default="plus")
    p.add_argument("--se_quantile", type=float, default=0.8)
    p.add_argument("--fit_frac", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resamples", type=int, default=1)
    p.add_argument("--out_json", default=None)
    args = p.parse_args()

    cheap_cal = load_cheap_examples(f"{args.run_dir}/cheap_rag_crc_cal.pkl")
    exp_cal = load_exp_examples(f"{args.run_dir}/exp_rag_crc_cal.pkl")
    cheap_val = load_cheap_examples(f"{args.run_dir}/cheap_rag_crc_val.pkl")
    exp_val = load_exp_examples(f"{args.run_dir}/exp_rag_crc_val.pkl")

    cheap_cal = _valid_label_examples(cheap_cal)
    exp_cal = _valid_label_examples(exp_cal)
    cheap_val = _valid_label_examples(cheap_val)
    exp_val = _valid_label_examples(exp_val)

    rows = []
    policies = []
    for i in range(args.resamples):
        seed = args.seed + i
        cheap_pol = _fit_tier_policy(
            cheap_cal,
            alpha=args.alpha,
            feature_set=args.feature_set,
            se_quantile=args.se_quantile,
            fit_frac=args.fit_frac,
            seed=seed,
        )
        exp_pol = _fit_tier_policy(
            exp_cal,
            alpha=args.alpha,
            feature_set=args.feature_set,
            se_quantile=args.se_quantile,
            fit_frac=args.fit_frac,
            seed=seed + 100_000,
        )
        metrics = _simulate_two_tier(cheap_val, exp_val, cheap_pol, exp_pol)
        metrics["seed"] = float(seed)
        metrics["cheap_tau"] = float(cheap_pol.tau)
        metrics["exp_tau"] = float(exp_pol.tau)
        metrics["cheap_cal_ucb"] = float(cheap_pol.bound)
        metrics["exp_cal_ucb"] = float(exp_pol.bound)
        rows.append(metrics)
        policies.append(
            {
                "seed": seed,
                "cheap": {
                    "tau": cheap_pol.tau,
                    "cal_ucb": cheap_pol.bound,
                    "ret_lo": cheap_pol.stats.ret_lo,
                    "ret_hi": cheap_pol.stats.ret_hi,
                    "se_scale": cheap_pol.stats.se_scale,
                },
                "exp": {
                    "tau": exp_pol.tau,
                    "cal_ucb": exp_pol.bound,
                    "ret_lo": exp_pol.stats.ret_lo,
                    "ret_hi": exp_pol.stats.ret_hi,
                    "se_scale": exp_pol.stats.se_scale,
                },
            }
        )

    out = {
        "method": "learned_logistic_fusion",
        "run_dir": args.run_dir,
        "alpha": args.alpha,
        "feature_set": args.feature_set,
        "fit_frac": args.fit_frac,
        "resamples": args.resamples,
        "metrics": rows,
        "summary": _summary(rows),
        "policies": policies,
    }
    print(json.dumps(out, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
