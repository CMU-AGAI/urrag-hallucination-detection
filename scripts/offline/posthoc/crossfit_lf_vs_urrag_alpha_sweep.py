"""

For each alpha in --alphas:
  - K-fold cross-fit on the matched cheap+exp set.
  - For each fold, fit each method on K-1 train folds, evaluate on held-out fold.
  - LF logistic models are fit ONCE per fold (the model itself does not depend on
    alpha) and re-thresholded per alpha. UR-RAG re-runs full unified calibration
    per alpha (its threshold grid is internal to the routine).
  - Aggregate fold metrics (sample-weighted) per alpha.

Output JSON: {alpha -> {learned_fusion: {...}, ur_rag: {...}}, plus fold detail}.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Sequence

import numpy as np

from scripts.offline.eval_policy import simulate_two_tier as simulate_urrag_two_tier
from scripts.offline.posthoc.learned_fusion_baseline import (
    LearnedTierPolicy,
    _calibrate_threshold,
    _failure,
    _features,
    _fit_stats,
    _se_is_valid,
    _simulate_two_tier as simulate_learned_two_tier,
    _split_fit_cal,
    _valid_label_examples,
)
from ur_rag.data import (
    load_cheap_examples,
    load_exp_examples,
)
from ur_rag.offline import calibrate_unified_thresholds
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------- shared helpers ----------

def _fold_ids(ids: Sequence[str], *, folds: int, seed: int) -> List[set]:
    arr = np.array(list(ids), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(arr)
    return [set(x.tolist()) for x in np.array_split(arr, folds)]


def _by_id(examples):
    return {ex.id: ex for ex in examples}


def _weighted_summary(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    total_n = float(sum(float(r["n"]) for r in rows))
    out: Dict[str, float] = {"n": total_n}
    for key in [
        "coverage",
        "total_shipped_risk",
        "error_on_shipped",
        "retrieval_shipped_risk",
        "generation_shipped_risk",
        "tier1_rate",
        "tier2_rate",
        "abstain_rate",
    ]:
        vals = np.array([float(r.get(key, np.nan)) for r in rows], dtype=float)
        ns = np.array([float(r["n"]) for r in rows], dtype=float)
        if total_n and np.all(np.isfinite(vals)):
            out[key] = float(np.sum(vals * ns) / total_n)
        else:
            out[key] = float("nan")
        out[key + "_across_fold_std"] = (
            float(vals.std(ddof=1)) if vals.size > 1 and np.all(np.isfinite(vals)) else 0.0
        )
    return out


# ---------- LF:----------

class _LFFoldArtifact:
    """Holds the per-fold fitted logistic model + cal scores so we can rebuild a
    LearnedTierPolicy at any alpha without re-fitting."""

    def __init__(self, *, model, stats, feature_set: str,
                 cal_scores: np.ndarray, cal_failures: np.ndarray):
        self.model = model
        self.stats = stats
        self.feature_set = feature_set
        self.cal_scores = cal_scores
        self.cal_failures = cal_failures


def _build_lf_artifact(
    cal_examples: Sequence,
    *,
    feature_set: str,
    se_quantile: float,
    fit_frac: float,
    seed: int,
) -> _LFFoldArtifact:
    fit_ex, threshold_cal_ex = _split_fit_cal(cal_examples, fit_frac=fit_frac, seed=seed)
    stats = _fit_stats(fit_ex, se_quantile=se_quantile)
    x_fit = _features(fit_ex, stats, feature_set)
    y_fit = np.array([_failure(ex) for ex in fit_ex], dtype=int)
    if np.unique(y_fit).size < 2:
        raise ValueError("LF fit split has only one class; pick a different seed or larger fold.")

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

    return _LFFoldArtifact(
        model=model,
        stats=stats,
        feature_set=feature_set,
        cal_scores=cal_scores,
        cal_failures=failures,
    )


def _lf_policy_from_artifact(art: _LFFoldArtifact, alpha: float) -> LearnedTierPolicy:
    tau, idx, bound = _calibrate_threshold(art.cal_scores, art.cal_failures, alpha=alpha)
    return LearnedTierPolicy(
        model=art.model,
        stats=art.stats,
        tau=tau,
        bound=bound,
        idx=idx,
        feature_set=art.feature_set,
    )


# ---------- main sweep ----------

def main() -> None:
    p = argparse.ArgumentParser(description="Cross-fit alpha sweep: LF vs UR-RAG.")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--alphas", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40")
    p.add_argument("--feature_set", choices=["minimal", "core", "plus"], default="plus")
    p.add_argument("--se_quantile", type=float, default=0.8)
    p.add_argument("--lambda_ret", type=float, default=1.0)
    p.add_argument("--lambda_se", type=float, default=1.0)
    p.add_argument("--w_agree", type=float, default=1.0)
    p.add_argument("--w_sup", type=float, default=1.0)
    p.add_argument("--fit_frac", type=float, default=0.5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_json", default=None)
    args = p.parse_args()

    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    print(f"[sweep] run_dir={args.run_dir}")
    print(f"[sweep] alphas={alphas} folds={args.folds} feature_set={args.feature_set}")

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
        if seen & fa:
            raise RuntimeError("Fold assignments not disjoint.")
        seen |= fa
    if seen != set(ids):
        raise RuntimeError("Fold assignments do not partition ids.")

    # Per-fold: build LF artifacts (once) and stash train/val example lists.
    fold_state = []
    for fold_idx, val_ids in enumerate(fold_assignments):
        train_ids = set(ids) - val_ids
        cheap_cal = [cheap_by_id[i] for i in ids if i in train_ids]
        exp_cal = [exp_by_id[i] for i in ids if i in train_ids]
        cheap_val = [cheap_by_id[i] for i in ids if i in val_ids]
        exp_val = [exp_by_id[i] for i in ids if i in val_ids]

        cheap_lf_art = _build_lf_artifact(
            cheap_cal,
            feature_set=args.feature_set,
            se_quantile=args.se_quantile,
            fit_frac=args.fit_frac,
            seed=args.seed + fold_idx,
        )
        exp_lf_art = _build_lf_artifact(
            exp_cal,
            feature_set=args.feature_set,
            se_quantile=args.se_quantile,
            fit_frac=args.fit_frac,
            seed=args.seed + 100_000 + fold_idx,
        )
        fold_state.append({
            "fold_idx": fold_idx,
            "cheap_cal": cheap_cal,
            "exp_cal": exp_cal,
            "cheap_val": cheap_val,
            "exp_val": exp_val,
            "cheap_lf_art": cheap_lf_art,
            "exp_lf_art": exp_lf_art,
        })
        print(f"[sweep] fold {fold_idx}: train={len(cheap_cal)}, val={len(cheap_val)}; "
              f"LF artifacts built")

    sweep_out = {}
    for alpha in alphas:
        lf_rows = []
        urrag_rows = []
        for st in fold_state:
            lf_cheap = _lf_policy_from_artifact(st["cheap_lf_art"], alpha=alpha)
            lf_exp = _lf_policy_from_artifact(st["exp_lf_art"], alpha=alpha)
            lf_metrics = simulate_learned_two_tier(
                st["cheap_val"], st["exp_val"], lf_cheap, lf_exp
            )
            lf_metrics["fold"] = float(st["fold_idx"])
            lf_metrics["cheap_tau"] = float(lf_cheap.tau)
            lf_metrics["exp_tau"] = float(lf_exp.tau)
            lf_metrics["cheap_bound"] = float(lf_cheap.bound)
            lf_metrics["exp_bound"] = float(lf_exp.bound)
            lf_rows.append(lf_metrics)

            ur_cheap = calibrate_unified_thresholds(
                st["cheap_cal"],
                alpha=alpha,
                lambda_ret=args.lambda_ret,
                lambda_se=args.lambda_se,
                se_quantile=args.se_quantile,
                w_agree=args.w_agree,
                w_sup=args.w_sup,
            )
            ur_exp = calibrate_unified_thresholds(
                st["exp_cal"],
                alpha=alpha,
                lambda_ret=args.lambda_ret,
                lambda_se=args.lambda_se,
                se_quantile=args.se_quantile,
                w_agree=args.w_agree,
                w_sup=args.w_sup,
            )
            ur_metrics = simulate_urrag_two_tier(
                cheap_examples={ex.id: ex for ex in st["cheap_val"]},
                exp_examples={ex.id: ex for ex in st["exp_val"]},
                cheap_policy=ur_cheap,
                exp_policy=ur_exp,
            )
            ur_metrics["fold"] = float(st["fold_idx"])
            ur_metrics["cheap_bound"] = float(ur_cheap.bound)
            ur_metrics["exp_bound"] = float(ur_exp.bound)
            urrag_rows.append(ur_metrics)

        sweep_out[f"{alpha:.4f}"] = {
            "alpha": alpha,
            "learned_fusion": {
                "fold_metrics": lf_rows,
                "summary": _weighted_summary(lf_rows),
            },
            "ur_rag": {
                "fold_metrics": urrag_rows,
                "summary": _weighted_summary(urrag_rows),
            },
        }
        lf_s = sweep_out[f"{alpha:.4f}"]["learned_fusion"]["summary"]
        ur_s = sweep_out[f"{alpha:.4f}"]["ur_rag"]["summary"]
        print(
            f"[sweep] alpha={alpha:.3f}  LF cov={lf_s['coverage']:.4f} risk={lf_s['total_shipped_risk']:.4f}  "
            f"UR cov={ur_s['coverage']:.4f} risk={ur_s['total_shipped_risk']:.4f}"
        )

    out = {
        "method": "crossfit_lf_vs_urrag_alpha_sweep",
        "run_dir": args.run_dir,
        "feature_set": args.feature_set,
        "se_quantile": args.se_quantile,
        "lambda_ret": args.lambda_ret,
        "lambda_se": args.lambda_se,
        "w_agree": args.w_agree,
        "w_sup": args.w_sup,
        "fit_frac": args.fit_frac,
        "folds": args.folds,
        "seed": args.seed,
        "alphas": alphas,
        "n_matched": len(ids),
        "by_alpha": sweep_out,
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[sweep] wrote {args.out_json}")


if __name__ == "__main__":
    main()
