#!/usr/bin/env python
"""Per-channel audit: which UR-RAG channel realized the unified-score max?

Outputs a small JSON with the trigger fractions per tier

Example
-------
.venv/bin/python scripts/offline/posthoc/channel_trigger_audit.py \\
    --run_dir experiments/triviaqa/unified_rag_<...> \\
    --se_quantile 0.8 \\
    --weights 1 1 1 1 \\
    --out_json experiments/triviaqa/channel_trigger_audit_u0.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ur_rag.data import load_cheap_examples, load_exp_examples


CHANNELS: Tuple[str, ...] = ("ret", "se", "agree", "sup")


@dataclass
class FeatureStats:
    ret_lo: float
    ret_hi: float
    se_scale: float


def _se_is_valid(ex) -> bool:
    s = float(getattr(ex, "semantic_entropy", float("nan")))
    return np.isfinite(s) and s >= 0.0 and s < 1e6


def _valid_label_examples(examples: Sequence[object]) -> List[object]:
    return [
        ex
        for ex in examples
        if getattr(ex, "fail_ret", 0) in (0, 1)
        and int(getattr(ex, "fail_sys", 0)) != 1
    ]


def _fit_stats(examples: Sequence[object], se_quantile: float) -> FeatureStats:
    r = np.array([float(getattr(ex, "retrieval_score", np.nan)) for ex in examples], dtype=float)
    finite_r = r[np.isfinite(r)]
    if finite_r.size == 0:
        ret_lo, ret_hi = 0.0, 1.0
    else:
        ret_lo = float(np.quantile(finite_r, 0.05))
        ret_hi = float(np.quantile(finite_r, 0.95))
        if ret_hi <= ret_lo + 1e-12:
            ret_lo, ret_hi = 0.0, 1.0

    se_vals: List[float] = []
    for ex in examples:
        s = float(getattr(ex, "semantic_entropy", np.nan))
        if _se_is_valid(ex) and 0.0 <= s < 1e6:
            se_vals.append(s)
    if not se_vals:
        se_scale = 1.0
    else:
        se_scale = float(np.quantile(np.array(se_vals, dtype=float), se_quantile))
        if not np.isfinite(se_scale) or se_scale <= 0.0:
            se_scale = 1.0
    return FeatureStats(ret_lo=ret_lo, ret_hi=ret_hi, se_scale=se_scale)


def _channel_risks(examples: Sequence[object], stats: FeatureStats) -> np.ndarray:
    rows = []
    denom = stats.ret_hi - stats.ret_lo
    if not np.isfinite(denom) or denom <= 1e-12:
        denom = 1.0
    for ex in examples:
        r = float(getattr(ex, "retrieval_score", np.nan))
        if not np.isfinite(r):
            risk_ret = 1.0
        else:
            r_norm = float(np.clip((r - stats.ret_lo) / denom, 0.0, 1.0))
            risk_ret = 1.0 - r_norm

        s = float(getattr(ex, "semantic_entropy", np.nan))
        if not _se_is_valid(ex) or not np.isfinite(s) or s < 0.0:
            risk_se = 1.0
        else:
            risk_se = float(np.clip(s / stats.se_scale, 0.0, 1.0))

        pmax = float(getattr(ex, "se_p_max_cluster", np.nan))
        risk_agree = 0.0 if not np.isfinite(pmax) else 1.0 - float(np.clip(pmax, 0.0, 1.0))

        psup = float(getattr(ex, "pred_answer_support", np.nan))
        risk_sup = 0.0 if not np.isfinite(psup) else 1.0 - float(np.clip(psup, 0.0, 1.0))

        rows.append([risk_ret, risk_se, risk_agree, risk_sup])
    return np.asarray(rows, dtype=float)


def _trigger_histogram(risks: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
    if risks.size == 0:
        return {c: 0.0 for c in CHANNELS}
    weighted = risks * weights[None, :]
    argmax = np.argmax(weighted, axis=1)
    counts = np.bincount(argmax, minlength=len(CHANNELS))
    total = float(counts.sum())
    return {c: float(counts[i]) / total for i, c in enumerate(CHANNELS)}


def _summarize(examples: Sequence[object], se_quantile: float, weights: np.ndarray) -> Dict[str, object]:
    stats = _fit_stats(examples, se_quantile=se_quantile)
    risks = _channel_risks(examples, stats)
    return {
        "n": int(risks.shape[0]),
        "ret_lo": stats.ret_lo,
        "ret_hi": stats.ret_hi,
        "se_scale": stats.se_scale,
        "trigger_fraction": _trigger_histogram(risks, weights),
        "channel_mean_risk": {
            c: float(risks[:, i].mean()) if risks.size else 0.0
            for i, c in enumerate(CHANNELS)
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument(
        "--weights",
        nargs=4,
        type=float,
        default=[1.0, 1.0, 1.0, 1.0],
        metavar=("LAMBDA_RET", "LAMBDA_SE", "W_AGREE", "W_SUP"),
    )
    p.add_argument("--se_quantile", type=float, default=0.8)
    p.add_argument("--out_json", default=None)
    args = p.parse_args()

    weights = np.asarray(args.weights, dtype=float)

    cheap = _valid_label_examples(load_cheap_examples(f"{args.run_dir}/cheap_rag_crc_cal.pkl"))
    exp = _valid_label_examples(load_exp_examples(f"{args.run_dir}/exp_rag_crc_cal.pkl"))

    out = {
        "method": "channel_trigger_audit",
        "run_dir": args.run_dir,
        "weights": dict(zip(CHANNELS, weights.tolist())),
        "se_quantile": args.se_quantile,
        "cheap": _summarize(cheap, args.se_quantile, weights),
        "exp": _summarize(exp, args.se_quantile, weights),
    }

    print(json.dumps(out, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[channel_trigger_audit] wrote {args.out_json}")


if __name__ == "__main__":
    main()
