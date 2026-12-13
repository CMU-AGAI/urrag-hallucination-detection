"""

Computes, on the cheap-tier CAL pickle of each of the 13 paper cells:
  * Pearson correlations among the four normalized risk channels
    (risk_ret, risk_se, risk_agree, risk_sup).
  * Pearson correlation of each risk channel with the binary failure
    label `failed`.

Then averages across cells. Rows with an invalid label are dropped, with the
same rule as the cross-fit scripts (_valid_label_examples).

Run from repo root:
    python -m scripts.audit.channel_correlation_diag
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CELLS_JSON = ROOT / "configs" / "paper_cells.json"
OUT_DIR = ROOT / "results" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_cal_pickle(run_dir: Path) -> list[dict]:
    """Load the full cheap-tier pickle (CAL + VAL combined) so the failure
    label has nonzero variance for the channel-vs-fail correlations."""
    parts = []
    for name in ("cheap_rag_crc_cal.pkl", "cheap_rag_crc_val.pkl"):
        p = run_dir / name
        if p.exists():
            with open(p, "rb") as f:
                parts.extend(pickle.load(f))
    if not parts:
        p = run_dir / "cheap_rag_crc.pkl"
        with open(p, "rb") as f:
            parts = pickle.load(f)
    # same label filter as the cross-fit scripts
    return [x for x in parts if x.get("fail_ret", 0) in (0, 1) and int(x.get("fail_sys", 0) or 0) != 1]


def compute_channels(rows: list[dict], q: float = 0.8) -> dict[str, np.ndarray]:
    """Recompute the four normalized risk channels using the same formulas
    as the deployed controller (Section 3.2/3.3 of the manuscript)."""
    r = np.array([float(x.get("retrieval_score", 0.0)) for x in rows])
    se = np.array([float(x.get("semantic_entropy", 0.0)) for x in rows])
    pmax_cluster = np.array(
        [float(x.get("se_p_max_cluster", 1.0)) for x in rows]
    )
    psup = np.array([float(x.get("pred_answer_support", 0.0)) for x in rows])
    fail_ret = np.array([int(x.get("fail_ret", 0)) for x in rows], dtype=int)
    fail_gen = np.array([int(x.get("fail_gen", 0)) for x in rows], dtype=int)
    failed = ((fail_ret + fail_gen) > 0).astype(int)
    se_valid = np.array([int(x.get("se_valid", 1)) for x in rows], dtype=int)

    r_lo = float(np.quantile(r, 0.05))
    r_hi = float(np.quantile(r, 0.95))
    if r_hi - r_lo < 1e-9:
        r_tilde = np.zeros_like(r)
    else:
        r_tilde = np.clip((r - r_lo) / (r_hi - r_lo), 0.0, 1.0)
    risk_ret = 1.0 - r_tilde

    s_scale = float(np.quantile(se, q))
    if s_scale < 1e-9:
        s_scale = 1e-9
    risk_se = np.clip(se / s_scale, 0.0, 1.0)
    risk_se = np.where(se_valid == 1, risk_se, 1.0)

    risk_agree = np.clip(1.0 - pmax_cluster, 0.0, 1.0)
    risk_sup = np.clip(1.0 - psup, 0.0, 1.0)

    return {
        "risk_ret": risk_ret,
        "risk_se": risk_se,
        "risk_agree": risk_agree,
        "risk_sup": risk_sup,
        "failed": failed.astype(float),
    }


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    with open(CELLS_JSON) as f:
        cells_meta = json.load(f)["cells"]

    per_cell: dict[str, dict] = {}
    pair_keys = [
        ("risk_ret", "risk_se"),
        ("risk_ret", "risk_agree"),
        ("risk_ret", "risk_sup"),
        ("risk_se", "risk_agree"),
        ("risk_se", "risk_sup"),
        ("risk_agree", "risk_sup"),
    ]

    for cell_id, meta in cells_meta.items():
        run_dir = ROOT / meta["run_dir"]
        try:
            rows = load_cal_pickle(run_dir)
        except FileNotFoundError as e:
            print(f"  skip {cell_id}: {e}")
            continue
        ch = compute_channels(rows)
        n = len(rows)
        record: dict = {"family": meta["family"], "n": n}
        for k, v in ch.items():
            record[f"mean_{k}"] = float(v.mean())
        for a, b in pair_keys:
            record[f"corr_{a}_{b}"] = safe_pearson(ch[a], ch[b])
        for k in ("risk_ret", "risk_se", "risk_agree", "risk_sup"):
            record[f"corr_{k}_failed"] = safe_pearson(ch[k], ch["failed"])
        per_cell[cell_id] = record
        print(
            f"  {cell_id:<20} n={n:5d}  "
            f"corr(SE,agree)={record['corr_risk_se_risk_agree']:+.3f}  "
            f"corr(SE,sup)={record['corr_risk_se_risk_sup']:+.3f}  "
            f"corr(agree,sup)={record['corr_risk_agree_risk_sup']:+.3f}  "
            f"corr(SE,fail)={record['corr_risk_se_failed']:+.3f}  "
            f"corr(agree,fail)={record['corr_risk_agree_failed']:+.3f}"
        )

    # aggregate
    families = ("single", "multi", "all")
    agg: dict = {}
    for fam in families:
        sel = [
            r for r in per_cell.values()
            if fam == "all" or r["family"] == fam
        ]
        if not sel:
            continue
        block: dict = {"n_cells": len(sel)}
        for key_prefix in ("corr_",):
            for k in sel[0]:
                if not k.startswith(key_prefix):
                    continue
                vals = np.array(
                    [r[k] for r in sel if not np.isnan(r[k])]
                )
                if len(vals) == 0:
                    block[k + "_mean"] = float("nan")
                else:
                    block[k + "_mean"] = float(vals.mean())
                    block[k + "_min"] = float(vals.min())
                    block[k + "_max"] = float(vals.max())
        agg[fam] = block

    out = {"per_cell": per_cell, "aggregate": agg}
    out_path = OUT_DIR / "channel_correlation_diag.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\nWrote {out_path}")

    print("\nAggregated channel")
    print(f"{'pair':<28} | {'all (13)':>14} | {'single (9)':>14} | {'multi (4)':>14}")
    keys = [
        "corr_risk_ret_risk_se",
        "corr_risk_ret_risk_agree",
        "corr_risk_ret_risk_sup",
        "corr_risk_se_risk_agree",
        "corr_risk_se_risk_sup",
        "corr_risk_agree_risk_sup",
    ]
    for k in keys:
        a = agg["all"][k + "_mean"]
        s = agg["single"][k + "_mean"]
        m = agg["multi"][k + "_mean"]
        print(f"{k:<28} | {a:>+8.3f} (mean) | {s:>+8.3f} (mean) | {m:>+8.3f} (mean)")

    print("\nChannel correlation with failure label")
    print(f"{'channel':<20} | {'all (13)':>14} | {'single (9)':>14} | {'multi (4)':>14}")
    for k in (
        "corr_risk_ret_failed",
        "corr_risk_se_failed",
        "corr_risk_agree_failed",
        "corr_risk_sup_failed",
    ):
        a = agg["all"][k + "_mean"]
        s = agg["single"][k + "_mean"]
        m = agg["multi"][k + "_mean"]
        print(f"{k:<20} | {a:>+8.3f} (mean) | {s:>+8.3f} (mean) | {m:>+8.3f} (mean)")


if __name__ == "__main__":
    main()
