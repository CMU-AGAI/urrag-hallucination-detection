"""Token-cost diagnostic for the 13 paper cells (Q2 reviewer response).

For each cell, computes mean ``llm_total_tokens`` (per query) on the
cheap and expensive tier from the CAL+VAL pickles, and combines with
the U0 routing rates at alpha=0.20 from the routing-cost JSON to give
expected-token-per-query
We DO NOT report wall-clock latency, NLI compute, or GPU hours: those
are not logged. 

Run from repo root:
    .venv/bin/python scripts/audit/token_cost_diag.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CELLS_JSON = ROOT / "experiments" / "cells.json"
ROUTING_JSON = ROOT / "results" / "reviewer_response" / "reviewer_response_analyses.json"
OUT_DIR = ROOT / "results" / "reviewer_response"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_combined(run_dir: Path, fname_base: str) -> list[dict]:
    parts = []
    for suffix in ("_cal.pkl", "_val.pkl"):
        p = run_dir / f"{fname_base}{suffix}"
        if p.exists():
            with open(p, "rb") as f:
                parts.extend(pickle.load(f))
    return parts


def mean_tokens(rows: list[dict]) -> tuple[float | None, int]:
    toks = [int(r.get("llm_total_tokens", 0)) for r in rows]
    nz = sum(1 for t in toks if t > 0)
    if nz < 0.5 * len(rows):
        return None, nz
    return float(np.mean(toks)), nz


def cell_display(cid: str) -> tuple[str, str]:
    """Map cell_id -> display name matching the manuscript routing table."""
    parts = cid.split("_")
    ds = parts[0]
    gen = parts[1].upper()
    retr = parts[2].upper()
    ds_display = {
        "triviaqa": "TriviaQA",
        "squad": "SQuAD",
        "hotpotqa": "HotpotQA",
        "nqopen": "NQ-open",
    }.get(ds, ds)
    retr_display = "R1" if retr == "BM25" else "R2"
    return ds_display, f"{gen}+{retr_display}"


def main() -> None:
    with open(CELLS_JSON) as f:
        cells_meta = json.load(f)["cells"]
    with open(ROUTING_JSON) as f:
        routing = json.load(f)["routing_costs_at_alpha_0p20"]
    routing_by_cell = {r["cell"]: r for r in routing["per_cell"]}

    rows_out: list[dict] = []
    print(
        f"{'cell':<22} {'ch_tok':>10} {'ch_n>0':>8} {'exp_tok':>10} {'exp_n>0':>8} "
        f"{'tier2_rate':>11} {'urrag_tok':>10} {'always_t1':>10} {'always_t2':>10}"
    )
    for cid, m in cells_meta.items():
        run_dir = ROOT / m["run_dir"]
        cheap = load_combined(run_dir, "cheap_rag_crc")
        exp = load_combined(run_dir, "exp_rag_crc")
        cheap_mean, cheap_nz = mean_tokens(cheap)
        exp_mean, exp_nz = mean_tokens(exp)

        ds_disp, gen_disp = cell_display(cid)
        display_name = f"{ds_disp} {gen_disp}"
        rinfo = routing_by_cell.get(display_name)
        if rinfo is None:
            print(f"  WARN: no routing match for {display_name}")
            continue
        tier1_rate = rinfo["U0"]["tier1_rate"]
        tier2_rate = rinfo["U0"]["tier2_rate"]
        abstain_rate = rinfo["U0"]["abstain_rate"]
        family = rinfo["family"]

        if cheap_mean is None:
            urrag_tok = None
            always_t1_tok = None
            always_t2_tok = None
        else:
            assert exp_mean is not None
            urrag_tok = cheap_mean + tier2_rate * exp_mean
            always_t1_tok = cheap_mean
            always_t2_tok = cheap_mean + exp_mean

        rows_out.append({
            "cell_id": cid,
            "display": display_name,
            "family": family,
            "cheap_mean_tokens": cheap_mean,
            "cheap_n_with_tokens": cheap_nz,
            "cheap_n_total": len(cheap),
            "exp_mean_tokens": exp_mean,
            "exp_n_with_tokens": exp_nz,
            "exp_n_total": len(exp),
            "tier1_rate_at_alpha_0p20": tier1_rate,
            "tier2_rate_at_alpha_0p20": tier2_rate,
            "abstain_rate_at_alpha_0p20": abstain_rate,
            "urrag_expected_tokens_per_query": urrag_tok,
            "always_tier1_tokens_per_query": always_t1_tok,
            "always_tier2_tokens_per_query": always_t2_tok,
            "urrag_vs_always_tier2_pct": (
                100.0 * urrag_tok / always_t2_tok
                if urrag_tok is not None and always_t2_tok
                else None
            ),
        })

        ch_str = f"{cheap_mean:>10.0f}" if cheap_mean is not None else f"{'N/A':>10}"
        ex_str = f"{exp_mean:>10.0f}" if exp_mean is not None else f"{'N/A':>10}"
        ur_str = f"{urrag_tok:>10.0f}" if urrag_tok is not None else f"{'N/A':>10}"
        a1_str = f"{always_t1_tok:>10.0f}" if always_t1_tok is not None else f"{'N/A':>10}"
        a2_str = f"{always_t2_tok:>10.0f}" if always_t2_tok is not None else f"{'N/A':>10}"
        print(
            f"{cid:<22} {ch_str} {cheap_nz:>8d} {ex_str} {exp_nz:>8d} "
            f"{tier2_rate:>11.3f} {ur_str} {a1_str} {a2_str}"
        )

    out = {"per_cell": rows_out}

    # aggregates over cells with full token data only
    avail = [r for r in rows_out if r["urrag_expected_tokens_per_query"] is not None]
    by_fam = {"all": avail,
              "single": [r for r in avail if r["family"] == "single"],
              "multi": [r for r in avail if r["family"] == "multi"]}
    agg = {}
    for fam, recs in by_fam.items():
        if not recs:
            continue
        agg[fam] = {
            "n_cells_with_token_data": len(recs),
            "mean_cheap_tokens": float(np.mean([r["cheap_mean_tokens"] for r in recs])),
            "mean_exp_tokens": float(np.mean([r["exp_mean_tokens"] for r in recs])),
            "mean_urrag_tokens": float(np.mean([r["urrag_expected_tokens_per_query"] for r in recs])),
            "mean_always_tier2_tokens": float(np.mean([r["always_tier2_tokens_per_query"] for r in recs])),
            "mean_urrag_vs_always_tier2_pct": float(np.mean([r["urrag_vs_always_tier2_pct"] for r in recs])),
            "min_urrag_vs_always_tier2_pct": float(min(r["urrag_vs_always_tier2_pct"] for r in recs)),
            "max_urrag_vs_always_tier2_pct": float(max(r["urrag_vs_always_tier2_pct"] for r in recs)),
        }
    out["aggregate"] = agg

    out_path = OUT_DIR / "token_cost_diag.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"\nWrote {out_path}")

    print("\n========== Aggregate (cells with full token data) ==========")
    for fam, a in agg.items():
        print(f"  {fam:<8} (n={a['n_cells_with_token_data']:2d}): "
              f"UR-RAG={a['mean_urrag_tokens']:7.0f} tok/q  "
              f"always-T2={a['mean_always_tier2_tokens']:7.0f} tok/q  "
              f"ratio={a['mean_urrag_vs_always_tier2_pct']:5.1f}% "
              f"(min {a['min_urrag_vs_always_tier2_pct']:.1f}, max {a['max_urrag_vs_always_tier2_pct']:.1f})")


if __name__ == "__main__":
    main()
