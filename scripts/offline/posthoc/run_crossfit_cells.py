"""Run the cross-fit experiments for every cell in configs/paper_cells.json.

Writes into --out_dir, one file per cell:
    uvar_U0_<cell>.json                 U0 weights (1,1,1,1) and the LF baseline
    autotune_B1_<cell>.json             weights tuned on the cell itself
    transfer_B2_global_<cell>.json      weights transferred from all other cells
    transfer_B2_wd_<cell>.json          weights transferred from the other cells of the same family
    channel_trigger_audit_<cell>.json   which channel sets the unified score
    lf_transfer_<scope>_<cell>.json     LF fitted on the other cells

Files that already exist are kept, delete them to recompute.

Run from the repo root:
    python -m scripts.offline.posthoc.run_crossfit_cells --out_dir results/crossfit
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ALPHAS = "0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40"
INNER_ALPHAS = "0.10,0.20,0.30"
POSTHOC = "scripts.offline.posthoc."


def run(module, args):
    cmd = [sys.executable, "-m", POSTHOC + module] + args
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="configs/paper_cells.json")
    p.add_argument("--out_dir", default="results/crossfit")
    args = p.parse_args()

    with open(args.cells) as f:
        cells = json.load(f)["cells"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for cell, info in cells.items():
        run_dir = info["run_dir"]

        out_json = out_dir / f"uvar_U0_{cell}.json"
        if not out_json.exists():
            run("crossfit_lf_vs_urrag_alpha_sweep", [
                "--run_dir", run_dir, "--alphas", ALPHAS,
                "--lambda_ret", "1.0", "--lambda_se", "1.0", "--w_agree", "1.0", "--w_sup", "1.0",
                "--se_quantile", "0.8", "--fit_frac", "0.5", "--folds", "5", "--seed", "0",
                "--feature_set", "plus", "--out_json", str(out_json),
            ])

        out_json = out_dir / f"autotune_B1_{cell}.json"
        if not out_json.exists():
            run("crossfit_urrag_autotune", [
                "--run_dir", run_dir, "--alphas", ALPHAS, "--inner_alphas", INNER_ALPHAS,
                "--se_quantile", "0.8", "--fit_frac", "0.5", "--folds", "5", "--seed", "0",
                "--feature_set", "plus", "--out_json", str(out_json),
            ])

        out_json = out_dir / f"channel_trigger_audit_{cell}.json"
        if not out_json.exists():
            run("channel_trigger_audit", [
                "--run_dir", run_dir, "--se_quantile", "0.8",
                "--weights", "1", "1", "1", "1", "--out_json", str(out_json),
            ])

    # B2 needs the B1 weights of the other cells, so it runs after all B1 files exist
    for cell, info in cells.items():
        for scope in ("global", "wd"):
            others = [c for c in cells if c != cell]
            if scope == "wd":
                others = [c for c in others if cells[c]["family"] == info["family"]]
            out_json = out_dir / f"transfer_B2_{scope}_{cell}.json"
            if out_json.exists() or not others:
                continue
            run("crossfit_urrag_b2_transfer", [
                "--run_dir", info["run_dir"],
                "--other_b1_jsons", ",".join(str(out_dir / f"autotune_B1_{c}.json") for c in others),
                "--alphas", ALPHAS,
                "--se_quantile", "0.8", "--fit_frac", "0.5", "--folds", "5", "--seed", "0",
                "--feature_set", "plus", "--out_json", str(out_json),
            ])

    run("lf_cross_cell_transfer", ["--cells", args.cells, "--alphas", ALPHAS, "--out_dir", str(out_dir)])


if __name__ == "__main__":
    main()
