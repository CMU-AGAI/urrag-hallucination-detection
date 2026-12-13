"""Labels and LF features per cell and tier, for the 13 paper cells.

Labels: UR-RAG calibrates its threshold on the proxy-failure label (fail_ret or fail_gen),
LF is fitted and calibrated on the correctness label (is_correct == 0). This report counts
how the two labels overlap, so the text can say exactly which labels calibration needs.

Features: the OpenAI backend returns 0.0 as sequence log-probability, so avg_logp and
min_logp do not vary on OpenAI tiers. This report lists which of the 8 LF features are
constant in each tier.

Run from repo root:
    python -m scripts.audit.label_feature_report --out_csv results/tables/labels_and_features.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.offline.posthoc.learned_fusion_baseline import _features, _fit_stats, _valid_label_examples
from ur_rag.data import load_cheap_examples, load_exp_examples

LF_FEATURES = ["risk_ret", "risk_se", "risk_agree", "risk_sup", "se_invalid", "answer_len", "avg_logp", "min_logp"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default="configs/paper_cells.json")
    p.add_argument("--out_csv", default="results/tables/labels_and_features.csv")
    args = p.parse_args()

    with open(args.cells) as f:
        cells = json.load(f)["cells"]

    rows = []
    for cell, info in cells.items():
        run_dir = info["run_dir"]
        cheap = {ex.id: ex for ex in _valid_label_examples(load_cheap_examples(f"{run_dir}/cheap_rag_crc.pkl"))}
        exp = {ex.id: ex for ex in _valid_label_examples(load_exp_examples(f"{run_dir}/exp_rag_crc.pkl"))}
        ids = sorted(set(cheap) & set(exp))

        for tier, by_id in [("cheap", cheap), ("exp", exp)]:
            examples = [by_id[i] for i in ids]
            incorrect = np.array([ex.is_correct == 0 for ex in examples])
            proxy_fail = np.array([ex.fail_ret == 1 or ex.fail_gen == 1 for ex in examples])

            x = _features(examples, _fit_stats(examples, se_quantile=0.8), "plus")
            constant = [name for j, name in enumerate(LF_FEATURES) if np.nanstd(x[:, j]) == 0]

            rows.append({
                "cell": cell,
                "tier": tier,
                "n": len(examples),
                "incorrect": int(incorrect.sum()),
                "proxy_fail": int(proxy_fail.sum()),
                "proxy_fail_but_correct": int((proxy_fail & ~incorrect).sum()),
                "incorrect_but_no_proxy_fail": int((incorrect & ~proxy_fail).sum()),
                "lf_features_varying": len(LF_FEATURES) - len(constant),
                "lf_features_constant": " ".join(constant),
            })

    table = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    print(table.to_string(index=False))

    n = table["n"].sum()
    extra = table["proxy_fail_but_correct"].sum()
    print(f"\nAll tiers: {n} rows, {table['incorrect'].sum()} incorrect, {table['proxy_fail'].sum()} proxy failures, "
          f"{extra} proxy failures with a correct answer ({100 * extra / n:.2f}% of rows), "
          f"{table['incorrect_but_no_proxy_fail'].sum()} incorrect answers that are not proxy failures")
    no_logp = table["lf_features_constant"].str.contains("avg_logp")
    print(f"avg_logp / min_logp constant in {int(no_logp.sum())} of {len(table)} tier runs")


if __name__ == "__main__":
    main()
