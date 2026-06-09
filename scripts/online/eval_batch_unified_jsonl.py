#!/usr/bin/env python
"""
Evaluate unified-batch TriviaQA outputs against gold labels.

Assumes:
  - Gold file: JSONL with fields: "id", "question", "answer"
      where "answer" is a stringified dict containing:
        - "normalized_value"
        - "normalized_aliases"
  - Pred file: JSONL with fields:
      "id", "question", "tier", "retrieval_score",
      "semantic_entropy", "answer"

Metrics:
  - N (total)
  - shipped (tier != "abstain"), coverage
  - accuracy on shipped
  - total shipped risk (incorrect_shipped / N)
  - per-tier accuracy (cheap / expensive)


  python scripts/online/eval_batch_unified_jsonl.py \
  --dataset_jsonl data/raw/triviaqa_cal_1000_3000.jsonl \
  --pred_jsonl experiments/triviaqa/unified_new_validation_plotting_400_1000/batch_unified_outputs_1000_3000.jsonl \
  --out_json experiments/triviaqa/unified_new_validation_plotting_400_1000/unified_eval_1000_3000.json

"""

from __future__ import annotations

import argparse
import ast
import json
import re
from typing import Dict, List, Set


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_gold(path: str) -> Dict[str, dict]:
    gold: Dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            ans_raw = ast.literal_eval(ex["answer"])
            norm_set: Set[str] = set()
            nv = ans_raw.get("normalized_value")
            if nv:
                norm_set.add(nv.strip())
            for a in ans_raw.get("normalized_aliases", []):
                if a:
                    norm_set.add(a.strip())
            gold[ex["id"]] = {
                "question": ex["question"],
                "norm_gold": norm_set,
                "raw": ans_raw,
            }
    return gold


def is_correct(pred: str, gold_norms: Set[str]) -> bool:
    if pred is None:
        return False
    p_norm = normalize_text(pred)
    if not p_norm:
        return False
    for g in gold_norms:
        g_norm = normalize_text(g)
        if not g_norm:
            continue
        if g_norm == p_norm:
            return True
        if g_norm in p_norm:
            return True
        if p_norm in g_norm:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_jsonl", required=True)
    parser.add_argument("--pred_jsonl", required=True)
    parser.add_argument("--out_json", default=None,
                        help="Optional path to dump metrics as JSON.")
    args = parser.parse_args()

    gold = load_gold(args.dataset_jsonl)

    # Join predictions with gold
    records: List[dict] = []
    with open(args.pred_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            g = gold.get(rec["id"])
            if g is None:
                continue
            rec["gold_norm_set"] = g["norm_gold"]
            records.append(rec)

    n = len(records)
    shipped = [
        r for r in records
        if r.get("tier") != "abstain" and r.get("answer") is not None
    ]
    n_shipped = len(shipped)

    correct_flags: List[bool] = []
    for r in shipped:
        ok = is_correct(r["answer"], r["gold_norm_set"])
        correct_flags.append(ok)

    n_correct_shipped = sum(1 for x in correct_flags if x)
    n_incorrect_shipped = n_shipped - n_correct_shipped

    coverage = n_shipped / n if n > 0 else 0.0
    acc_shipped = n_correct_shipped / n_shipped if n_shipped > 0 else 0.0
    total_shipped_risk = n_incorrect_shipped / n if n > 0 else 0.0

    # Per-tier stats
    tier_stats: Dict[str, dict] = {}
    for r, ok in zip(shipped, correct_flags):
        tier = r.get("tier", "unknown")
        ts = tier_stats.setdefault(tier, {"n": 0, "correct": 0})
        ts["n"] += 1
        if ok:
            ts["correct"] += 1

    # Simple AUC(-SE) diagnostic (Mann–Whitney)
    auc = None
    scores = [-r["semantic_entropy"] for r in shipped]
    labels = [1 if ok else 0 for ok in correct_flags]
    if len(set(scores)) > 1:
        paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos > 0 and n_neg > 0:
            rank = 1
            sum_ranks_pos = 0.0
            i = 0
            while i < len(paired):
                j = i
                while j + 1 < len(paired) and paired[j + 1][0] == paired[i][0]:
                    j += 1
                avg_rank = 0.5 * (rank + j + 1)
                for k in range(i, j + 1):
                    if paired[k][1] == 1:
                        sum_ranks_pos += avg_rank
                rank = j + 2
                i = j + 1
            auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    metrics = {
        "n_examples": n,
        "n_shipped": n_shipped,
        "coverage": coverage,
        "accuracy_on_shipped": acc_shipped,
        "total_shipped_risk": total_shipped_risk,
        "n_correct_shipped": n_correct_shipped,
        "n_incorrect_shipped": n_incorrect_shipped,
        "tier_stats": {
            tier: {
                "n": stat["n"],
                "accuracy": (stat["correct"] / stat["n"]) if stat["n"] > 0 else 0.0,
            }
            for tier, stat in tier_stats.items()
        },
        "auc_neg_semantic_entropy": auc,
    }

    print("=== Unified batch evaluation ===")
    print(f"Total examples       : {metrics['n_examples']}")
    print(f"Shipped examples     : {metrics['n_shipped']}")
    print(f"Coverage             : {metrics['coverage']:.4f}")
    print(f"Accuracy on shipped  : {metrics['accuracy_on_shipped']:.4f}")
    print(f"Total shipped risk   : {metrics['total_shipped_risk']:.4f}")
    print(f"Correct shipped      : {metrics['n_correct_shipped']}")
    print(f"Incorrect shipped    : {metrics['n_incorrect_shipped']}")
    print("Per-tier stats:")
    for tier, ts in metrics["tier_stats"].items():
        print(f"  - {tier}: n={ts['n']}, acc={ts['accuracy']:.4f}")
    if metrics["auc_neg_semantic_entropy"] is not None:
        print(f"AUC(-SE)             : {metrics['auc_neg_semantic_entropy']:.4f}")
    else:
        print("AUC(-SE)             : undefined (scores are constant)")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f_out:
            json.dump(metrics, f_out, indent=2)


if __name__ == "__main__":
    main()
