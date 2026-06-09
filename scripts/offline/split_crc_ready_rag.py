#!/usr/bin/env python
"""
Split cheap/exp CRC-ready pickles into calibration and validation subsets.

We assume:
  * cheap and exp pickles are lists of dicts with a common `id` field
  * each id appears exactly once in each pickle

The same ID split is applied to both tiers so that eval_policy.py
can still join on id.
"""

from __future__ import annotations

import argparse
import pickle
import random
from typing import List, Dict, Any, Tuple
from ur_rag.logger import init_run_logger

logger, RUN_DIR = init_run_logger("split_crc_ready_rag")

def load_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "rb") as f:
        rows = pickle.load(f)
    logger.info("[split_crc_ready_rag] loaded %d rows from %s", len(rows), path)
    return rows


def save_rows(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "wb") as f:
        pickle.dump(rows, f)
    logger.info("[split_crc_ready_rag] wrote %d rows to %s", len(rows), path)


def split_ids(ids: List[str], val_fraction: float, seed: int) -> Tuple[set, set]:
    rng = random.Random(seed)
    ids_shuffled = ids[:]
    rng.shuffle(ids_shuffled)
    n_total = len(ids_shuffled)
    n_val = int(round(val_fraction * n_total))
    val_ids = set(ids_shuffled[:n_val])
    cal_ids = set(ids_shuffled[n_val:])

    logger.info(
        "[split_crc_ready_rag] splitting %d ids with val_fraction=%.3f "
        "→ cal=%d, val=%d",
        n_total,
        val_fraction,
        len(cal_ids),
        len(val_ids),
    )
    return cal_ids, val_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cheap_in", required=True)
    parser.add_argument("--exp_in", required=True)
    parser.add_argument("--cheap_cal_out", required=True)
    parser.add_argument("--cheap_val_out", required=True)
    parser.add_argument("--exp_cal_out", required=True)
    parser.add_argument("--exp_val_out", required=True)
    parser.add_argument("--val_fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logger.info(
        "[split_crc_ready_rag] starting split with val_fraction=%.3f, seed=%d",
        args.val_fraction,
        args.seed,
    )

    cheap_rows = load_rows(args.cheap_in)
    exp_rows = load_rows(args.exp_in)

    cheap_ids = {str(r["id"]) for r in cheap_rows}
    exp_ids = {str(r["id"]) for r in exp_rows}
    # if cheap_ids != exp_ids:
    #     logger.error(
    #         "cheap and exp pickles have different id sets; "
    #         "cannot create a consistent cal/val split. "
    #         "n_cheap_ids=%d, n_exp_ids=%d",
    #         len(cheap_ids),
    #         len(exp_ids),
    #     )
    #     raise ValueError(
    #         "cheap and exp pickles have different id sets; "
    #         "cannot create a consistent cal/val split."
    #     )

    ids_sorted = sorted(cheap_ids)
    cal_ids, val_ids = split_ids(ids_sorted, args.val_fraction, args.seed)

    def filter_rows(rows: List[Dict[str, Any]], keep: set) -> List[Dict[str, Any]]:
        return [r for r in rows if str(r["id"]) in keep]

    cheap_cal = filter_rows(cheap_rows, cal_ids)
    cheap_val = filter_rows(cheap_rows, val_ids)
    exp_cal = filter_rows(exp_rows, cal_ids)
    exp_val = filter_rows(exp_rows, val_ids)

    logger.info(
        "[split_crc_ready_rag] total=%d cal=%d val=%d (val_fraction=%.3f)",
        len(ids_sorted),
        len(cal_ids),
        len(val_ids),
        args.val_fraction,
    )

    save_rows(args.cheap_cal_out, cheap_cal)
    save_rows(args.cheap_val_out, cheap_val)
    save_rows(args.exp_cal_out, exp_cal)
    save_rows(args.exp_val_out, exp_val)


if __name__ == "__main__":  # pragma: no cover
    main()
