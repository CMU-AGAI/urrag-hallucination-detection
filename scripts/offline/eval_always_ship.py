#!/usr/bin/env python
from __future__ import annotations

import argparse
import numpy as np

from ur_rag.data import load_cheap_examples  # works for any CRC-ready .pkl


def eval_always_ship(crc_ready_path: str, label: str) -> None:
    """Evaluate plain RAG baseline: always ship, no gating."""

    examples = load_cheap_examples(crc_ready_path)
    before = len(examples)
    examples = [ex for ex in examples if getattr(ex, 'fail_ret', 0) in (0, 1)]
    dropped = before - len(examples)
    if dropped:
        print(f"[eval_always_ship] dropped_unlabeled_ret={dropped} (fail_ret == -1)")
    n = len(examples)
    if n == 0:
        raise ValueError(f"No examples loaded from {crc_ready_path}")

    is_correct = np.array([ex.is_correct for ex in examples], dtype=float)
    fail_ret = np.array([ex.fail_ret for ex in examples], dtype=float)
    fail_gen = np.array([ex.fail_gen for ex in examples], dtype=float)

    shipped = np.ones(n, dtype=bool)  # always ship
    coverage = shipped.mean()

    total_risk = ((1.0 - is_correct) * shipped).mean()
    ret_risk = (fail_ret * shipped).mean()
    gen_risk = (fail_gen * shipped).mean()

    print(f"[eval_always_ship] Baseline: {label}")
    print(f"  n_examples         = {n}")
    print(f"  coverage           = {coverage:.4f}")
    print(f"  total shipped risk = {total_risk:.4f}")
    print(f"  retrieval risk     = {ret_risk:.4f}")
    print(f"  generation risk    = {gen_risk:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate always-ship (plain RAG) baseline on a CRC-ready .pkl.",
    )
    parser.add_argument(
        "--pkl",
        type=str,
        required=True,
        help="Path to CRC-ready .pkl (cheap, exp, or SU).",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="baseline",
        help="Label for printing (e.g., 'cheap_rag', 'exp_rag', 'cheap_su').",
    )
    args = parser.parse_args()
    eval_always_ship(args.pkl, args.label)


if __name__ == "__main__":  # pragma: no cover
    main()
