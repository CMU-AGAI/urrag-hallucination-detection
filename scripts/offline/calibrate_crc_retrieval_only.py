#!/usr/bin/env python
from __future__ import annotations

import argparse
import time
import os
import numpy as np

from ur_rag.data import load_cheap_examples  # works for both cheap/exp pkls
from ur_rag.crc_math import get_lhat
from ur_rag.offline import Thresholds, save_policy
from ur_rag.logger import init_run_logger

logger, RUN_DIR = init_run_logger("calibrate_crc_retrieval_only")


def calibrate_retrieval_only(
    crc_ready_path: str,
    alpha: float,
) -> Thresholds:
    t0 = time.time()

    logger.info(
        "[calibrate_crc_retrieval_only] start | crc_ready=%s alpha=%.4f",
        crc_ready_path,
        alpha,
    )

    # -------- load --------
    t_load0 = time.time()
    if not os.path.exists(crc_ready_path):
        logger.error("crc_ready_pickle not found: %s", crc_ready_path)
        raise FileNotFoundError(f"crc_ready_pickle not found: {crc_ready_path}")

    examples = load_cheap_examples(crc_ready_path)
    if not examples:
        logger.error("No examples loaded from %s", crc_ready_path)
        raise ValueError(f"No examples loaded from {crc_ready_path}")

    t_load = time.time() - t_load0
    logger.info(
        "[calibrate_crc_retrieval_only] loaded %d examples in %.2fs",
        len(examples),
        t_load,
    )

    # -------- arrays --------
    r = np.array([ex.retrieval_score for ex in examples], dtype=float)

    # IMPORTANT: retrieval-only should calibrate on retrieval failures, not correctness.
    fail_ret = np.array([int(ex.fail_ret) for ex in examples], dtype=int)

    logger.info(
        "[calibrate_crc_retrieval_only] stats | "
        "ret min=%.4f max=%.4f mean=%.4f | fail_ret_rate=%.4f",
        float(r.min()),
        float(r.max()),
        float(r.mean()),
        float(fail_ret.mean()),
    )

    # -------- grid --------
    ret_grid = np.unique(r)
    ret_grid.sort()  # IMPORTANT
    n = len(r)
    m = len(ret_grid)

    logger.info("[calibrate_crc_retrieval_only] grid size | |ret_grid|=%d", m)

    # -------- loss matrix (n, m) --------
    # L_i(tau) = 1{ fail_ret_i == 1 AND r_i >= tau }
    # i.e., retrieval-risk on shipped items.
    t_loss0 = time.time()
    loss = np.zeros((n, m), dtype=float)

    for j, tau in enumerate(ret_grid):
        shipped = (r >= tau)
        if not np.any(shipped):
            continue
        loss[(fail_ret == 1) & shipped, j] = 1.0

    t_loss = time.time() - t_loss0
    logger.info(
        "[calibrate_crc_retrieval_only] built loss matrix in %.2fs | shape=%s",
        t_loss,
        loss.shape,
    )

    # -------- calibration --------
    t_cal0 = time.time()
    idx_ret, bound = get_lhat(
        loss,
        alpha=float(alpha),
        B=1.0,
        ship_increases_with_threshold=False,  # ship if r >= tau
    )
    t_cal = time.time() - t_cal0

    tau_ret = float(ret_grid[idx_ret])

    logger.info(
        "[calibrate_crc_retrieval_only] calibrated in %.2fs | "
        "tau_ret=%.4f idx_ret=%d bound≈%.4f",
        t_cal,
        tau_ret,
        int(idx_ret),
        float(bound),
    )

    # SE ignored: always pass
    se_grid = np.array([float("inf")], dtype=float)
    idx_se = 0
    tau_se = float(se_grid[idx_se])

    print(
        f"[calibrate_crc_retrieval_only] calibrated tau_ret={tau_ret:.4f} "
        f"at alpha={alpha:.4f}, upper_bound≈{bound:.4f}"
    )

    logger.info(
        "[calibrate_crc_retrieval_only] done | total_time=%.2fs",
        time.time() - t0,
    )

    return Thresholds(
        tau_ret=tau_ret,
        tau_se=tau_se,
        ret_grid=ret_grid.tolist(),
        se_grid=se_grid.tolist(),
        idx_ret=int(idx_ret),
        idx_se=int(idx_se),
        alpha_ret=float(alpha),
        alpha_se=1.0,  # dummy; SE unused
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate retrieval-only CRC policy from CRC-ready pickle.",
    )
    parser.add_argument(
        "--crc_ready_pickle",
        type=str,
        required=True,
        help="Path to CRC-ready .pkl (cheap or expensive RAG).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10,
        help="Target risk level alpha for retrieval failure risk on shipped items.",
    )
    parser.add_argument(
        "--out_policy",
        type=str,
        required=True,
        help="Output JSON policy path.",
    )
    args = parser.parse_args()

    logger.info(
        "[calibrate_crc_retrieval_only] main | crc_ready=%s alpha=%.4f out_policy=%s",
        args.crc_ready_pickle,
        args.alpha,
        args.out_policy,
    )

    thresholds = calibrate_retrieval_only(
        crc_ready_path=args.crc_ready_pickle,
        alpha=args.alpha,
    )

    t_save0 = time.time()
    save_policy(thresholds, args.out_policy)
    t_save = time.time() - t_save0

    logger.info(
        "[calibrate_crc_retrieval_only] wrote policy to %s in %.2fs",
        args.out_policy,
        t_save,
    )

    print(f"[calibrate_crc_retrieval_only] wrote policy to {args.out_policy}")


if __name__ == "__main__":  # pragma: no cover
    main()
