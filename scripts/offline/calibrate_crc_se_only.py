from __future__ import annotations

import argparse
import os
import time
import numpy as np

from ur_rag.data import load_cheap_examples  # works for both cheap/exp pkls
from ur_rag.crc_math import build_se_loss_matrix, get_lhat
from ur_rag.offline import Thresholds, save_policy
from ur_rag.logger import init_run_logger

logger, RUN_DIR = init_run_logger("calibrate_crc_se_only")


def calibrate_se_only(
    crc_ready_path: str,
    alpha: float,
) -> Thresholds:
    """
    Calibrate a single-score CRC policy using ONLY semantic entropy.

    Shipping rule:
      Ship if SE(x) <= tau_se.

    Failure event:
      is_correct == 0  (total error, regardless of why).

    IMPORTANT:
      We calibrate ONLY on valid, finite SE values:
        - se_valid == 1
        - finite SE
        - SE >= 0
        - (recommended) se_n_clusters > 0 if present
    """
    t0 = time.time()

    logger.info(
        "[calibrate_crc_se_only] start | crc_ready=%s alpha=%.4f",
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
        raise ValueError(f"No examples in {crc_ready_path}")

    t_load = time.time() - t_load0
    logger.info(
        "[calibrate_crc_se_only] loaded %d examples in %.2fs",
        len(examples),
        t_load,
    )

    # -------- arrays --------
    se_all = np.array([ex.semantic_entropy for ex in examples], dtype=float)
    is_wrong_all = np.array([1 - int(ex.is_correct) for ex in examples], dtype=int)

    se_valid = np.array([int(getattr(ex, "se_valid", 1)) for ex in examples], dtype=int)
    se_ncl = np.array([int(getattr(ex, "se_n_clusters", -1)) for ex in examples], dtype=int)

    # Valid SE mask
    valid_mask = (se_valid == 1) & np.isfinite(se_all) & (se_all >= 0.0) & (se_all < 1e6 - 1e-6)
    # If clusters exist, require >0; allow -1 for older pickles
    valid_mask = valid_mask & ((se_ncl > 0) | (se_ncl == -1))

    n_total = int(se_all.size)
    n_valid = int(valid_mask.sum())
    logger.info(
        "[calibrate_crc_se_only] validity | n_total=%d n_valid=%d valid_rate=%.3f",
        n_total,
        n_valid,
        (n_valid / n_total) if n_total else 0.0,
    )

    if n_valid == 0:
        raise ValueError("No valid finite SE examples to calibrate SE-only policy.")

    se = se_all[valid_mask]
    is_wrong = is_wrong_all[valid_mask]

    # stats without crashing
    logger.info(
        "[calibrate_crc_se_only] stats(valid) | se min=%.4f max=%.4f mean=%.4f | wrong_rate=%.4f",
        float(se.min()),
        float(se.max()),
        float(se.mean()),
        float(is_wrong.mean()),
    )

    # -------- grid --------
    se_grid = np.unique(se)
    se_grid.sort()
    logger.info(
        "[calibrate_crc_se_only] grid size | |se_grid|=%d",
        len(se_grid),
    )

    # -------- loss matrix --------
    t_loss0 = time.time()
    # L_i(tau) = 1{ is_wrong_i == 1 AND se_i <= tau }
    loss_se = build_se_loss_matrix(se_scores=se, fail_gen=is_wrong, grid=se_grid)
    t_loss = time.time() - t_loss0

    logger.info(
        "[calibrate_crc_se_only] built loss matrix in %.2fs | shape=%s",
        t_loss,
        getattr(loss_se, "shape", None),
    )

    # -------- calibration --------
    t_cal0 = time.time()
    idx_se, bound_se = get_lhat(loss_se, alpha=alpha, B=1.0, ship_increases_with_threshold=True)
    t_cal = time.time() - t_cal0

    tau_se = float(se_grid[idx_se])
    if bound_se > alpha:
        #  ship nothing: no threshold meets the risk bound 
        tau_se = float("-inf")

    logger.info(
        "[calibrate_crc_se_only] calibrated in %.2fs | "
        "tau_se=%.4f idx_se=%d bound≈%.4f",
        t_cal,
        tau_se,
        int(idx_se),
        float(bound_se),
    )

    print(
        f"[calibrate_crc_se_only] calibrated tau_se={tau_se:.4f} "
        f"at alpha={alpha:.4f}, upper_bound≈{bound_se:.4f}"
    )

    # Retrieval gate always passes (dummy values, kept as you had)
    ret_grid = np.array([-1e9], dtype=float)
    idx_ret = 0
    tau_ret = float(ret_grid[idx_ret])

    thresholds = Thresholds(
        alpha_ret=1.0,               # dummy (no retrieval constraint)
        alpha_se=float(alpha),       # actual CRC constraint is on SE
        tau_ret=tau_ret,
        tau_se=tau_se,
        ret_grid=ret_grid.tolist(),
        se_grid=se_grid.tolist(),    # JSON-friendly
        idx_ret=int(idx_ret),
        idx_se=int(idx_se),
    )

    logger.info(
        "[calibrate_crc_se_only] done | total_time=%.2fs",
        time.time() - t0,
    )

    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate SE-only CRC policy from CRC-ready pickle.",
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
        help="Target risk level alpha for total error on shipped answers.",
    )
    parser.add_argument(
        "--out_policy",
        type=str,
        required=True,
        help="Where to write the calibrated SE-only policy JSON.",
    )
    args = parser.parse_args()

    logger.info(
        "[calibrate_crc_se_only] main | crc_ready=%s alpha=%.4f out_policy=%s",
        args.crc_ready_pickle,
        args.alpha,
        args.out_policy,
    )

    thresholds = calibrate_se_only(
        crc_ready_path=args.crc_ready_pickle,
        alpha=args.alpha,
    )

    t_save0 = time.time()
    save_policy(thresholds, args.out_policy)
    t_save = time.time() - t_save0

    logger.info(
        "[calibrate_crc_se_only] wrote policy to %s in %.2fs",
        args.out_policy,
        t_save,
    )

    print(f"[calibrate_crc_se_only] wrote policy to {args.out_policy}")


if __name__ == "__main__":  # pragma: no cover
    main()
