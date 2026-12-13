from __future__ import annotations

import argparse
import os
import time

import numpy as np

from ur_rag.data import load_cheap_examples
from ur_rag.offline import Thresholds, save_policy
from ur_rag.crc_math import (
    build_ret_loss_matrix,
    build_se_loss_matrix,
    get_lhat,
)
from ur_rag.logger import init_run_logger

logger, RUN_DIR = init_run_logger("calibrate_crc_from_su")


def _safe_minmax_finite(x: np.ndarray) -> tuple[float, float]:
    xf = x[np.isfinite(x)]
    if xf.size == 0:
        return float("nan"), float("nan")
    return float(xf.min()), float(xf.max())


def calibrate_crc_from_su(
    crc_ready_pickle: str,
    alpha_ret: float,
    alpha_se: float,
) -> Thresholds:
    """
    Correct decomposed calibration:

      1) Calibrate retrieval gate tau_ret on all examples using fail_ret.
      2) Calibrate SE gate tau_se ONLY on examples that:
            - have good retrieval labels (fail_ret == 0)
            - have valid SE (se_valid==1, finite, non-negative, not absurd)
    """
    t0 = time.time()

    logger.info(
        "[calibrate_crc_from_su] start | crc_ready_pickle=%s alpha_ret=%.4f alpha_se=%.4f",
        crc_ready_pickle,
        alpha_ret,
        alpha_se,
    )

    # -------- load --------
    t_load0 = time.time()
    if not os.path.exists(crc_ready_pickle):
        logger.error("crc_ready_pickle not found: %s", crc_ready_pickle)
        raise FileNotFoundError(f"crc_ready_pickle not found: {crc_ready_pickle}")

    examples = load_cheap_examples(crc_ready_pickle)
    if not examples:
        logger.error("No examples loaded from %s", crc_ready_pickle)
        raise ValueError(f"No examples in {crc_ready_pickle}")

    t_load = time.time() - t_load0
    logger.info(
        "[calibrate_crc_from_su] loaded %d examples in %.2fs",
        len(examples),
        t_load,
    )

    # Core arrays
    ret_scores = np.array([ex.retrieval_score for ex in examples], dtype=float)
    se_scores = np.array([ex.semantic_entropy for ex in examples], dtype=float)
    fail_ret = np.array([ex.fail_ret for ex in examples], dtype=int)
    fail_gen = np.array([ex.fail_gen for ex in examples], dtype=int)

    # Optional fields (won't crash if missing)
    se_valid = np.array([int(getattr(ex, "se_valid", 1)) for ex in examples], dtype=int)
    se_ncl = np.array([int(getattr(ex, "se_n_clusters", -1)) for ex in examples], dtype=int)

    ret_finite_mask = np.isfinite(ret_scores)
    n_bad_ret = int((~ret_finite_mask).sum())
    if n_bad_ret > 0:
        bad_idx = np.where(~ret_finite_mask)[0]
        bad_ids = [getattr(examples[i], "id", i) for i in bad_idx[:20]]
        logger.warning(
            "[calibrate_crc_from_su] ret_scores has %d non-finite values; sample bad ids=%s",
            n_bad_ret,
            bad_ids,
        )

        finite_vals = ret_scores[ret_finite_mask]
        if finite_vals.size == 0:
            raise ValueError("All retrieval_score values are NaN/Inf; cannot calibrate tau_ret.")

        # Make invalid scores always fail the retrieval gate:
        ret_floor = float(finite_vals.min()) - 1.0
        ret_scores[~ret_finite_mask] = ret_floor

        # Conservative labeling: treat invalid retrieval scores as retrieval failures
        fail_ret[~ret_finite_mask] = 1

    # Stats (finite-safe)
    ret_min, ret_max = _safe_minmax_finite(ret_scores)
    se_min, se_max = _safe_minmax_finite(se_scores)

    logger.info(
        "[calibrate_crc_from_su] stats | ret(min/max finite)=%.4f/%.4f | "
        "se(min/max finite)=%.4f/%.4f | se_valid_rate=%.3f",
        ret_min,
        ret_max,
        se_min,
        se_max,
        float((se_valid == 1).mean()),
    )
    logger.info(
        "[calibrate_crc_from_su] failure rates | fail_ret_mean=%.4f fail_gen_mean=%.4f",
        float(fail_ret.mean()),
        float(fail_gen.mean()),
    )

    # -------- Retrieval grid + loss --------
    # (grid must be finite to avoid NaN/Inf crash)
    ret_grid = np.unique(ret_scores[np.isfinite(ret_scores)])
    ret_grid.sort()
    logger.info("[calibrate_crc_from_su] grid sizes | |ret_grid|=%d", len(ret_grid))
    if ret_grid.size == 0:
        raise ValueError("ret_grid is empty after filtering non-finite ret_scores; cannot calibrate.")

    t_loss0 = time.time()
    loss_ret = build_ret_loss_matrix(
        ret_scores=ret_scores,
        fail_ret=fail_ret,
        grid=ret_grid,
    )
    t_loss_ret = time.time() - t_loss0
    logger.info(
        "[calibrate_crc_from_su] built retrieval loss in %.2fs | loss_ret=%s",
        t_loss_ret,
        getattr(loss_ret, "shape", None),
    )

    # -------- Calibrate retrieval --------
    t_cal0 = time.time()
    idx_ret, bound_ret = get_lhat(
        loss_ret,
        alpha=alpha_ret,
        B=1.0,
        ship_increases_with_threshold=False,  # higher tau_ret -> fewer shipped
    )
    t_cal_ret = time.time() - t_cal0

    tau_ret = float(ret_grid[idx_ret])
    if bound_ret > alpha_ret:
        #ship nothing:  no threshold meets the risk bound 
        tau_ret = float("inf")
    logger.info(
        "[calibrate_crc_from_su] retrieval calibrated in %.2fs | tau_ret=%.4f (idx_ret=%d, bound≈%.4f)",
        t_cal_ret,
        tau_ret,
        int(idx_ret),
        float(bound_ret),
    )

    # -------- SE calibration subset (retrieval-success only) --------
    valid_se_mask = (
        (se_valid == 1)
        & np.isfinite(se_scores)
        & (se_scores >= 0.0)
        & (se_scores < 1e6 - 1e-6)
    )
    # If clusters exist, require >0; else allow -1 for older pickles
    valid_se_mask = valid_se_mask & ((se_ncl > 0) | (se_ncl == -1))

    # Only use examples with true-good retrieval label
    mask_good_ret = (fail_ret == 0) & valid_se_mask

    logger.info(
        "[calibrate_crc_from_su] SE calib mask | n_total=%d n_good_ret=%d n_valid_se=%d n_mask=%d",
        int(len(examples)),
        int((fail_ret == 0).sum()),
        int(valid_se_mask.sum()),
        int(mask_good_ret.sum()),
    )

    # If no valid points, disable SE gate gracefully
    if not np.any(mask_good_ret):
        tau_se = float("inf")
        se_grid = np.array([tau_se], dtype=float)
        idx_se = 0
        bound_se = 0.0
        logger.warning(
            "[calibrate_crc_from_su] No valid SE points for calibration; disabling SE gate (tau_se=+inf)."
        )
    else:
        se_good = se_scores[mask_good_ret]
        fail_gen_good = fail_gen[mask_good_ret]

        se_grid = np.unique(se_good[np.isfinite(se_good)])
        se_grid.sort()
        logger.info("[calibrate_crc_from_su] grid sizes | |se_grid|=%d", len(se_grid))
        if se_grid.size == 0:
            # should be impossible because mask_good_ret enforces finite, but keep safe
            tau_se = float("inf")
            se_grid = np.array([tau_se], dtype=float)
            idx_se = 0
            bound_se = 0.0
            logger.warning(
                "[calibrate_crc_from_su] se_grid empty after filtering; disabling SE gate (tau_se=+inf)."
            )
        else:
            t_loss1 = time.time()
            loss_se = build_se_loss_matrix(
                se_scores=se_good,
                fail_gen=fail_gen_good,
                grid=se_grid,
            )
            t_loss_se = time.time() - t_loss1
            logger.info(
                "[calibrate_crc_from_su] built SE loss in %.2fs | loss_se=%s",
                t_loss_se,
                getattr(loss_se, "shape", None),
            )

            t_cal1 = time.time()
            idx_se, bound_se = get_lhat(
                loss_se,
                alpha=alpha_se,
                B=1.0,
                ship_increases_with_threshold=True,  # higher tau_se -> more shipped (less abstain)
            )
            t_cal_se = time.time() - t_cal1

            tau_se = float(se_grid[idx_se])
            if bound_se > alpha_se:
                # no threshold meets the risk bound -> ship nothing
                tau_se = float("-inf")
            logger.info(
                "[calibrate_crc_from_su] SE calibrated in %.2fs | tau_se=%.4f (idx_se=%d, bound≈%.4f)",
                t_cal_se,
                tau_se,
                int(idx_se),
                float(bound_se),
            )

    print(
        f"[calibrate_crc_from_su] calibrated:"
        f" tau_ret={tau_ret:.4f} (alpha_ret={alpha_ret}, bound≈{bound_ret:.4f}),"
        f" tau_se={tau_se:.4f} (alpha_se={alpha_se}, bound≈{bound_se:.4f})"
    )

    logger.info("[calibrate_crc_from_su] done | total_time=%.2fs", time.time() - t0)

    return Thresholds(
        alpha_ret=float(alpha_ret),
        alpha_se=float(alpha_se),
        tau_ret=float(tau_ret),
        tau_se=float(tau_se),
        ret_grid=ret_grid,
        se_grid=se_grid,
        idx_ret=int(idx_ret),
        idx_se=int(idx_se),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate decomposed CRC (retrieval + Semantic Entropy) "
            "from a CRC-ready RAG pickle."
        )
    )
    parser.add_argument(
        "--cheap_pickle",
        type=str,
        required=True,
        help="Path to CRC-ready RAG pickle (CAL split, cheap or exp tier).",
    )
    parser.add_argument(
        "--alpha_ret",
        type=float,
        default=0.10,
        help="Target risk level for retrieval gate.",
    )
    parser.add_argument(
        "--alpha_se",
        type=float,
        default=0.10,
        help="Target risk level for SE gate.",
    )
    parser.add_argument(
        "--out_policy",
        type=str,
        required=True,
        help="Where to write the calibrated policy JSON.",
    )
    args = parser.parse_args()

    logger.info(
        "[calibrate_crc_from_su] main | cheap_pickle=%s alpha_ret=%.4f alpha_se=%.4f out_policy=%s",
        args.cheap_pickle,
        args.alpha_ret,
        args.alpha_se,
        args.out_policy,
    )

    thresholds = calibrate_crc_from_su(
        crc_ready_pickle=args.cheap_pickle,
        alpha_ret=args.alpha_ret,
        alpha_se=args.alpha_se,
    )

    t_save0 = time.time()
    save_policy(thresholds, args.out_policy)
    t_save = time.time() - t_save0

    logger.info(
        "[calibrate_crc_from_su] wrote policy to %s in %.2fs",
        args.out_policy,
        t_save,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
