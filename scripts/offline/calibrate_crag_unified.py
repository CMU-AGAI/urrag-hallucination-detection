#!/usr/bin/env python
from __future__ import annotations

import argparse
import time

from ur_rag.data import load_cheap_examples
from ur_rag.offline import calibrate_unified_thresholds, save_unified_policy
from ur_rag.logger import init_run_logger

logger, RUN_DIR = init_run_logger("calibrate_crag_unified")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate unified C-RAG-style thresholds (retrieval + SE + optional gen-risk features).",
    )
    parser.add_argument("--crc_ready_pickle", type=str, required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--lambda_ret", type=float, default=1.0)
    parser.add_argument("--lambda_se", type=float, default=1.0)
    parser.add_argument("--se_quantile", type=float, default=0.8)

    # NEW: extra gen-risk feature weights
    parser.add_argument(
        "--w_agree",
        type=float,
        default=1.0,
        help="Weight for agreement risk = (1 - se_p_max_cluster). Default 0.0 (disabled).",
    )
    parser.add_argument(
        "--w_sup",
        type=float,
        default=1.0,
        help="Weight for support risk = (1 - pred_answer_support). Default 0.0 (disabled).",
    )

    parser.add_argument("--out_policy", type=str, required=True)

    args = parser.parse_args()

    logger.info(
        "[calibrate_crag_unified] starting | alpha=%.3f lambda_ret=%.3f lambda_se=%.3f "
        "se_quantile=%.2f w_agree=%.3f w_sup=%.3f",
        args.alpha,
        args.lambda_ret,
        args.lambda_se,
        args.se_quantile,
        args.w_agree,
        args.w_sup,
    )

    start_time = time.time()
    examples = load_cheap_examples(args.crc_ready_pickle)
    final_examples = [e for e in examples if getattr(e, "fail_sys", 0) == 0]
    logger.info("[calibrate_crag_unified] loaded %d CRC-ready examples", len(final_examples))

    policy = calibrate_unified_thresholds(
        cheap_examples=final_examples,
        alpha=args.alpha,
        lambda_ret=args.lambda_ret,
        lambda_se=args.lambda_se,
        se_quantile=args.se_quantile,
        w_agree=args.w_agree,
        w_sup=args.w_sup,
    )

    save_unified_policy(policy, args.out_policy)
    elapsed = time.time() - start_time
    logger.info("[calibrate_crag_unified] wrote %s | total_time=%.2fs", args.out_policy, elapsed)


if __name__ == "__main__":  # pragma: no cover
    main()
