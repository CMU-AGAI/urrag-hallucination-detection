"""Offline evaluation of a CRC+SE policy on cheap+exp CRC pickles."""

from __future__ import annotations

import argparse
import json
import math
from typing import Dict, List, Tuple, Union

from ur_rag.data import (
    load_cheap_examples,
    load_exp_examples,
    CheapExample,
    ExpExample,
    UnifiedPolicy,
)
from ur_rag.offline import Thresholds

PolicyType = Union[Thresholds, UnifiedPolicy]


def _policy_passes(ex: Union[CheapExample, ExpExample], policy: PolicyType) -> bool:
    if not _se_is_valid(ex):
        return False

    if isinstance(policy, UnifiedPolicy):
        return policy.passes(
            ex.retrieval_score,
            ex.semantic_entropy,
            p_max_cluster=ex.se_p_max_cluster,
            pred_answer_support=ex.pred_answer_support,
        )
    return policy.passes(ex.retrieval_score, ex.semantic_entropy)


# def _se_is_valid(ex: Union[CheapExample, ExpExample]) -> bool:
#     # hard rule: must be explicitly valid AND finite
#     if int(getattr(ex, "se_valid", 1)) != 1:
#         return False
#     s = float(getattr(ex, "semantic_entropy", float("nan")))
#     return math.isfinite(s)

def _se_is_valid(ex: Union[CheapExample, ExpExample]) -> bool:
    if int(getattr(ex, "se_valid", 1)) != 1:
        return False

    # If present, require clusters > 0 (allow -1 for older pkls where it wasn't logged)
    ncl = int(getattr(ex, "se_n_clusters", -1))
    if ncl == 0:
        return False

    s = float(getattr(ex, "semantic_entropy", float("nan")))
    return math.isfinite(s) and (s >= 0.0)


def _simulate_two_tier_impl(
    cheap_examples: Dict[str, CheapExample],
    exp_examples: Dict[str, ExpExample],
    cheap_policy: PolicyType,
    exp_policy: PolicyType,
) -> Tuple[Dict[str, float], List[Dict[str, Union[str, int, float]]]]:
    n = len(cheap_examples)
    if n == 0:
        raise ValueError("Need at least one example to evaluate")

    shipped = 0
    incorrect = 0
    tier1 = 0
    tier2 = 0
    abstain = 0

    shipped_fail_total = 0
    shipped_fail_ret = 0
    shipped_fail_gen = 0
    sys_fail = 0
    outcomes: List[Dict[str, Union[str, int, float]]] = []

    for ex_id, cheap in cheap_examples.items():
        if int(getattr(cheap, "fail_sys", 0)) == 1:
            sys_fail += 1
            outcomes.append(
                {
                    "id": ex_id,
                    "ship": 0,
                    "fail": 0,
                    "tier": 0,
                    "fail_ret": 0,
                    "fail_gen": 0,
                    "sys_fail": 1,
                }
            )
            continue

        # IMPORTANT: invalid SE => force fail Tier-1 (escalate)
        ok = _policy_passes(cheap, cheap_policy)

        if ok:
            shipped += 1
            tier1 += 1

            if cheap.is_correct == 0:
                incorrect += 1
                shipped_fail_total += 1
                if cheap.fail_ret == 1:
                    shipped_fail_ret += 1
                elif cheap.fail_gen == 1:
                    shipped_fail_gen += 1
            outcomes.append(
                {
                    "id": ex_id,
                    "ship": 1,
                    "fail": int(cheap.is_correct == 0),
                    "tier": 1,
                    "fail_ret": int(cheap.fail_ret == 1 and cheap.is_correct == 0),
                    "fail_gen": int(cheap.fail_gen == 1 and cheap.is_correct == 0),
                    "sys_fail": 0,
                }
            )
            continue

        # -------- Tier 2: expensive --------
        exp = exp_examples.get(ex_id)
        if exp is not None:
            ok = _policy_passes(exp, exp_policy)
            if ok:
                shipped += 1
                tier2 += 1

                if exp.is_correct == 0:
                    incorrect += 1
                    shipped_fail_total += 1
                    if exp.fail_ret == 1:
                        shipped_fail_ret += 1
                    elif exp.fail_gen == 1:
                        shipped_fail_gen += 1
                outcomes.append(
                    {
                        "id": ex_id,
                        "ship": 1,
                        "fail": int(exp.is_correct == 0),
                        "tier": 2,
                        "fail_ret": int(exp.fail_ret == 1 and exp.is_correct == 0),
                        "fail_gen": int(exp.fail_gen == 1 and exp.is_correct == 0),
                        "sys_fail": 0,
                    }
                )
                continue

        # -------- Abstain --------
        abstain += 1
        outcomes.append(
            {
                "id": ex_id,
                "ship": 0,
                "fail": 0,
                "tier": 0,
                "fail_ret": 0,
                "fail_gen": 0,
                "sys_fail": 0,
            }
        )

    coverage = shipped / n
    error_on_shipped = (incorrect / shipped) if shipped > 0 else 0.0

    total_shipped_risk = shipped_fail_total / n
    retrieval_shipped_risk = shipped_fail_ret / n
    generation_shipped_risk = shipped_fail_gen / n

    tier1_rate = tier1 / n
    tier2_rate = tier2 / n
    abstain_rate = abstain / n
    # Tier-2 runs on every query Tier-1 does not ship, also when it ends in abstention.
    tier2_exec_rate = tier2_rate + abstain_rate

    metrics = {
        "n": float(n),
        "coverage": coverage,
        "total_shipped_risk": total_shipped_risk,
        "error_on_shipped": error_on_shipped,
        "retrieval_shipped_risk": retrieval_shipped_risk,
        "generation_shipped_risk": generation_shipped_risk,
        "tier1_rate": tier1_rate,
        "tier2_rate": tier2_rate,
        "abstain_rate": abstain_rate,
        "tier2_exec_rate": tier2_exec_rate,
        "avg_calls": 1.0 + tier2_exec_rate,
        "sys_fail_rate": sys_fail / n,
    }
    return metrics, outcomes


def simulate_two_tier(
    cheap_examples: Dict[str, CheapExample],
    exp_examples: Dict[str, ExpExample],
    cheap_policy: PolicyType,
    exp_policy: PolicyType,
) -> Dict[str, float]:
    metrics, _ = _simulate_two_tier_impl(cheap_examples, exp_examples, cheap_policy, exp_policy)
    return metrics


def simulate_two_tier_with_outcomes(
    cheap_examples: Dict[str, CheapExample],
    exp_examples: Dict[str, ExpExample],
    cheap_policy: PolicyType,
    exp_policy: PolicyType,
) -> Tuple[Dict[str, float], List[Dict[str, Union[str, int, float]]]]:
    return _simulate_two_tier_impl(cheap_examples, exp_examples, cheap_policy, exp_policy)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CRC+SE two-tier policy.")
    parser.add_argument("--cheap_pkl", type=str, required=True, help="Cheap-tier CRC .pkl")
    parser.add_argument("--exp_pkl", type=str, required=True, help="Expensive-tier CRC .pkl")
    parser.add_argument("--cheap_policy", type=str, required=True, help="Cheap-tier policy JSON")
    parser.add_argument("--exp_policy", type=str, required=True, help="Expensive-tier policy JSON")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print metrics")
    args = parser.parse_args()

    cheap_list = load_cheap_examples(args.cheap_pkl)
    exp_list = load_exp_examples(args.exp_pkl)
    print(f"[eval_policy] loaded {len(cheap_list)} cheap examples and {len(exp_list)} exp examples")

    # Filter out unlabeled retrieval points (fail_ret == -1). These cannot be verified and will distort risk.
    cheap_before = len(cheap_list)
    exp_before = len(exp_list)
    cheap_list = [ex for ex in cheap_list if getattr(ex, "fail_ret", 0) in (0, 1)]
    exp_list = [ex for ex in exp_list if getattr(ex, "fail_ret", 0) in (0, 1)]
    if cheap_before != len(cheap_list) or exp_before != len(exp_list):
        print(f"[eval_policy] dropped_unlabeled_ret: cheap={cheap_before - len(cheap_list)}, exp={exp_before - len(exp_list)}")

    cheap_dict = {ex.id: ex for ex in cheap_list}
    exp_dict = {ex.id: ex for ex in exp_list}

    with open(args.cheap_policy, "r", encoding="utf-8") as f:
        cheap_policy_dict = json.load(f)
    with open(args.exp_policy, "r", encoding="utf-8") as f:
        exp_policy_dict = json.load(f)

    # def policy_from_dict(d: dict):
    #     method = d.get("method", "")
    #     if str(method).startswith("crag_unified"):
    #         return UnifiedPolicy.from_dict(d)
    #     return Thresholds.from_dict(d)
    def policy_from_dict(d: dict):
        method = d.get("method", "")
        if str(method).startswith("crag_unified"):
            d = {k: v for k, v in d.items() if k != "method"}
            return UnifiedPolicy.from_dict(d)
        d = {k: v for k, v in d.items() if k != "method"}
        return Thresholds.from_dict(d)

    cheap_policy = policy_from_dict(cheap_policy_dict)
    exp_policy = policy_from_dict(exp_policy_dict)

    metrics = simulate_two_tier(cheap_dict, exp_dict, cheap_policy, exp_policy)

    if args.pretty:
        print(json.dumps(metrics, indent=2))
    else:
        print(
            f"n={int(metrics['n'])} | "
            f"coverage={metrics['coverage']:.3f}, "
            f"total_risk={metrics['total_shipped_risk']:.3f}, "
            f"err_on_shipped={metrics['error_on_shipped']:.3f}, "
            f"ret_risk={metrics['retrieval_shipped_risk']:.3f}, "
            f"gen_risk={metrics['generation_shipped_risk']:.3f}, "
            f"tier1_rate={metrics['tier1_rate']:.3f}, "
            f"tier2_rate={metrics['tier2_rate']:.3f}, "
            f"abstain_rate={metrics['abstain_rate']:.3f}, "
            f"avg_calls={metrics['avg_calls']:.3f}"
        )

if __name__ == "__main__":  # pragma: no cover - CLI entry
    main()
