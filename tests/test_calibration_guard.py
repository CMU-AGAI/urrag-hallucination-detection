"""Tests for the case where calibration finds no threshold that meets the risk target.

get_lhat() then returns the most conservative grid point together with a bound > alpha.
Shipping at that grid point is not covered by the guarantee, so the tier must ship nothing.
The tests go through the whole path: calibration -> saved policy -> final decision.

Run:
    pytest -q tests
"""

from __future__ import annotations

import numpy as np

from scripts.offline.eval_policy import simulate_two_tier
from tests.test_smoke import FakeBackend, make_policy
from ur_rag.crc_math import get_lhat
from ur_rag.data import CheapExample, ExpExample, UnifiedPolicy
from ur_rag.offline import (
    calibrate_thresholds,
    calibrate_unified_thresholds,
    load_unified_policy,
    save_unified_policy,
)
from ur_rag.online import CRAGUnifiedController, CRCSEController

ALPHA = 0.20
N = 2000
SCORE = 0.9


def make_examples(cls, n, fail_ret, fail_gen, score=SCORE):
    """n examples that all share the same retrieval score, SE = 0 and full support."""
    return [
        cls(
            id=str(i),
            question="q",
            retrieval_score=score,
            semantic_entropy=0.0,
            fail_ret=fail_ret,
            fail_gen=fail_gen,
            is_correct=int(fail_ret == 0 and fail_gen == 0),
            se_n_clusters=1,
            se_p_max_cluster=1.0,
            pred_answer_support=1.0,
        )
        for i in range(n)
    ]


def test_get_lhat_bound_is_above_alpha_when_nothing_qualifies():
    # one grid point, every example fails there
    idx, bound = get_lhat(np.ones((N, 1)), alpha=ALPHA)
    assert idx == 0
    assert bound == 1.0

    # one grid point, no failures
    idx, bound = get_lhat(np.zeros((N, 1)), alpha=ALPHA)
    assert bound <= ALPHA


def test_all_wrong_answers_with_one_score_ship_nothing(tmp_path):
    # 2,000 incorrect answers sharing one score, target risk 0.20
    cheap = make_examples(CheapExample, N, fail_ret=0, fail_gen=1)
    exp = make_examples(ExpExample, N, fail_ret=0, fail_gen=1)

    cheap_policy = calibrate_unified_thresholds(cheap, alpha=ALPHA)
    exp_policy = calibrate_unified_thresholds(exp, alpha=ALPHA)
    assert cheap_policy.bound == 1.0
    assert exp_policy.bound == 1.0

    # the saved policy file must behave the same after loading
    path = tmp_path / "cheap_policy.json"
    save_unified_policy(cheap_policy, str(path))
    cheap_policy = load_unified_policy(str(path))
    assert not cheap_policy.passes(SCORE, 0.0, p_max_cluster=1.0, pred_answer_support=1.0)

    # offline evaluation: nothing shipped, Tier-2 still ran on every query
    metrics = simulate_two_tier(
        {ex.id: ex for ex in cheap}, {ex.id: ex for ex in exp}, cheap_policy, exp_policy
    )
    assert metrics["coverage"] == 0.0
    assert metrics["total_shipped_risk"] == 0.0
    assert metrics["abstain_rate"] == 1.0
    assert metrics["avg_calls"] == 2.0

    # online controller: the same query abstains
    ctrl = CRAGUnifiedController(
        cheap_policy=cheap_policy,
        exp_policy=exp_policy,
        cheap_backend=FakeBackend(answer="A", retrieval_score=SCORE, semantic_entropy=0.0),
        expensive_backend=FakeBackend(answer="B", retrieval_score=SCORE, semantic_entropy=0.0),
    )
    out = ctrl.infer("q")
    assert out["tier"] == "abstain"
    assert out["answer"] is None


def test_old_policy_file_with_bound_above_alpha_ships_nothing():
    # policy files written before the fix keep the fallback grid point as threshold
    old_policy = UnifiedPolicy.from_dict(
        {
            "method": "crag_unified_v2",
            "alpha": ALPHA,
            "lambda_ret": 1.0,
            "lambda_se": 1.0,
            "w_agree": 1.0,
            "w_sup": 1.0,
            "se_quantile": 0.8,
            "se_scale": 1.0,
            "tau_unified": 0.5,
            "bound": 1.0,
            "ret_lo": 0.0,
            "ret_hi": 1.0,
        }
    )
    # the score alone would pass the stored threshold
    assert old_policy.unified_risk(SCORE, 0.0) <= old_policy.tau_unified
    assert not old_policy.passes(SCORE, 0.0)


def test_normal_calibration_is_unchanged():
    # low retrieval score -> more errors, so some threshold meets the target
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.0, 1.0, size=N)
    wrong = (rng.uniform(0.0, 1.0, size=N) < 0.6 * (1.0 - scores)).astype(int)
    examples = [
        CheapExample(
            id=str(i),
            question="q",
            retrieval_score=float(scores[i]),
            semantic_entropy=0.0,
            fail_ret=0,
            fail_gen=int(wrong[i]),
            is_correct=int(1 - wrong[i]),
            se_n_clusters=1,
            se_p_max_cluster=1.0,
            pred_answer_support=1.0,
        )
        for i in range(N)
    ]
    policy = calibrate_unified_thresholds(examples, alpha=ALPHA)
    assert policy.bound <= ALPHA
    assert policy.tau_unified == float(policy.grid[policy.idx])

    shipped = [
        policy.passes(ex.retrieval_score, 0.0, p_max_cluster=1.0, pred_answer_support=1.0)
        for ex in examples
    ]
    assert 0 < sum(shipped) < N


def test_baseline_gates_ship_nothing_when_not_certified():
    backend = FakeBackend(answer="A", retrieval_score=SCORE, semantic_entropy=0.0)

    # every example is a retrieval failure -> retrieval gate cannot be certified
    ret_fail = calibrate_thresholds(
        make_examples(CheapExample, N, fail_ret=1, fail_gen=0), alpha_ret=ALPHA, alpha_se=ALPHA
    )
    assert ret_fail.tau_ret == float("inf")
    assert not ret_fail.passes(SCORE, 0.0)

    # retrieval is fine but every answer is wrong -> SE gate cannot be certified
    gen_fail = calibrate_thresholds(
        make_examples(CheapExample, N, fail_ret=0, fail_gen=1), alpha_ret=ALPHA, alpha_se=ALPHA
    )
    assert gen_fail.tau_ret == SCORE
    assert gen_fail.tau_se == float("-inf")
    assert not gen_fail.passes(SCORE, 0.0)

    for thresholds in (ret_fail, gen_fail):
        ctrl = CRCSEController(
            cheap_thresholds=thresholds,
            exp_thresholds=thresholds,
            cheap_backend=backend,
            expensive_backend=backend,
        )
        out = ctrl.infer("q")
        assert out["tier"] == "abstain"
        assert out["answer"] is None

    # no failures at all -> both gates certified and the same query ships
    ok = calibrate_thresholds(
        make_examples(CheapExample, N, fail_ret=0, fail_gen=0), alpha_ret=ALPHA, alpha_se=ALPHA
    )
    assert ok.passes(SCORE, 0.0)


def test_avg_calls_counts_tier2_runs_that_end_in_abstention():
    policy = make_policy(tau_unified=0.5)  # ships when retrieval_score >= 0.5 (SE = 0)

    cheap_scores = [0.9] * 4 + [0.1] * 6             # Tier-1 ships 4 of 10
    exp_scores = [0.9] * 4 + [0.9] * 2 + [0.1] * 4   # Tier-2 ships 2 of the 6 it runs on
    cheap = {}
    exp = {}
    for i in range(10):
        cheap[str(i)] = make_examples(CheapExample, 1, 0, 0, score=cheap_scores[i])[0]
        exp[str(i)] = make_examples(ExpExample, 1, 0, 0, score=exp_scores[i])[0]

    m = simulate_two_tier(cheap, exp, policy, policy)
    assert m["tier1_rate"] == 0.4
    assert m["tier2_rate"] == 0.2
    assert m["abstain_rate"] == 0.4
    assert abs(m["tier2_exec_rate"] - 0.6) < 1e-12
    assert abs(m["avg_calls"] - 1.6) < 1e-12
