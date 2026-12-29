"""Admission policies without a simulator: categories, weights, the resize rules, the hold rule and the service calls.

Oracles are hand-derived (see each test), not copied from a run.
"""

from __future__ import annotations

import random
from bisect import bisect_left

import pytest
from admission_fakes import (
    _EMPTY_TRAINING,
    _TRACE_SPECS,
    _FairestClient,
    _pin_policy_constants,  # noqa: F401  (autouse fixture)
    _unreachable_service,
    _valid_job_spec,
)

import admission_policies as admission_module
from admission_policies import (
    DEFAULT_CATEGORIES,
    Categories,
    JainFairHold,
    JainFairOomResize,
    JainFairOomResizeCountPenalty,
    JainFairThrResize,
    JainFairThrResizeCountPenalty,
    Resize,
    p90,
    weighted_jain,
    weighted_jain_per_job,
)
from admission_policies import fairness as _admission_fairness
from admission_policies.recommender.training import TRAINING_FIELDS

SML = Categories.from_mapping({"S": 1, "M": 9, "L": 17})  # 3 categories keep the hand maths short


def _anything(_g: int) -> bool:
    return True


# ---------------------------------------------------------------- categories


@pytest.mark.parametrize(
    ("gpus", "expected"),
    [
        (1, "XS"),
        (2, "XS"),
        (3, "S"),
        (8, "S"),
        (9, "M"),
        (16, "M"),
        (17, "L"),
        (32, "L"),
        (33, "XL"),
        (1000, "XL"),
    ],
)
def test_default_category_boundaries(gpus: int, expected: str) -> None:
    assert Categories.from_mapping(DEFAULT_CATEGORIES).name(gpus) == expected


def test_custom_categories_and_index() -> None:
    cats = Categories.from_mapping({"S": 1, "M": 9, "L": 17})
    assert len(cats) == 3
    assert [cats.index(g) for g in (1, 8, 9, 16, 17, 99)] == [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize(
    "spec",
    [
        DEFAULT_CATEGORIES,
        # the category sets of the admission task configs
        {"S": 1, "M": 2, "L": 4, "XL": 8},
        {"S": 1, "M": 2, "L": 8, "XL": 16},
        {"S": 1, "M": 4, "L": 8, "XL": 16},
        {"S": 1, "M": 5, "L": 9, "XL": 17},
    ],
)
def test_memoized_category_index_matches_bisect(spec: dict[str, int]) -> None:
    cats = Categories.from_mapping(spec)
    for _ in range(2):  # the second pass reads the cache
        assert [cats.index(g) for g in range(129)] == [bisect_left(cats.bounds, g) for g in range(129)]
    assert cats == Categories.from_mapping(spec) and hash(cats) == hash(Categories.from_mapping(spec))
    assert "_index_cache" not in repr(cats)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({}, "non-empty mapping"),
        ({"S": 2, "L": 16}, "must start at 1"),  # first must be 1
        ({"S": 1, "M": 9, "L": 9}, "greater than the previous"),  # not strictly ascending
        ({"S": 1, "M": 9, "L": 4}, "greater than the previous"),
        ({"S": 0, "L": 9}, "greater than the previous"),
        ({"S": 1, "L": 2.5}, "greater than the previous"),
        ({"S": 1, "L": None}, "greater than the previous"),  # null is no longer allowed
    ],
)
def test_invalid_categories_rejected(spec: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Categories.from_mapping(spec)


# ---------------------------------------------------------------- maths


def test_p90_nearest_rank() -> None:
    assert p90([]) == 0.0
    assert p90([5.0]) == 5.0
    assert p90([float(i) for i in range(1, 11)]) == 9.0  # ceil(0.9 * 10) = 9th value
    assert p90([30.0, 10.0, 20.0]) == 30.0  # ceil(0.9 * 3) = 3rd value


def test_weighted_jain() -> None:
    assert weighted_jain([4, 4, 4], [1, 1, 1]) == pytest.approx(1.0)
    assert weighted_jain([1, 2, 8], [1, 2, 8]) == pytest.approx(1.0)
    assert weighted_jain([4, 0, 0], [1, 1, 1]) == pytest.approx(1 / 3)
    assert weighted_jain([0, 0, 0], [1, 1, 1]) == 1.0


def test_weighted_jain_per_job() -> None:
    # 2 jobs with equal shares -> Jain index is 1.0
    # Pending: 1 S job with 8 GPUs, candidate: 8 GPUs (S), weights: [0.1, 0.1, 0.8] -> shares [80, 80]
    assert weighted_jain_per_job([(8, 0.0)], 8, [0.1, 0.1, 0.8], SML) == pytest.approx(1.0)
    # Single job -> Jain index is 1.0
    assert weighted_jain_per_job([], 4, [0.1, 0.1, 0.8], SML) == pytest.approx(1.0)
    # Shares 80 and 30 -> (110)^2 / (2 * (6400 + 900)) = 12100 / 14600 ≈ 0.828767
    assert weighted_jain_per_job([(8, 0.0)], 24, [0.1, 0.1, 0.8], SML) == pytest.approx(12100 / 14600)


def _jain_per_job_in_one_list(pending_jobs, candidate_gpus, weights, categories) -> float:
    """The formula from before the queue's part was split out: all shares in one list, summed with sum()."""
    gpus = [item[0] if isinstance(item, (tuple, list)) else item for item in pending_jobs] + [candidate_gpus]
    shares = []
    for g in gpus:
        w = weights[categories.index(g)] if weights else 1.0
        shares.append(g / w if w > 0 else g / 1e-12)
    sum_squares = sum(s * s for s in shares)
    if sum_squares == 0:
        return 1.0
    return min(1.0, sum(shares) ** 2 / (len(shares) * sum_squares))


def test_jain_from_the_queue_part_is_the_same_float_as_one_list_of_all_shares() -> None:
    # Exact equality, not approx: the policy's choices and the details JSON must not change. sum() is compensated
    # since Python 3.12, so "sum of the queue + the size's share" would round differently in about 15% of cases.
    rng = random.Random(0)
    for _ in range(300):
        weights = rng.choice([[], [0.0, 0.3, 0.7], [rng.random() for _ in range(3)]])  # empty, a 0 weight, random
        pending = [  # tuples and plain ints, CPU-only jobs (0 GPUs) included
            rng.choice([rng.randint(0, 40), (rng.randint(0, 40), 0.0)]) for _ in range(rng.randint(0, 200))
        ]
        queue = _admission_fairness.queue_shares(pending, weights, SML)
        for gpus in (0, 1, 2, 3, 8, 16, 32, 64):
            expected = _jain_per_job_in_one_list(pending, gpus, weights, SML)
            assert weighted_jain_per_job(pending, gpus, weights, SML) == expected
            assert _admission_fairness.jain_with_candidate(queue, gpus, weights, SML) == expected


# ---------------------------------------------------------------- weights


def test_dormant_until_threshold_crossed() -> None:
    policy = JainFairThrResize(
        base_threshold_s=100.0, categories=SML, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS
    )
    pending = [(16, 0.0)]  # one M job (9-16 GPUs -> threshold 16 * 100) submitted at t=0
    assert policy.admit(1600.0, 0, 2, 50.0, pending, [], _anything) == (2, 50.0)  # p90 1600 is not > 1600
    assert not policy.policy_action_enabled
    policy.admit(1601.0, 1, 2, 50.0, pending, [], _anything)  # refreshed at every admit: 1601 > 1600
    assert policy.policy_action_enabled
    assert policy.dominant_category == "M"


def test_threshold_grows_with_the_category_upper_gpu_bound() -> None:
    # default categories: XS 1-2, S 3-8, M 9-16, L 17-32, XL > 32
    policy = JainFairThrResize(base_threshold_s=10.0, job_specs=_TRACE_SPECS)
    assert [policy.threshold_s(i) for i in range(5)] == [20.0, 80.0, 160.0, 320.0, 640.0]


def test_weights_are_epsilon_smoothed() -> None:
    policy = JainFairThrResize(base_threshold_s=10.0, categories=SML, job_specs=_TRACE_SPECS)
    # S job waited 100 s, M job 300 s, L job 600 s; the same epsilon (base_threshold_s = 10) for every category
    # Smoothed: S = 100+10=110, M = 300+10=310, L = 600+10=610; sum = 1030
    # Weights = [110/1030, 310/1030, 610/1030]
    policy.check_hol_blocking(1000.0, [(24, 400.0), (12, 700.0), (4, 900.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"
    assert policy.weights == pytest.approx([110 / 1030, 310 / 1030, 610 / 1030])


def test_category_without_waiting_jobs_gets_positive_smoothed_weight() -> None:
    # default 5 categories: XS, S, M, L, XL
    policy = JainFairThrResize(base_threshold_s=10.0, job_specs=_TRACE_SPECS)
    policy.check_hol_blocking(100.0, [(4, 0.0)])  # only an S job waits (wait 100 s)
    # epsilon = base_threshold_s = 10 for every category; S smoothed = 100+10 = 110, others = 10; sum = 150
    # All weights remain strictly positive
    assert all(w > 0 for w in policy.weights)
    assert policy.weights == pytest.approx([10 / 150, 110 / 150, 10 / 150, 10 / 150, 10 / 150])


def test_weights_refresh_at_every_call() -> None:
    policy = JainFairThrResize(base_threshold_s=10.0, categories=SML, job_specs=_TRACE_SPECS)
    policy.check_hol_blocking(100.0, [(4, 0.0)])  # S waits 100 s
    assert policy.weights == pytest.approx([110 / 130, 10 / 130, 10 / 130])
    policy.check_hol_blocking(101.0, [(24, 0.0)])  # L waits 101 s
    assert policy.weights == pytest.approx([10 / 131, 10 / 131, 111 / 131])


# ---------------------------------------------------------------- re-sizing


def _on(weights: list[float], categories: Categories = SML) -> JainFairThrResize:
    policy = JainFairThrResize(categories=categories, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS)
    policy.policy_action_enabled = True
    policy.weights = weights
    policy.check_starvation = lambda *args, **kwargs: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return policy


def test_sizes_job_to_balance_pending_queue_shares() -> None:
    # Weights [.1, .1, .8]; pending holds 8 S-GPUs (share = 8 / 0.1 = 80).
    # A 12-GPU job arrives (candidates 1..24).
    # Candidate g=8 (S) gives share = 8 / 0.1 = 80 -> shares [80, 80], Jain = 1.0 (perfect balance).
    policy = _on([0.1, 0.1, 0.8])
    assert policy.admit(1.0, 7, 12, 100.0, pending=[(8, 0.0)], running=[9], feasible=_anything) == (8, 150.0)
    assert policy.resizes[7] == Resize(12, 100.0, 8, 150.0)


def test_target_gpu_and_capped_reason() -> None:
    # Pending 1 L job of 32 GPUs (weight 0.6); arriving job has 10 GPUs.
    # At g=32 (L) both jobs have the same share (Jain 1.0), so the target is 32. The 2x cap allows at most 20 GPUs,
    # and the largest candidate under it is 16 -> growth_limit.
    policy = _on([0.5, 0.5, 0.6])
    assert policy.admit(1.0, 0, 10, 100.0, [(32, 0.0)], [8, 9], _anything)[0] == 16
    assert policy.target_gpus[0] == 32 and policy.capped_reasons[0] == "growth_limit"
    assert policy.best_gpus[0] == 16
    assert policy.best_nodes[0] >= 1

    # A target under the request is capped when shrinking is off.
    shrink = _on([1 / 3, 1 / 3, 1 / 3])
    shrink.allow_shrink = False
    assert (shrink._capped_reason(0, 20, 8), shrink._capped_reason(0, 20, 20)) == ("no_shrink", "none")

    # Nothing limits a job that reaches its target.
    free = _on([1 / 3, 1 / 3, 1 / 3])
    assert free.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)[0] == 8
    assert (free.target_gpus[0], free.capped_reasons[0]) == (8, "none")


def test_never_grows_beyond_the_cluster_capacity() -> None:
    # Pending L job of 48 GPUs (weight 0.01) and no growth limit. A 10-GPU M job (weight 0.98) would grow to 64 (the
    # largest request) with a capacity of 64; with a capacity of 40 it stops at 32.
    policy = _on([0.01, 0.98, 0.01])
    policy.max_growth_factor = -1
    policy.cluster_capacity_gpus = 40
    assert policy.admit(1.0, 0, 10, 100.0, [(48, 0.0)], [8, 9], _anything)[0] == 32
    # A job above the capacity is rejected.
    with pytest.raises(ValueError, match="exceed cluster capacity"):
        policy.admit(1.0, 1, 50, 100.0, [], [8, 9], _anything)


def test_shrink_limit_keeps_a_share_of_the_request() -> None:
    # Same queue as test_shrinks_job_and_stretches_duration, whose fairest size for the 20-GPU job is 8. A 4x limit
    # gives a floor of ceil(20 / 4) = 5, so 8 is still allowed. A 2x limit gives a floor of 10, so the job keeps 16,
    # the fairest size left, and the limit is recorded as what capped it.
    loose = _on([1 / 3, 1 / 3, 1 / 3])
    loose.max_shrink_factor = 4
    assert loose.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)[0] == 8
    assert loose.capped_reasons[0] == "none"

    tight = _on([1 / 3, 1 / 3, 1 / 3])
    tight.max_shrink_factor = 2
    assert tight.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)[0] == 16
    assert (tight.target_gpus[0], tight.capped_reasons[0]) == (8, "shrink_limit")


@pytest.mark.parametrize(
    ("allow_shrink", "factor", "gpus", "floor"),
    [(True, -1, 32, 1), (True, 4, 32, 8), (True, 4, 12, 3), (True, 4, 2, 1), (True, 1, 32, 32), (False, 4, 32, 32)],
)
def test_shrink_floor(allow_shrink: bool, factor: int, gpus: int, floor: int) -> None:
    policy = JainFairThrResize(
        categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS, allow_shrink=allow_shrink,
        max_shrink_factor=factor,
    )
    assert policy._floor(0, gpus) == floor


@pytest.mark.parametrize("factor", [0, -2])
def test_shrink_factor_must_be_minus_one_or_at_least_one(factor: int) -> None:
    with pytest.raises(ValueError, match="max_shrink_factor"):
        JainFairThrResize(
            categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS, max_shrink_factor=factor
        )


def test_shrinks_job_and_stretches_duration() -> None:
    # Equal weights; pending holds one 8-GPU S job (share = 24). A 20-GPU job arrives.
    # Shrunk to 8 GPUs -> share 24 -> Jain = 1.0. Duration scales inversely: 100 s * 20/8 = 250 s.
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (8, 250.0)
    assert policy.resizes[0] == Resize(20, 100.0, 8, 250.0)


def test_unchanged_job_is_not_recorded() -> None:
    policy = _on([1.0, 0.0, 0.0])  # a single weighted category: every candidate scores 1.0 -> tie -> keep
    assert policy.admit(1.0, 0, 4, 10.0, [], [], _anything) == (4, 10.0)
    assert policy.resizes == {}


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="base_threshold_s"):
        JainFairThrResize(base_threshold_s=0)
    with pytest.raises(ValueError, match="base_threshold_s"):
        JainFairHold(base_threshold_s=0)


def test_queue_snapshot_includes_job_id_hash() -> None:
    policy = JainFairThrResize(
        categories=SML,
        job_specs={
            10: {"job_id": "job-hash-123", "gpus": 8},
            20: {"job_id": "job-hash-456", "gpus": 16},
        },
    )
    # Pending tuples formatted as (gpus, submit_s, overtaken, job_idx)
    pending = [(8, 10.0, 2, 10), (16, 20.0, 0, 20)]
    snapshot = policy._queue_snapshot(100.0, pending)
    assert snapshot == [
        ("job-hash-123", 8, 90.0, 2),
        ("job-hash-456", 16, 80.0, 0),
    ]


def test_queue_snapshot_under_fcfs_counts_hol_blocked_jobs() -> None:
    policy = JainFairThrResize(categories=SML, job_specs=_TRACE_SPECS)
    pending = [(8, 10.0, 0, 10), (16, 20.0, 0, 20), (4, 30.0, 0, 30)]
    snapshot = policy._queue_snapshot(100.0, pending, is_backfill=False)
    assert [entry[3] for entry in snapshot] == [2, 1, 0]  # jobs queued behind each one


# ---------------------------------------------------------------- job-halt unit tests


def test_halt_admission_dormant_and_tracking() -> None:
    policy = JainFairHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS
    )
    assert not policy.should_halt(2, 4)  # dormant: nothing is held before the starvation check
    # S job waited 100 s, M job 300 s, L job 600 s -> L is dominant starved (share 0.6 >= 0.5)
    policy.check_hol_blocking(1000.0, [(24, 400.0), (12, 700.0), (4, 900.0)])
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"

    # Halt and release buffer
    policy.halt((2, 1000.0, 4, 50.0), 1000.0)
    assert 2 in policy.halted_indices
    assert policy.halted_at_s[2] == 1000.0
    assert policy.halted_by[2] == "L"
    assert len(policy.halted_queue) == 1
    assert policy.release_halted(1000.0) == []  # held back while the policy action is enabled
    policy.policy_action_enabled = False
    released = policy.release_halted(1001.0)
    assert len(released) == 1
    assert len(policy.halted_queue) == 0


# ---------------------------------------------------------------- kernels


@pytest.mark.parametrize(
    "policy_class",
    [
        JainFairThrResize,
        JainFairThrResizeCountPenalty,
        JainFairOomResize,
        JainFairOomResizeCountPenalty,
    ],
)
def test_admit_never_picks_a_size_the_engine_cannot_place(policy_class: type[JainFairThrResize]) -> None:
    # Same queue as test_sizes_job_to_balance_pending_queue_shares, where 8 GPUs is the fairest size. When the engine
    # says 8 GPUs can never start (e.g. above the VC quota), the job keeps its 12 GPUs, the next fairest size.
    policy = policy_class(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS)
    policy.policy_action_enabled = True
    policy.weights = [0.1, 0.1, 0.8]
    policy.check_starvation = lambda *args, **kwargs: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda *args, **kwargs: None  # type: ignore[method-assign]
    assert policy.admit(1.0, 7, 12, 100.0, pending=[(8, 0.0)], running=[9], feasible=lambda g: g != 8) == (12, 100.0)
    assert 7 not in policy.resizes


# ---------------------------------------------------------------- one policy per VC (vc_queues)


def test_for_queue_copies_share_the_per_job_records_but_not_the_starvation_state() -> None:
    parent = JainFairThrResize(cluster_capacity_gpus=16, job_specs=_TRACE_SPECS)
    copy_a, copy_b = parent.for_queue("vc_a"), parent.for_queue("vc_b")
    assert copy_a.resizes is parent.resizes is copy_b.resizes
    assert copy_a.jain_index is parent.jain_index and copy_a.best_gpus is parent.best_gpus
    assert copy_a.weights is not parent.weights and copy_a._request_memo is not parent._request_memo
    copy_a.policy_action_enabled = True
    assert not parent.policy_action_enabled and not copy_b.policy_action_enabled


def test_for_queue_hold_copies_share_halted_records_and_keep_their_own_halted_queue() -> None:
    parent = JainFairHold(job_specs=_TRACE_SPECS)
    copy = parent.for_queue("vc_a")
    assert copy.halted_indices is parent.halted_indices and copy.halted_at_s is parent.halted_at_s
    assert copy.halted_by is parent.halted_by and copy.released_at_s is parent.released_at_s
    assert copy.halted_queue is not parent.halted_queue


# ---------------------------------------------------------------- recommendation service integration helpers


def _admit_job0(policy: JainFairThrResize) -> tuple[int, float]:
    return policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything)


# ---------------------------------------------------------------- queue_gputime rounding residue


def test_resized_job_widens_its_node_count_until_it_places() -> None:
    from admission_policies import resized_nodes

    empty = [8] * 8
    assert resized_nodes(4, 64, empty) == 8  # 64 GPUs over 4 nodes would need 16 per node
    assert resized_nodes(4, 16, empty) == 4  # a request that already places is kept
    assert resized_nodes(4, 2, empty) == 2  # never more nodes than GPUs
    assert resized_nodes(1, 12, empty) == 2  # 12 GPUs on one node would need 12 per node
    assert resized_nodes(1, 12, [4, 8, 8]) == 2  # heterogeneous: shares 6+6 fit the two 8-GPU nodes
    assert resized_nodes(1, 100, [8, 8]) == 2  # homogeneous: never more than every node
    assert resized_nodes(1, 100, [4, 8]) == 1  # heterogeneous and nothing places: the starting value is kept


# ---------------------------------------------------------------- recommendation service integration


def test_service_recommendation_applied() -> None:
    from admission_policies.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0, est_duration_linear_s=500.0)

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    assert _admit_job0(policy) == (4, 321.0)
    assert len(calls) == 1
    req = calls[0]
    assert req.job_id == "j0"
    assert req.orig_gpus == 20
    assert req.target_gpus == 8  # the policy's constrained choice (best) is passed as the size to estimate
    assert policy.recommendation_used == {0}
    assert policy.recommendation_source[0] == "service"
    assert policy.recommendation_linear_estimates[0] == 500.0


def test_service_answer_that_can_never_start_keeps_the_job_size() -> None:
    from admission_policies.recommender import Recommendation as ServiceRecommendation

    def mock_recommend(_req):
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0, est_duration_linear_s=500.0)

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    # The service answers 4 GPUs, but 4 GPUs can never start (e.g. above the VC quota): the job keeps its 20 GPUs
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], lambda g: g != 4) == (20, 100.0)
    assert policy.recommendation_fallback_reason[0] == "infeasible-size"
    assert 0 not in policy.resizes


def test_service_recommendation_none_skips_resize() -> None:
    calls = []

    def mock_recommend(req):
        calls.append(req)
        return None

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    # No recommendation from the service: job is left unchanged
    assert _admit_job0(policy) == (20, 100.0)
    assert len(calls) == 1
    assert policy.resizes == {}
    assert policy.resize_skipped == {0}
    assert policy.recommendation_source[0] == "fallback"
    assert policy.recommendation_fallback_reason[0] == "no-recommendation"


class _SizingClient:
    """A recommendation client without HTTP: /policies/jain-fair answers ``best`` (None: no valid size),
    /predictions/duration a duration."""

    def __init__(self, best: object | None) -> None:
        self.best = best
        self.last_fallback_reason: str | None = None
        self.duration_requests: list = []

    def recommend_jain_fair(self, request: object) -> object | None:
        self.last_fallback_reason = None if self.best is not None else "no-valid-size"
        return self.best

    def predict_duration(self, request):  # noqa: ANN001, ANN201
        from admission_policies.recommender import Recommendation as ServiceRecommendation

        self.duration_requests.append(request)
        return ServiceRecommendation(gpus=request.target_gpus, nodes=1, duration_s=321.0)


def _policy_with_sizing_client(client: _SizingClient) -> JainFairThrResize:
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = client.predict_duration
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    return policy


@pytest.mark.parametrize(
    ("throughput", "orig_throughput", "sent"),
    [
        (12.5, 40.0, 40.0),  # both known: both go to /predictions/duration
        (12.5, None, None),  # the original's is unknown: /predictions/duration looks it up
        # the new size's is unknown: /predictions/duration looks up both, so they come from the same values
        (None, 40.0, None),
    ],
)
def test_duration_request_carries_the_original_throughput_from_the_same_recommend_answer(
    throughput: float | None, orig_throughput: float | None, sent: float | None
) -> None:
    from admission_policies.recommender import BestCandidate

    client = _SizingClient(BestCandidate(4, 1, throughput, 0.9, 0.0, orig_throughput=orig_throughput))
    policy = _policy_with_sizing_client(client)
    assert _admit_job0(policy) == (4, 321.0)
    (request,) = client.duration_requests
    assert (request.target_gpus, request.new_throughput, request.orig_throughput) == (4, throughput, sent)


def test_no_valid_size_from_recommend_keeps_the_job_and_records_the_skip() -> None:
    from admission_policies.recommender import BestCandidate

    # The service checks the sizes (e.g. against the job's minimum GPUs) and finds none valid: the job keeps its 20 GPUs
    # instead of the fairest size, and /predictions/duration is never asked.
    client = _SizingClient(None)
    policy = _policy_with_sizing_client(client)
    policy.queue_snapshots = []  # what enable_queue_snapshots does
    assert _admit_job0(policy) == (20, 100.0)
    assert client.duration_requests == []
    assert policy.resizes == {}
    assert policy.resize_skipped == {0}
    assert policy.recommendation_source[0] == "fallback"
    assert policy.recommendation_fallback_reason[0] == "no-valid-size"
    assert [queued[1] for queued in policy.queue_job_gpus[0]] == [8]  # the queue is recorded for the details JSON
    # The next sizing of the job starts clean: with an answer it is resized as usual
    client.best = BestCandidate(4, 1, 12.5, 0.9, 0.0)
    assert _admit_job0(policy) == (4, 321.0)
    assert policy.resize_skipped == set() and 0 not in policy.recommendation_fallback_reason


def test_hold_does_not_hold_a_job_the_service_has_no_size_for() -> None:
    client = _SizingClient(None)
    policy = JainFairHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, service_recommend_fn=client.predict_duration,
        job_specs=_TRACE_SPECS,
    )
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy._queue_at_check = [(8, 0.0)]
    assert policy.should_halt(0, 20) is False
    assert client.duration_requests == []


def _hold_policy_with_service(answer_gpus: int | None, calls: list) -> JainFairHold:
    from admission_policies.recommender import Recommendation as ServiceRecommendation

    def mock_recommend(req):
        calls.append(req)
        return None if answer_gpus is None else ServiceRecommendation(gpus=answer_gpus, nodes=1, duration_s=321.0)

    policy = JainFairHold(
        base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=64, service_recommend_fn=mock_recommend,
        job_specs=_TRACE_SPECS,
    )
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy._queue_at_check = [(8, 0.0)]  # as in `_admit_job0`: the policy's own choice for the 20-GPU job is 8, so it asks the service
    return policy


@pytest.mark.parametrize(("answer", "held"), [(4, True), (32, True), (20, False), (None, False)])
def test_hold_asks_the_recommender_and_holds_a_job_whose_size_would_change(answer: int | None, held: bool) -> None:
    # The service's answer decides: a smaller (4) or a larger (32) size than the 20 GPUs asked holds the job, the same
    # size (20) or no answer (jain-fair-thr-resize would skip the resize) lets it in. The job is never resized.
    calls: list = []
    policy = _hold_policy_with_service(answer, calls)
    assert policy.should_halt(0, 20) is held
    assert len(calls) == 1 and calls[0].orig_gpus == 20
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12], _anything) == (20, 100.0)
    assert policy.resizes == {}


def test_memoization_same_request_calls_once() -> None:
    from admission_policies.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0)

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 20, 1, 100.0)}

    assert _admit_job0(policy) == (4, 321.0)
    assert len(calls) == 1

    # Second admit with the exact same request uses the memo
    assert _admit_job0(policy) == (4, 321.0)
    assert len(calls) == 1


def test_changed_target_triggers_new_request() -> None:
    from admission_policies.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        if req.target_gpus == 8:
            return ServiceRecommendation(gpus=6, nodes=1, duration_s=300.0)
        return ServiceRecommendation(gpus=16, nodes=2, duration_s=150.0)

    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS)
    policy.policy_action_enabled = True
    policy.check_starvation = lambda now, pending: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda now, pending: None  # type: ignore[method-assign]
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 4, 1, 100.0)}

    # First state: pending 8 S GPUs (share 80) -> arriving 12-GPU job shrinks to 8 (target 8)
    policy.weights = [0.1, 0.1, 0.8]
    policy.job_specs = {0: _valid_job_spec("j0", 12, 1, 100.0)}
    res1 = policy.admit(1.0, 0, 12, 100.0, [(8, 0.0)], [10], _anything)
    assert res1 == (6, 300.0)
    assert len(calls) == 1
    assert calls[0].target_gpus == 8

    # Second state: pending 24 L GPUs (share 40) -> arriving 10-GPU job grows. The 2x growth limit allows at most
    # 20 GPUs, so the target is 16 (the largest candidate under it).
    policy.weights = [0.5, 0.5, 0.6]
    policy.job_specs = {0: _valid_job_spec("j0", 10, 1, 100.0)}
    res2 = policy.admit(2.0, 0, 10, 100.0, [(24, 0.0)], [9], _anything)
    assert res2 == (16, 150.0)
    assert len(calls) == 2
    assert calls[1].target_gpus == 16 and calls[0].target_gpus == 8


def test_flip_between_up_and_down_triggers_new_request() -> None:
    from admission_policies.recommender import Recommendation as ServiceRecommendation

    calls = []

    def mock_recommend(req):
        calls.append(req)
        return ServiceRecommendation(gpus=8, nodes=1, duration_s=100.0)

    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=64, job_specs=_TRACE_SPECS)
    policy.policy_action_enabled = True
    policy.check_starvation = lambda now, pending: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda now, pending: None  # type: ignore[method-assign]
    policy.service_recommend_fn = mock_recommend
    policy.job_specs = {0: _valid_job_spec("j0", 12, 1, 100.0)}

    # State 1: pending 8 S GPUs (share 80) -> shrink from 12 to 8 (down)
    policy.weights = [0.1, 0.1, 0.8]
    policy.admit(1.0, 0, 12, 100.0, [(8, 0.0)], [12, 20], _anything)
    assert len(calls) == 1
    assert (calls[0].orig_gpus, calls[0].target_gpus) == (12, 8)

    # State 2: pending 24 L GPUs (share 40) -> grow from 10 to 24 (up)
    policy.weights = [0.5, 0.5, 0.6]
    policy.job_specs = {0: _valid_job_spec("j0", 10, 1, 100.0)}
    policy.admit(2.0, 0, 10, 100.0, [(24, 0.0)], [9], _anything)
    assert len(calls) == 2
    assert calls[1].orig_gpus == 10 and calls[1].target_gpus > 10


def test_hol_blocked_per_category_computes_queue_depth_behind() -> None:
    from admission_policies.base import BaseAdmission

    admission = BaseAdmission()
    # pending: (gpus, submit_s)
    # index 0: 32 GPUs (L), 4 jobs behind it
    # index 1: 4 GPUs (S), 3 jobs behind it
    # index 2: 4 GPUs (S), 2 jobs behind it
    # index 3: 2 GPUs (XS), 1 job behind it
    # index 4: 2 GPUs (XS), 0 jobs behind it
    pending = [(32, 0.0), (4, 1.0), (4, 2.0), (2, 3.0), (2, 4.0)]
    blocked = admission._hol_blocked_per_category(pending)
    # categories: XS(0), S(1), M(2), L(3), XL(4)
    # XS: [1.0, 0.0] -> p90 is 1.0
    # S: [3.0, 2.0] -> p90 is 3.0
    # M: [] -> 0.0
    # L: [4.0] -> p90 is 4.0
    # XL: [] -> 0.0
    assert blocked[admission.categories.index(32)] == 4.0
    assert blocked[admission.categories.index(4)] == 3.0
    assert blocked[admission.categories.index(2)] == 1.0
    assert blocked[admission.categories.index(12)] == 0.0


def test_fcfs_starvation_with_trigger_hol_blocked_jobs() -> None:
    from admission_policies.base import BaseAdmission

    # Category S (4 GPUs, upper bound 8, threshold_s = 10 * 8 = 80s)
    # When now=200, submit=0: wait=200 > 80.
    pending_few = [(4, 0.0), (2, 10.0)]  # only 1 job behind S
    pending_many = [(4, 0.0), (2, 1.0), (2, 2.0), (2, 3.0), (2, 4.0)]  # 4 jobs behind S

    # When trigger_hol_blocked_jobs is None (default), 1 job behind is enough
    adm_default = BaseAdmission(trigger_hol_blocked_jobs=None)
    adm_default.check_hol_blocking(now=200.0, pending=pending_few)
    assert adm_default.policy_action_enabled is True

    # When trigger_hol_blocked_jobs is 3, pending_few (1 job behind) does NOT trigger
    adm_gated = BaseAdmission(trigger_hol_blocked_jobs=3)
    adm_gated.check_hol_blocking(now=200.0, pending=pending_few)
    assert adm_gated.policy_action_enabled is False

    # But pending_many (4 jobs behind) DOES trigger
    adm_gated.check_hol_blocking(now=200.0, pending=pending_many)
    assert adm_gated.policy_action_enabled is True


def test_hol_blocking_requires_dominant_share() -> None:
    from admission_policies.base import BaseAdmission

    # Waits at now=1000: L (24 GPUs) 900 s, M (12 GPUs) 800 s, S (4 GPUs) 100 s. Thresholds: S 80 s, M 160 s, L 320 s.
    # Shares of the waiting: L 50%, M ~44%, S ~6%. S exceeds its threshold but holds too little of the waiting.
    pending = [(24, 100.0), (12, 200.0), (4, 900.0), (4, 900.0)]
    policy = BaseAdmission(base_threshold_s=10.0, categories=SML, dominant_share=0.5)
    policy.check_hol_blocking(now=1000.0, pending=pending)
    assert policy.policy_action_enabled
    assert policy.dominant_category == "L"  # the only category holding >= dominant_share of the waiting

    # No category holds 100% of the waiting: the action stays off
    policy = BaseAdmission(base_threshold_s=10.0, categories=SML, dominant_share=1.0)
    policy.check_hol_blocking(now=1000.0, pending=pending)
    assert not policy.policy_action_enabled
    assert policy.dominant_category is None

    # Without any category over its threshold the action stays off
    policy.check_hol_blocking(now=10.0, pending=pending)
    assert not policy.policy_action_enabled
    assert policy.dominant_category is None


def test_continuous_keeps_the_action_on_without_a_starved_category() -> None:
    from admission_policies.base import BaseAdmission

    # Two S jobs (threshold 10 * 8 = 80 s). At t=20 they waited 20 s and 10 s, so no category is starved.
    pending = [(4, 0.0), (2, 10.0)]
    policy = BaseAdmission(base_threshold_s=10.0, categories=SML, continuous=True)
    assert policy.policy_action_enabled  # on before the first arrival too
    policy.check_hol_blocking(now=20.0, pending=pending)
    assert policy.policy_action_enabled
    assert policy.dominant_category is None
    policy.check_starvation(now=20.0, pending=pending)
    assert policy.policy_action_enabled

    # The dominant category is still recorded once S is starved (1000 s > 80 s, all of the waiting)
    policy.check_hol_blocking(now=1000.0, pending=pending)
    assert policy.policy_action_enabled
    assert policy.dominant_category == "S"


def _oom_only_policy(
    client: object | None, job_specs: dict | None = None, cls: type[JainFairThrResize] | None = None
) -> JainFairThrResize:
    from admission_policies import JainFairOomResize

    policy = (cls or JainFairOomResize)(
        categories=SML, cluster_capacity_gpus=1 << 20, recommend=getattr(client, "predict_duration", None),
        job_specs=job_specs or {**_TRACE_SPECS, 0: _valid_job_spec("j0"), 1: _valid_job_spec("j1")},
    )
    policy.policy_action_enabled = True
    policy.weights = [1 / 3, 1 / 3, 1 / 3]
    policy.check_starvation = lambda *args, **kwargs: None  # type: ignore[method-assign]
    policy.check_hol_blocking = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return policy


# A 20-GPU job with 8 GPUs pending and equal weights. By fairness alone it gets 8 GPUs (Jain 1.0), then 16 (0.9),
# 20 (0.84) and 32 (0.74). The growth limit (2x) caps it at 40 GPUs.
def test_jain_fair_oom_resize_without_a_minimum_sizes_by_fairness_alone() -> None:
    assert _admit_job0(_oom_only_policy(None)) == (8, 250.0)  # no service
    client = _FairestClient(None)  # the service knows no minimum
    policy = _oom_only_policy(client)
    assert _admit_job0(policy) == (8, 250.0)  # /predictions/duration has no estimate either: rescaled linearly
    assert policy.min_gpus == {0: None} and policy.recommendation_source[0] == "service"
    assert [r.target_gpus for r in client.duration_requests] == [8]


@pytest.mark.parametrize("cls", [JainFairOomResize, JainFairOomResizeCountPenalty])
def test_jain_fair_oom_resize_drops_the_sizes_below_the_minimum_and_takes_the_duration_from_the_service(
    cls: type[JainFairThrResize],
) -> None:
    client = _FairestClient(16, duration_s=150.0)
    policy = _oom_only_policy(client, cls=cls)
    assert _admit_job0(policy) == (16, 150.0)  # the fairest size at or above 16 GPUs
    (sizing,) = client.requests
    assert (sizing.training["model_name"], sizing.orig_gpus) == ("granite-3.1-8b-instruct", 20)
    # all the sizes up to the growth limit: the service drops the ones below the minimum
    assert [gpus for gpus, _ in sizing.candidates] == [1, 2, 4, 8, 16, 20, 32]
    (request,) = client.duration_requests
    # The fairest rule gives no throughputs, so none are sent: /predictions/duration looks them up for both sizes
    assert (request.orig_gpus, request.target_gpus) == (20, 16)
    assert (request.new_throughput, request.orig_throughput) == (None, None)
    assert policy.min_gpus == {0: 16}
    assert policy.capped_reasons[0] == "below_min_gpus"  # fairness alone would give 8 GPUs
    assert policy.recommendation_source[0] == "service" and policy.recommendation_used == {0}


def test_jain_fair_oom_resize_rescales_linearly_when_the_service_has_no_duration() -> None:
    assert _admit_job0(_oom_only_policy(_FairestClient(16))) == (16, 125.0)  # 100 s * 20 / 16


def test_jain_fair_oom_resize_drops_the_jobs_own_size_below_the_minimum() -> None:
    # 20 GPUs is fairer than 32, but below the minimum: the job grows to 32 GPUs
    assert _admit_job0(_oom_only_policy(_FairestClient(32))) == (32, 62.5)


@pytest.mark.parametrize(("client", "reason"), [
    (_FairestClient(64), "no-valid-size"),  # no size between the minimum and the growth limit (40 GPUs)
    (_FairestClient(4, fails=True), "unavailable"),  # the request failed: no size is used without the check
    (_FairestClient(4, duration_fails=True), "unavailable"),  # /predictions/duration failed: as in jain-fair-thr-resize
])
def test_jain_fair_oom_resize_keeps_the_job_when_no_size_is_left_or_the_request_fails(
    client: _FairestClient, reason: str
) -> None:
    policy = _oom_only_policy(client)
    assert _admit_job0(policy) == (20, 100.0)
    assert policy.resizes == {} and policy.resize_skipped == {0}
    assert (policy.recommendation_source[0], policy.recommendation_fallback_reason[0]) == ("fallback", reason)
    # the minimum is kept for the details JSON, also when no size is left
    assert policy.min_gpus == {0: None if client.fails else client.minimum}


def test_jain_fair_oom_resize_does_not_ask_without_the_training_fields() -> None:
    incomplete = _valid_job_spec("j0")
    del incomplete["metadata"]["metadata.batch_size"]
    client = _FairestClient(16)
    client.last_min_gpus = 16  # left by an earlier job
    policy = _oom_only_policy(client, {**_TRACE_SPECS, 0: incomplete})
    assert _admit_job0(policy) == (8, 250.0)
    assert client.requests == [] and policy.min_gpus == {0: None}


def test_policy_without_the_gpus_of_any_job_is_rejected_at_the_start() -> None:
    with pytest.raises(ValueError, match="job_specs must give the GPUs of at least one job"):
        JainFairThrResize(categories=SML)


def test_candidates_are_powers_of_two_up_to_the_largest_request_in_the_trace() -> None:
    from admission_policies import JainFairOomResize

    specs = {0: {"gpus": 2}, 1: {"gpus": 24}}
    for cls in (JainFairThrResize, JainFairOomResize):
        policy = cls(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=specs)
        assert policy._candidate_gpus(0, 4) == [1, 2, 4, 8, 16]  # 32 is above the largest request (24)
        assert policy._candidate_gpus(0, 6) == [1, 2, 4, 6, 8, 16]  # the job's own size is always a candidate


def test_candidates_stop_at_the_largest_request_of_the_job_vc() -> None:
    specs = {0: {"gpus": 4, "vc": "a"}, 1: {"gpus": 32, "vc": "b"}, 2: {"gpus": 2, "vc": "a"}, 3: {"gpus": 8, "vc": ""}}
    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=specs)
    assert policy._candidate_gpus(2, 2) == [1, 2, 4]  # VC a asks for at most 4 GPUs
    assert policy._candidate_gpus(0, 4) == [1, 2, 4]
    assert policy._candidate_gpus(1, 4) == [1, 2, 4, 8, 16, 32]
    assert policy._candidate_gpus(3, 8) == [1, 2, 4, 8]  # the jobs without a VC form one group
    assert policy.max_requested_gpus == 32


def test_candidates_ignore_the_requests_of_jobs_without_training_metadata() -> None:
    """Such a job is never resized (e.g. an external job without an IBM match), so its size must not widen the candidates."""
    from admission_policies import JainFairOomResize

    no_training = {"gpus": 928, "metadata": {f"metadata.{field}": "" for field in TRAINING_FIELDS}}
    specs = {0: _valid_job_spec("a", orig_gpus=8), 1: _valid_job_spec("b", orig_gpus=64), 2: no_training}
    for cls in (JainFairThrResize, JainFairOomResize):
        policy = cls(categories=SML, cluster_capacity_gpus=1 << 20, job_specs=specs)
        assert policy.max_requested_gpus == 64
        assert policy._candidate_gpus(0, 8) == [1, 2, 4, 8, 16, 32, 64]

    # No job has training metadata, so none is resized: the largest request of all is kept
    policy = JainFairThrResize(categories=SML, cluster_capacity_gpus=1 << 20, job_specs={0: no_training})
    assert policy.max_requested_gpus == 928


@pytest.mark.parametrize(
    ("cls_name", "power"),
    [
        ("JainFairThrResizeCountPenalty", 1),
        ("JainFairThrResizeCountPenaltySquare", 2),
        ("JainFairOomResizeCountPenalty", 1),  # jain-fair-oom-resize-count-penalty: the count penalty weights
    ],
)
def test_count_penalty_weight_is_wait_share_over_count_share(cls_name: str, power: int) -> None:
    cls = getattr(admission_module, cls_name)
    policy = cls(base_threshold_s=10.0, categories=SML, cluster_capacity_gpus=1 << 20, job_specs=_TRACE_SPECS)
    # 3 S jobs and 1 L job pending, all waiting 100 s: the percentile waits are [100, 0, 100] (M is empty)
    policy.check_starvation(100.0, [(2, 0.0, 0)] * 3 + [(24, 0.0, 0)])
    wait_share = [110 / 230, 10 / 230, 110 / 230]  # (wait_c + eps) / (total_wait + K * eps)
    # M has no pending jobs, so it keeps its wait share
    assert policy.weights == pytest.approx(
        [wait_share[0] / (3 / 4) ** power, wait_share[1], wait_share[2] / (1 / 4) ** power]
    )


# ---------------------------------------------------------------- jobs with empty training metadata


def test_only_the_jobs_with_empty_training_metadata_skip_the_service() -> None:
    from admission_policies.recommender import Recommendation as ServiceRecommendation

    calls: list = []

    def mock_recommend(req):
        calls.append(req.job_id)
        return ServiceRecommendation(gpus=4, nodes=1, duration_s=321.0)

    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = mock_recommend
    unmatched = {**_valid_job_spec("unmatched"), "metadata": {**_EMPTY_TRAINING, "metadata.status": "failed"}}
    policy.job_specs = {0: _valid_job_spec("matched"), 1: unmatched}
    assert policy.admit(1.0, 0, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (4, 321.0)
    assert policy.admit(1.0, 1, 20, 100.0, [(8, 0.0)], [12, 20], _anything) == (20, 100.0)
    assert calls == ["matched"] and list(policy.resizes) == [0]


def test_a_job_with_only_some_training_metadata_still_fails() -> None:
    policy = _on([1 / 3, 1 / 3, 1 / 3])
    policy.cluster_capacity_gpus = 64
    policy.service_recommend_fn = _unreachable_service()
    spec = _valid_job_spec()
    spec["metadata"]["metadata.batch_size"] = ""
    policy.job_specs = {0: spec}
    with pytest.raises(ValueError, match="training.batch_size"):
        _admit_job0(policy)
