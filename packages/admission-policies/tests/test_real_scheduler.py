"""Policies outside a simulation (``simulation=False``): they use only the jobs seen so far and ask for no duration."""

from __future__ import annotations

from typing import Any

import pytest
from admission_fakes import _EMPTY_TRAINING, _FairestClient, _valid_job_spec
from alpha_fakes import _AlphaClient, _spec

from admission_policies import AlphaFairThrResize, JainFairHold, JainFairOomResize, JainFairThrResize, Resize


def _anything(_g: int) -> bool:
    return True


class _Scheduler:
    """Adds each job to ``job_specs`` when it arrives, as a real scheduler does, then asks the policy for its size."""

    def __init__(self, policy_class: type = JainFairOomResize, client: Any = None, **kwargs: Any) -> None:
        self.job_specs: dict[int, dict[str, Any]] = {}
        self.client = client or _FairestClient(minimum=None, duration_s=1.0)
        self.policy = policy_class(
            cluster_capacity_gpus=128, node_capacities=[8] * 16, recommend=self.client.predict_duration,
            job_specs=self.job_specs, simulation=False, **{"continuous": True, **kwargs},
        )
        self.by_vc: dict[str, Any] = {}
        self.largest_candidates: list[int] = []  # one per request

    def arrive(self, gpus: int, vc: str = "", duration_s: float | None = None, **spec: Any) -> tuple[int, float | None]:
        idx = len(self.job_specs)
        self.job_specs[idx] = {**_valid_job_spec(f"j{idx}", gpus), "duration_s": None, "vc": vc, **spec}
        policy = self.by_vc.setdefault(vc, self.policy.for_queue(vc)) if vc else self.policy
        answer = policy.admit(float(idx), idx, gpus, duration_s, [], [], _anything)
        if policy._client.requests:  # each VC has its own copy of the fake client
            self.largest_candidates.append(max(gpus for gpus, _ in policy._client.requests[-1].candidates))
        return answer

    def candidates(self) -> list[list[int]]:
        return [[gpus for gpus, _ in request.candidates] for request in self.client.requests]


def test_largest_candidate_is_the_largest_request_seen_so_far() -> None:
    scheduler = _Scheduler()
    for gpus in (4, 16, 2, 6):
        scheduler.arrive(gpus)
    # The first job cannot know of the 16-GPU one. The third still can grow to 16.
    assert scheduler.candidates() == [[1, 2, 4], [1, 2, 4, 8, 16], [1, 2, 4, 8, 16], [1, 2, 4, 6, 8, 16]]


def test_largest_request_is_kept_per_vc() -> None:
    scheduler = _Scheduler()
    for gpus, vc in ((32, "a"), (4, "b"), (2, "a"), (2, "b")):
        scheduler.arrive(gpus, vc)
    assert scheduler.largest_candidates == [32, 4, 32, 4]


def test_jobs_that_arrive_while_the_policy_is_off_count_too() -> None:
    scheduler = _Scheduler(continuous=False)
    assert scheduler.arrive(64) == (64, None)
    assert scheduler.client.requests == []
    assert scheduler.policy.max_requested_gpus_by_vc == {None: 64}


def test_jobs_without_training_metadata_do_not_widen_the_candidates() -> None:
    scheduler = _Scheduler()
    assert scheduler.arrive(64, metadata=dict(_EMPTY_TRAINING)) == (64, None)
    scheduler.arrive(4)
    assert scheduler.candidates() == [[1, 2, 4]]


def test_jobs_given_at_the_start_are_not_used_before_they_arrive() -> None:
    specs = {0: _valid_job_spec("j0", 4), 1: _valid_job_spec("j1", 64)}
    policy = JainFairThrResize(cluster_capacity_gpus=128, job_specs=specs, continuous=True, simulation=False)
    assert policy._candidate_gpus(0, 4) == [4]
    policy.admit(0.0, 0, 4, None, [], [], _anything)
    assert policy._candidate_gpus(0, 4) == [1, 2, 4]


@pytest.mark.parametrize(("duration_s", "expected"), [(None, None), (100.0, 25.0)])
def test_the_service_is_never_asked_for_a_duration(duration_s: float | None, expected: float | None) -> None:
    scheduler = _Scheduler(client=_FairestClient(minimum=16, duration_s=1.0))
    scheduler.arrive(16)
    assert scheduler.arrive(4, duration_s=duration_s) == (16, expected)  # a known duration is rescaled linearly
    assert scheduler.client.duration_requests == []
    assert scheduler.policy.resizes == {1: Resize(4, duration_s, 16, expected)}
    assert scheduler.policy.recommendation_source[1] == "service"  # it chose the size


def test_a_simulation_still_asks_for_the_duration_and_needs_one() -> None:
    client = _FairestClient(minimum=16, duration_s=1.0)
    policy = JainFairOomResize(
        cluster_capacity_gpus=128, node_capacities=[8] * 16, recommend=client.predict_duration, continuous=True,
        job_specs={0: _valid_job_spec("j0", 4), 1: _valid_job_spec("j1", 16)},
    )
    assert policy.admit(0.0, 0, 4, 100.0, [], [], _anything) == (16, 1.0)
    assert len(client.duration_requests) == 1
    with pytest.raises(ValueError, match="needs"):
        policy.admit(0.0, 0, 4, None, [], [], _anything)
    with pytest.raises(ValueError, match="job_specs"):
        JainFairOomResize(cluster_capacity_gpus=128, job_specs={})


def test_hold_judges_a_job_without_a_duration() -> None:
    client = _FairestClient(minimum=16)
    specs: dict[int, dict[str, Any]] = {}
    policy = JainFairHold(
        cluster_capacity_gpus=128, recommend=client.predict_duration, job_specs=specs, simulation=False
    )
    policy.selection_rule = "fairest"  # the rule the fake client answers
    policy.policy_action_enabled = True
    for idx, (gpus, held) in enumerate(((16, False), (4, True))):
        specs[idx] = {**_valid_job_spec(f"j{idx}", gpus), "duration_s": None}
        assert policy.should_halt(idx, gpus) is held
    assert client.duration_requests == []


def test_alpha_fair_uses_the_arrivals_and_the_finished_jobs_seen_so_far() -> None:
    client = _AlphaClient(lambda request: 2)
    specs: dict[int, dict[str, Any]] = {}
    policy = AlphaFairThrResize(
        cluster_capacity_gpus=16, node_capacities=[8, 8], recommend=client.predict_duration, job_specs=specs,
        continuous=True, simulation=False,
    )
    for idx, now in enumerate((10.0, 20.0, 30.0)):
        specs[idx] = _spec(now)
        assert policy.admit(now, idx, 4, None, [], [], _anything) == (2, None)
        policy.for_queue("a").job_finished(now * 2)  # each VC queue's copy counts in the same mean
    assert [r.recent_submits_s for r in client.requests] == [(), (10.0,), (10.0, 20.0)]
    assert [r.trace_start_s for r in client.requests] == [10.0] * 3
    assert [r.mean_duration_s for r in client.requests] == [None, 20.0, 30.0]
    assert client.duration_requests == []
