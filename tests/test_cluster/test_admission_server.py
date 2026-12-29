"""The HTTP server of admission-policies agrees with the simulator on the policy names and on which sizes can start."""

from __future__ import annotations

import random

from admission_policies.server import NEED_RECOMMENDER, POLICIES, AdmissionService
from kavier.cli.cluster import _ALPHA_ADMISSIONS, _OOM_FLOOR_ADMISSIONS, _RESIZING_ADMISSIONS
from kavier.sdk.cluster.core.engine import Job, _consolidated_feasible


def test_server_has_the_resize_policies_of_the_simulator() -> None:
    assert set(POLICIES) == {policy.value for policy in _RESIZING_ADMISSIONS}
    assert set(NEED_RECOMMENDER) == {policy.value for policy in (*_OOM_FLOOR_ADMISSIONS, *_ALPHA_ADMISSIONS)}


def test_server_allows_the_sizes_the_simulator_allows() -> None:
    rng, seen = random.Random(11), set()
    for _ in range(300):
        capacities = [rng.choice([2, 4, 8]) for _ in range(rng.randint(1, 6))]
        if rng.random() < 0.5:
            capacities = [8] * len(capacities)
        nodes, quota = rng.randint(1, len(capacities)), rng.randint(1, sum(capacities))
        job = Job(idx=0, submit_s=0.0, gpus=1, duration_s=1.0, nodes=nodes, vc="a")
        simulator = _consolidated_feasible(capacities, nodes, max(capacities), job, {"a": quota})
        server = AdmissionService(None, capacities)._can_ever_start(nodes, quota)
        for gpus in range(1, sum(capacities) + 1):
            assert server(gpus) == simulator(gpus), (capacities, nodes, quota, gpus)
            seen.add(server(gpus))
    assert seen == {True, False}
