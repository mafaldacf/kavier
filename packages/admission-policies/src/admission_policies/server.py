"""Optional HTTP server, for a scheduler that cannot import the package.

    python -m admission_policies.server --policy jain-fair-oom-resize --num-nodes 16 --node-gpus 8 \
        --recommender-url http://127.0.0.1:8765

It runs the resize policies with ``simulation=False``. Each request can name its policy, and --policy is the default
for the others. The hold policy is not served.

POST /jobs/admit gives the size of a new job.
    Request
        now_s      the current time, on the same clock as every submit_s
        job        {job_id, gpus, nodes (default 1), vc (default ""), training (optional)}
        training   {model_name, method, tokens_per_sample, batch_size}. Without it the job keeps its size.
        pending    the queued jobs in queue order, without the new one: [{job_id, gpus, submit_s, overtaken (default 0),
                   vc}]. gpus is the current size. overtaken is how many newer jobs started ahead of the job.
        running    the running jobs: [{job_id, gpus, vc}]
        max_gpus   optional, the most GPUs the VC of the job may use
        policy     the policy that sizes this job, one of the --policy names. Optional with --policy, which it replaces.
        resize_nodes  optional, the nodes of a resized job. false (default) keeps the nodes it asked for, with more only
                   if its GPUs do not fit. true gives it the fewest nodes that fit. Without a resize, both keep them.
        vc is required everywhere with --vc-queues.
    Response
        {job_id, gpus, nodes, resized, reason}. The reason is resized, kept (its own size is the best), no-contention
        (the trigger is off), not-resizable (0 GPUs or no training fields), or why the recommendation service gave no
        size, e.g. unavailable or no-valid-size.
    A job is sized once. A repeated request gets the same answer until the job finishes, even with another policy.
    Every policy learns from all the jobs (largest requests, submit times, durations), whichever policy sized them.

POST /jobs/finished drops what is stored about a job. Send it for every admitted job, or the memory keeps growing.
    Request   {job_id, duration_s}. duration_s is the time it ran, or null when it never started.
    Response  {job_id, known}. known is false for a job that is not stored, so repeating the request is safe.

GET /health answers {"status": "ok"}.

Requests need the header "Content-Type: application/json". An invalid request gets status 400 and {"error": ...}.

The log has one [RESPONSE] line per request, with the status and the job, GPUs and nodes of the answer. With -v, a
[REQUEST] line shows when the request arrived, with its job, GPUs, nodes, policy and number of pending and running jobs.

The state is only in memory. After a restart, the policy learns the largest requests and the mean duration again.

It binds to localhost by default and has no authentication. Do not expose it on other interfaces.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from admission_policies import (
    ACTION_ON,
    CEILING_SET_BY,
    DEFAULT_BASE_THRESHOLD_S,
    AlphaFairThrResize,
    Categories,
    JainFairOomResize,
    JainFairOomResizeCountPenalty,
    JainFairThrResize,
    JainFairThrResizeCountPenalty,
    JainFairThrResizeCountPenaltySquare,
    ResizingPolicy,
)
from admission_policies.recommender import RecommendationClient
from admission_policies.recommender.training import TRAINING_FIELDS
from admission_policies.resize import _fits_evenly, resized_nodes

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766  # the recommendation service uses 8765
MAX_BODY_BYTES = 16 * 1024 * 1024  # a long queue has many jobs
REQUEST_TIMEOUT_S = 30  # socket timeout of a connection (reading the request)
RECOMMENDER_RETRY_S = 2.0  # between two checks of the recommendation service at startup
# What the log shows of each request and answer
REQUEST_FIELDS = ("job_id", "gpus", "nodes", "policy", "pending", "running", "duration_s")
ANSWER_FIELDS = ("job_id", "gpus", "nodes")

POLICIES: dict[str, type[ResizingPolicy]] = {
    "jain-fair-thr-resize": JainFairThrResize,
    "jain-fair-thr-resize-count-penalty": JainFairThrResizeCountPenalty,
    "jain-fair-thr-resize-count-penalty-square": JainFairThrResizeCountPenaltySquare,
    "jain-fair-oom-resize": JainFairOomResize,
    "jain-fair-oom-resize-count-penalty": JainFairOomResizeCountPenalty,
    "alpha-fair-thr-resize": AlphaFairThrResize,
}
# Without the service they cannot check the memory or get a size
NEED_RECOMMENDER = ("jain-fair-oom-resize", "jain-fair-oom-resize-count-penalty", "alpha-fair-thr-resize")


# ---------------------------------------------------------------- validation


class InvalidRequest(ValueError):
    """The request is not valid. The message is safe to return to the client."""


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidRequest(f"{name} must be an object")
    return value


def _objects(body: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = body.get(key)
    if not isinstance(value, list):
        raise InvalidRequest(f"'{key}' must be a list")
    return [_object(item, f"each item of '{key}'") for item in value]


def _text(section: Mapping[str, Any], key: str, default: str | None = None) -> str:
    """A string. It must not be empty when it has no ``default``."""
    value = section.get(key, default)
    if not isinstance(value, str) or (not value and default is None):
        raise InvalidRequest(f"'{key}' must be a string")
    return value


def _integer(section: Mapping[str, Any], key: str, low: int, default: int | None = None) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise InvalidRequest(f"'{key}' must be an integer >= {low}")
    return value


def _seconds(section: Mapping[str, Any], key: str) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise InvalidRequest(f"'{key}' must be a number >= 0")
    return float(value)


def _flag(section: Mapping[str, Any], key: str) -> bool:
    """A boolean, False when it is missing or null."""
    value = section.get(key)
    if value is not None and not isinstance(value, bool):
        raise InvalidRequest(f"'{key}' must be true or false")
    return bool(value)


def _training_metadata(job: Mapping[str, Any]) -> dict[str, Any]:
    """The training fields as the ``metadata.*`` columns the policies read. All empty without ``training``."""
    if job.get("training") is None:
        return {f"metadata.{field}": "" for field in TRAINING_FIELDS}
    training = _object(job["training"], "'training'")
    values: dict[str, Any] = {name: _text(training, name) for name in ("model_name", "method")}
    values |= {name: _integer(training, name, 1) for name in ("tokens_per_sample", "batch_size")}
    return {f"metadata.{field}": values[field] for field in TRAINING_FIELDS}


# ---------------------------------------------------------------- the service


@dataclass(frozen=True)
class _Admitted:
    """A job that has a size and has not finished."""

    idx: int  # its index in the policies
    answer: dict[str, Any]


class AdmissionService:
    """The policies and the jobs they know. One job is handled at a time, as each size depends on the ones before."""

    def __init__(
        self,
        default_policy: str | None,
        node_capacities: Sequence[int],
        client: Any | None = None,
        vc_queues: bool = False,
        is_backfill: bool = True,
        alpha_ceiling_set_by: str | None = None,
        **options: Any,
    ) -> None:
        """``default_policy`` sizes the jobs whose request names no policy. None: each request must name one.

        ``client`` is the recommendation client, ``options`` the other arguments of all the policies.
        """
        self._job_specs: dict[int, dict[str, Any]] = {}
        self._largest_first = sorted(node_capacities, reverse=True)
        self._policies: dict[str, ResizingPolicy] = {}  # all of them from the start, so each one sees every job
        for name, policy_class in POLICIES.items():
            if client is None and name in NEED_RECOMMENDER:
                continue
            own: dict[str, Any] = {}
            if policy_class is AlphaFairThrResize and alpha_ceiling_set_by is not None:
                own["ceiling_set_by"] = alpha_ceiling_set_by
            policy = self._policies[name] = policy_class(
                cluster_capacity_gpus=sum(node_capacities),
                node_capacities=node_capacities,
                recommend=client.predict_duration if client is not None else None,
                job_specs=self._job_specs,
                simulation=False,
                **options,
                **own,
            )
            # Only a simulation reads them, and they would keep growing
            policy.jain_trace = None
            policy.record_details = False
        if default_policy is not None and default_policy not in self._policies:
            raise ValueError(f"policy {default_policy!r} is unknown or needs a recommendation client")
        self._default_policy = default_policy
        self._vc_queues, self._is_backfill = vc_queues, is_backfill
        self._policy_of_vc: dict[tuple[str, str], ResizingPolicy] = {}  # (policy, VC) -> the policy of its queue
        self._jobs: dict[str, _Admitted] = {}
        self._next_idx = 0
        self._lock = threading.Lock()

    def admit(self, body: Any) -> dict[str, Any]:
        """The answer of ``POST /jobs/admit``."""
        body = _object(body, "the body")
        name, resize_nodes = self._policy_name(body), _flag(body, "resize_nodes")
        now = _seconds(body, "now_s")
        job = _object(body.get("job"), "'job'")
        job_id, gpus, nodes = _text(job, "job_id"), _integer(job, "gpus", 0), _integer(job, "nodes", 1, default=1)
        vc, metadata = self._vc(job), _training_metadata(job)
        capacity = sum(self._largest_first)
        if gpus > capacity:
            raise InvalidRequest(f"the job asks for {gpus} GPUs and the cluster has {capacity}")
        limit = capacity if body.get("max_gpus") is None else min(capacity, _integer(body, "max_gpus", 0))
        pending = [
            (_text(item, "job_id"), _integer(item, "gpus", 0), _seconds(item, "submit_s"),
             _integer(item, "overtaken", 0, default=0), self._vc(item))
            for item in _objects(body, "pending")
        ]
        if any(submit_s > now for _, _, submit_s, _, _ in pending):
            raise InvalidRequest("'submit_s' must not be after 'now_s'")
        running = [
            (_text(item, "job_id"), _integer(item, "gpus", 0), self._vc(item)) for item in _objects(body, "running")
        ]

        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id].answer
            idx = self._next_idx
            self._next_idx += 1
            self._job_specs[idx] = {
                "job_id": job_id, "submit_s": now, "gpus": gpus, "nodes": nodes, "vc": vc, "metadata": metadata,
            }
            try:
                answer = self._size(self._policy_for(name, vc), idx, now, limit, pending, running, resize_nodes)
            except Exception:
                self._forget(idx)
                raise
            for other, policy in self._policies.items():
                if other != name:
                    policy.see_other_job(now, idx, gpus)
            self._jobs[job_id] = _Admitted(idx, answer)
            return answer

    def finish(self, body: Any) -> dict[str, Any]:
        """The answer of ``POST /jobs/finished``."""
        body = _object(body, "the body")
        job_id = _text(body, "job_id")
        if "duration_s" not in body:
            raise InvalidRequest("'duration_s' is required (null when the job never started)")
        duration_s = None if body["duration_s"] is None else _seconds(body, "duration_s")
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is not None:
                if duration_s is not None:
                    for policy in self._policies.values():
                        policy.job_finished(duration_s)
                self._forget(job.idx)
        return {"job_id": job_id, "known": job is not None}

    def _vc(self, section: Mapping[str, Any]) -> str:
        return _text(section, "vc", default=None if self._vc_queues else "")

    def _policy_name(self, body: Mapping[str, Any]) -> str:
        """The policy the request names, else the default one."""
        if body.get("policy") is None:
            if self._default_policy is None:
                raise InvalidRequest("'policy' is required, because the server was started without --policy")
            return self._default_policy
        name = _text(body, "policy")
        if name not in POLICIES:
            raise InvalidRequest(f"'policy' must be one of {', '.join(POLICIES)}")
        if name not in self._policies:
            raise InvalidRequest(f"policy '{name}' needs a server started with --recommender-url")
        return name

    def _policy_for(self, name: str, vc: str) -> ResizingPolicy:
        """The policy ``name`` of the queue of ``vc``."""
        if not self._vc_queues:
            return self._policies[name]
        if (name, vc) not in self._policy_of_vc:
            policy = self._policies[name].for_queue(vc)
            assert isinstance(policy, ResizingPolicy)
            self._policy_of_vc[name, vc] = policy
        return self._policy_of_vc[name, vc]

    def _forget(self, idx: int) -> None:
        for policy in self._policies.values():  # the policies of the VC queues share these records
            policy.forget_job(idx)
        self._job_specs.pop(idx, None)

    def _size(
        self,
        policy: ResizingPolicy,
        idx: int,
        now: float,
        limit: int,
        pending: Sequence[tuple[str, int, float, int, str]],
        running: Sequence[tuple[str, int, str]],
        resize_nodes: bool,
    ) -> dict[str, Any]:
        """Ask the policy for the size of job ``idx``."""
        spec = self._job_specs[idx]
        gpus, nodes = spec["gpus"], spec["nodes"]
        fewest_nodes = 1 if resize_nodes else nodes  # of another size, which gets more only if its GPUs do not fit
        own_can_start, other_can_start = (self._can_ever_start(n, limit) for n in (nodes, fewest_nodes))
        if self._vc_queues:  # each VC only looks at its own jobs, as in Kavier
            pending = [item for item in pending if item[-1] == spec["vc"]]
            running = [item for item in running if item[-1] == spec["vc"]]
        # A job from before a restart is not stored. Only its VC is known, so all those of a VC share a temporary index.
        temporary: dict[str, int] = {}

        def index_of(job_id: str, vc: str) -> int:
            if job_id in self._jobs:
                return self._jobs[job_id].idx
            if vc not in temporary:
                temporary[vc] = -1 - len(temporary)
                self._job_specs[temporary[vc]] = {"vc": vc}
            return temporary[vc]

        queue = [(size, submit_s, overtaken, index_of(job_id, vc)) for job_id, size, submit_s, overtaken, vc in pending]
        extra: dict[str, Any] = {}
        if getattr(policy, "wants_running_idx", False):
            extra["running_idx"] = [index_of(job_id, vc) for job_id, _, vc in running]
        try:
            new_gpus, _ = policy.admit(
                now, idx, gpus, None, queue, [size for _, size, _ in running],
                lambda size: own_can_start(size) if size == gpus else other_can_start(size),
                is_backfill=self._is_backfill, **extra,
            )
        finally:
            for other in temporary.values():
                self._forget(other)
        resized = new_gpus != gpus
        if resized:
            nodes, reason = policy.nodes_after_admit(idx, fewest_nodes, new_gpus, self._largest_first), "resized"
        elif idx in policy.resize_skipped:
            reason = policy.recommendation_fallback_reason[idx]
        elif not policy.policy_action_enabled:
            reason = "no-contention"
        else:
            reason = "not-resizable" if policy._skips_service(idx, gpus) else "kept"
        return {"job_id": spec["job_id"], "gpus": new_gpus, "nodes": nodes, "resized": resized, "reason": reason}

    def _can_ever_start(self, nodes: int, limit: int) -> Callable[[int], bool]:
        """Whether a size is within ``limit`` and fits the empty cluster, split evenly over its nodes."""

        def feasible(gpus: int) -> bool:
            count = resized_nodes(nodes, gpus, self._largest_first)
            return gpus <= limit and _fits_evenly(gpus, self._largest_first[:count])

        return feasible


# ---------------------------------------------------------------- HTTP


class AdmissionServer(ThreadingHTTPServer):
    """Uses threads, so /health still answers while a job waits for the recommendation service."""

    daemon_threads = True
    request_queue_size = 128  # the default (5) resets connections when many arrive at once


def _fields(values: dict[str, Any], keys: tuple[str, ...]) -> str:
    """The ``keys`` that ``values`` has, as ``key=value`` on one line."""
    texts = []
    for key in keys:
        if key in values:
            value = values[key]
            is_plain = isinstance(value, str) and value.isprintable()  # no line breaks
            texts.append(f"{key}={value if is_plain else json.dumps(value)}")
    return " ".join(texts)


def _request_summary(body: bytes) -> str:
    """The part of a request to log: the job, its policy and how many jobs wait and run.

    The request is not checked yet, so any value can be wrong.
    """
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        return f"not a JSON object: {body[:100]!r}"
    job = data.get("job")
    values = {**(job if isinstance(job, dict) else {}), **data}
    counts = {key: len(value) for key, value in values.items() if isinstance(value, list)}
    return _fields({**values, **counts}, REQUEST_FIELDS)


def _answer_summary(payload: dict[str, Any]) -> str:
    """The part of an answer to log: its error, or the job and its new size."""
    return str(payload["error"]) if "error" in payload else _fields(payload, ANSWER_FIELDS)


def make_handler(service: AdmissionService, verbose: bool = False) -> type[BaseHTTPRequestHandler]:
    """The HTTP routes of ``service``. With ``verbose``, each request is logged when it arrives."""
    routes: dict[str, Callable[[Any], dict[str, Any]]] = {
        "/jobs/admit": service.admit,
        "/jobs/finished": service.finish,
    }

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_S

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            self._log("RESPONSE", f"{self.path} {status} {_answer_summary(payload)}")
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            route = routes.get(self.path)
            if route is None:
                return self._send(404, {"error": "not found"})
            # A web page cannot send this type to localhost without permission, so it cannot change the state
            if self.headers.get_content_type() != "application/json":
                return self._send(415, {"error": "the Content-Type must be application/json"})
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._send(400, {"error": "Content-Length is required"})
            if not 0 < length <= MAX_BODY_BYTES:
                return self._send(400, {"error": f"the body must be 1..{MAX_BODY_BYTES} bytes"})
            try:
                body = self.rfile.read(length)
                if verbose:  # before the checks, so rejected requests are logged too
                    self._log("REQUEST", f"{self.path} {_request_summary(body)}")
                answer = route(json.loads(body))
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                return self._send(400, {"error": "the body is not valid JSON"})
            except InvalidRequest as exc:
                return self._send(400, {"error": f"invalid request: {exc}"})
            except Exception:  # the details go to the log, the client gets a generic message
                traceback.print_exc()
                return self._send(500, {"error": "the admission policy failed"})
            self._send(200, answer)

        def _log(self, kind: str, text: str) -> None:
            tag = f"[{kind}]"
            print(f"{datetime.now():%H:%M:%S} {tag:10} {text}".rstrip(), file=sys.stderr, flush=True)

        def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
            """Nothing, since _send logs each answer."""

        def log_message(self, format: str, *args: Any) -> None:
            self._log("ERROR", format % args)  # e.g. a client that is too slow

    return Handler


# ---------------------------------------------------------------- command line


def _node_capacities(text: str) -> list[int]:
    """``2x3,8x2`` -> [2, 2, 2, 8, 8], the format of ``kavier cluster --node-capacities``."""
    capacities: list[int] = []
    for part in text.split(","):
        gpus, _, count = part.partition("x")
        if not (gpus.isdecimal() and count.isdecimal() and int(gpus) and int(count)):
            raise argparse.ArgumentTypeError(f"expected <gpus>x<count>[,...], got {text!r}")
        capacities += [int(gpus)] * int(count)
    return capacities


def _categories(text: str) -> Categories:
    try:
        return Categories.from_mapping(json.loads(text))
    except (ValueError, TypeError, AttributeError) as exc:
        raise argparse.ArgumentTypeError(f"expected a JSON object of category to fewest GPUs ({exc})") from exc


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m admission_policies.server",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="The policy options work like the --admission-* options of `kavier cluster`.",
    )
    p.add_argument("--host", default=DEFAULT_HOST,
                   help="interface to bind, there is no authentication (default: %(default)s)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="(default: %(default)s)")
    p.add_argument("-v", "--verbose", action="store_true", help="also log each request when it arrives")
    p.add_argument("--policy", choices=POLICIES,
                   help="for the requests that name no policy (default: each request must name one)")
    cluster = p.add_argument_group("cluster")
    cluster.add_argument("--num-nodes", type=int, help="number of nodes, with --node-gpus")
    cluster.add_argument("--node-gpus", type=int, help="GPUs of each node")
    cluster.add_argument("--node-capacities", type=_node_capacities, metavar="<gpus>x<count>[,...]",
                         help="nodes of different sizes, e.g. 2x321,8x231, instead of --num-nodes and --node-gpus")
    cluster.add_argument("--vc-queues", action="store_true", help="each VC has its own queue")
    cluster.add_argument("--scheduling-policy", choices=("fcfs", "backfill"), default="backfill",
                         help="how the scheduler orders the queue (default: %(default)s)")
    service = p.add_argument_group("recommendation service")
    service.add_argument("--recommender-url",
                         help="on this machine, e.g. http://127.0.0.1:8765. When it fails, a job keeps its size. "
                         f"Without it, these policies are not served: {', '.join(NEED_RECOMMENDER)}")
    service.add_argument("--recommender-timeout-s", type=float, default=120.0, help="(default: %(default)g)")
    service.add_argument("--recommender-wait-s", type=float, default=120.0,
                         help="how long to retry at startup while the service does not answer. 0 stops at the first "
                         "failure, inf never stops (default: %(default)g)")
    service.add_argument("--recommender-flags", type=shlex.split, help="extra flags sent as they are")
    service.add_argument("--selection-rule", help="(default: the rule of the service)")
    service.add_argument("--min-efficiency-ratio", type=float, help="(default: the value of the service)")
    policy = p.add_argument_group("policy")
    policy.add_argument("--policy-action-on", choices=ACTION_ON, default="trigger", help="(default: %(default)s)")
    policy.add_argument("--base-threshold-s", type=float, default=DEFAULT_BASE_THRESHOLD_S,
                        help="(default: %(default)g)")
    policy.add_argument("--categories", type=_categories, help='JSON, e.g. {"S": 1, "M": 9, "L": 17}')
    policy.add_argument("--percentile", type=float)
    policy.add_argument("--dominant-share", type=float)
    policy.add_argument("--trigger-overtaken", type=int)
    policy.add_argument("--trigger-hol-blocked-jobs", type=int)
    policy.add_argument("--max-growth-factor", type=int)
    policy.add_argument("--max-shrink-factor", type=int)
    policy.add_argument("--allow-shrink", action=argparse.BooleanOptionalAction, default=True)
    policy.add_argument("--compute-weights-for-original-sizes", action=argparse.BooleanOptionalAction, default=False)
    policy.add_argument("--alpha-ceiling-set-by", choices=CEILING_SET_BY, help="only for alpha-fair-thr-resize")
    return p


def _wait_for_recommender(client: RecommendationClient, wait_s: float) -> None:
    """Check that the recommendation service answers. Retry for up to ``wait_s``, since it takes a while to start."""
    deadline = time.monotonic() + wait_s
    is_first = True
    while True:
        try:
            return client.check_service()
        except RuntimeError as exc:
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            if is_first:
                print(f"[INFO] {exc}. Retrying for up to {wait_s:g} s, Ctrl-C to stop", file=sys.stderr, flush=True)
            is_first = False
        time.sleep(min(RECOMMENDER_RETRY_S, left))


def service_from_args(argv: Sequence[str] | None = None) -> tuple[AdmissionService, argparse.Namespace]:
    """The service the command line asks for. It checks that the recommendation service answers."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.node_capacities is None:
        if not (args.num_nodes and args.node_gpus and args.num_nodes > 0 and args.node_gpus > 0):
            parser.error("give --num-nodes and --node-gpus (both > 0), or --node-capacities")
        args.node_capacities = [args.node_gpus] * args.num_nodes
    elif args.num_nodes or args.node_gpus:
        parser.error("--node-capacities replaces --num-nodes and --node-gpus")
    if args.recommender_url is None:
        if args.policy in NEED_RECOMMENDER:
            parser.error(f"--policy {args.policy} needs --recommender-url")
        if (args.recommender_flags or args.selection_rule or args.min_efficiency_ratio is not None
                or args.alpha_ceiling_set_by):
            parser.error("--recommender-flags, --selection-rule, --min-efficiency-ratio and --alpha-ceiling-set-by "
                         "need --recommender-url")
    try:
        client = None
        if args.recommender_url is not None:
            client = RecommendationClient(
                args.recommender_url,
                timeout_s=args.recommender_timeout_s,
                on_error="fallback",
                selection_rule=args.selection_rule,
                scheduling_policy=args.scheduling_policy,
                min_efficiency_ratio=args.min_efficiency_ratio,
                flags=args.recommender_flags,
                record_selections=False,
            )
        service = AdmissionService(
            args.policy,
            args.node_capacities,
            client,
            vc_queues=args.vc_queues,
            is_backfill=args.scheduling_policy == "backfill",
            alpha_ceiling_set_by=args.alpha_ceiling_set_by,
            base_threshold_s=args.base_threshold_s,
            categories=args.categories,
            dominant_share=args.dominant_share,
            max_growth_factor=args.max_growth_factor,
            percentile=args.percentile,
            trigger_overtaken=args.trigger_overtaken,
            trigger_hol_blocked_jobs=args.trigger_hol_blocked_jobs,
            allow_shrink=args.allow_shrink,
            max_shrink_factor=args.max_shrink_factor,
            compute_weights_for_original_sizes=args.compute_weights_for_original_sizes,
            continuous=args.policy_action_on == "continuous",
        )
        if client is not None:  # last, so a wrong option is reported without waiting
            _wait_for_recommender(client, args.recommender_wait_s)
    except (ValueError, RuntimeError) as exc:  # a value out of range, or a recommendation service that does not answer
        parser.error(str(exc))
    return service, args


def main(argv: Sequence[str] | None = None) -> None:
    try:
        service, args = service_from_args(argv)
    except KeyboardInterrupt:  # while it waits for the recommendation service
        sys.exit(130)
    server = AdmissionServer((args.host, args.port), make_handler(service, args.verbose))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # runs the finally below
    print(f"[INFO] admission server (default policy: {args.policy or 'none'}) "
          f"listening on http://{args.host}:{server.server_address[1]} "
          "(POST /jobs/admit, POST /jobs/finished, GET /health)", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
