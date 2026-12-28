"""HTTP client for the external recommendation service."""

from __future__ import annotations

import json
import math
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from kavier.sdk.cluster.core.admission.recommender.types import (
    AlphaSize,
    AlphaSizeRequest,
    BestCandidate,
    CandidatesRequest,
    MinGpus,
    MinGpusRequest,
    Recommendation,
    RecommendationRequest,
    SelectionStep,
)

MAX_BODY_BYTES = 1024 * 1024  # 1 MiB
_FAILED = object()  # _post_json: a recoverable error was handled (counted, or raised when on_error == "fail")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disallow HTTP redirects."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"HTTP redirect to {newurl} not allowed", headers, fp)


def _validate_loopback_url(url: str) -> str:
    """Ensure url is http:// on localhost, 127.0.0.1, or ::1."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"invalid recommendation service URL: {url!r}")
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "http":
        raise ValueError(
            f"admission recommender URL must use unencrypted http:// on loopback, got scheme {parsed.scheme!r} in {url!r}"
        )
    hostname = (parsed.hostname or "").lower()
    if hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError(
            f"admission recommender URL must be on loopback (localhost, 127.0.0.1, or ::1), got host {hostname!r} in {url!r}"
        )
    return cleaned


def _validate_request_fields(request: RecommendationRequest) -> None:
    """Verify all required request fields are known and valid (Section 2.5)."""
    if not isinstance(request.job_id, str) or not request.job_id:
        raise ValueError("admission recommender: missing required attribute 'job_id'")
    if isinstance(request.orig_gpus, bool) or not isinstance(request.orig_gpus, int) or request.orig_gpus < 1:
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'orig_gpus'")
    if isinstance(request.orig_nodes, bool) or not isinstance(request.orig_nodes, int) or request.orig_nodes < 1:
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'orig_nodes'")
    if (
        isinstance(request.duration_s, bool)
        or not isinstance(request.duration_s, (int, float))
        or not math.isfinite(request.duration_s)
        or request.duration_s < 0
    ):
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'duration_s'")

    training = request.training
    if not isinstance(training, Mapping):
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'training'")

    model_name = training.get("model_name")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'training.model_name'")

    method = training.get("method")
    if not isinstance(method, str) or not method:
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'training.method'")

    tokens_per_sample = training.get("tokens_per_sample")
    if (
        isinstance(tokens_per_sample, bool)
        or not isinstance(tokens_per_sample, int)
        or tokens_per_sample < 1
    ):
        raise ValueError(
            f"admission recommender: job {request.job_id!r} is missing required attribute 'training.tokens_per_sample'"
        )

    batch_size = training.get("batch_size")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(
            f"admission recommender: job {request.job_id!r} is missing required attribute 'training.batch_size'"
        )

    if isinstance(request.target_gpus, bool) or not isinstance(request.target_gpus, int) or request.target_gpus < 1:
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'target_gpus'")
    if isinstance(request.target_nodes, bool) or not isinstance(request.target_nodes, int) or request.target_nodes < 1:
        raise ValueError(f"admission recommender: job {request.job_id!r} is missing required attribute 'target_nodes'")


class RecommendationClient:
    """HTTP client for querying an external recommendation service."""

    def __init__(
        self,
        url: str,
        timeout_s: float = 120.0,
        on_error: Literal["fail", "fallback"] = "fail",
        selection_rule: str | None = None,
        scheduling_policy: Literal["fcfs", "backfill"] | None = None,
        min_efficiency_ratio: float | None = None,
        flags: Sequence[str] | None = None,
        record_selections: bool = True,
    ) -> None:
        self.url = _validate_loopback_url(url)
        # False: keep no ``selections``, which only the details output reads (they grow with the jobs)
        self.record_selections = record_selections
        if min_efficiency_ratio is not None and not 0.0 <= min_efficiency_ratio <= 1.0:
            raise ValueError(
                f"admission recommender min_efficiency_ratio must be in [0, 1], got {min_efficiency_ratio}"
            )
        if scheduling_policy not in (None, "fcfs", "backfill"):
            raise ValueError(
                f"admission recommender scheduling_policy must be 'fcfs' or 'backfill', got {scheduling_policy!r}"
            )
        # Sent to the service in /policies/jain-fair (rule, efficiency floor) and /policies/jain-fair +
        # /predictions/duration (scheduling policy) when set
        self.selection_rule = selection_rule
        self.min_efficiency_ratio = min_efficiency_ratio
        # Opaque to kavier: sent as-is in /policies/jain-fair, the service parses and validates them
        self.flags = list(flags) if flags else None
        self.scheduling_policy = scheduling_policy
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            raise ValueError(f"admission recommender timeout_s must be > 0, got {timeout_s}")
        self.timeout_s = timeout_s
        if on_error not in ("fail", "fallback"):
            raise ValueError(f"admission recommender on_error must be 'fail' or 'fallback', got {on_error!r}")
        self.on_error: Literal["fail", "fallback"] = on_error

        self.requests_count = 0
        self.answered_count = 0
        self.no_recommendation_count = 0
        self.fallbacks: dict[str, int] = {
            "timeout": 0,
            "unavailable": 0,
            "service-error": 0,
            "invalid-answer": 0,
        }
        self.last_fallback_reason: str | None = None
        # Fewest GPUs to avoid OOM in the last /policies/jain-fair answer, also when it has no size (None: unknown)
        self.last_min_gpus: int | None = None
        # job_id -> the latest best candidate /policies/jain-fair answered for it (with the steps of the selection rule)
        self.selections: dict[str, BestCandidate] = {}
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def check_service(self) -> None:
        """Preflight check (GET /health). Aborts if unreachable or status != 'ok'."""
        health_url = f"{self.url}/health"
        req = urllib.request.Request(health_url, method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"recommendation service at {self.url} is not reachable: GET /health returned status {resp.status}"
                    )
                raw = resp.read(MAX_BODY_BYTES)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict) or data.get("status") != "ok":
                    raise RuntimeError(
                        f"recommendation service at {self.url} is not reachable: invalid health response {data!r}"
                    )
        except Exception as exc:
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"recommendation service at {self.url} is not reachable: {exc}") from exc

    def predict_duration(self, request: RecommendationRequest) -> Recommendation | None:
        """Ask the service for the duration of a job on its new size (``POST /predictions/duration``)."""
        _validate_request_fields(request)

        training_payload: dict[str, Any] = {
            "model_name": request.training["model_name"],
            "method": request.training["method"],
            "tokens_per_sample": int(request.training["tokens_per_sample"]),
            "batch_size": int(request.training["batch_size"]),
        }
        if (
            "per_device_batch_size" in request.training
            and request.training["per_device_batch_size"] is not None
        ):
            training_payload["per_device_batch_size"] = int(request.training["per_device_batch_size"])

        resources_payload = {
            "gpus": request.orig_gpus,
            "nodes": request.orig_nodes,
        }

        output_payload: dict[str, Any] = {
            "train_runtime": request.train_runtime_s,
            "duration_s": request.duration_s,
            "training_time_seconds": request.training_time_s,
        }

        payload = {
            "job_id": request.job_id,
            "training": training_payload,
            "resources": resources_payload,
            "output": output_payload,
            "admission_policy": {"new_gpus": request.target_gpus, "new_nodes": request.target_nodes},
        }

        if self.scheduling_policy is not None:
            payload["scheduling_policy"] = self.scheduling_policy
        if request.new_throughput is not None:
            payload["new_throughput"] = request.new_throughput
        if request.orig_throughput is not None:
            payload["orig_throughput"] = request.orig_throughput

        data = self._post_json("/predictions/duration", payload, request.job_id)
        if data is _FAILED:
            return None
        return self._parse_and_validate_response(data, request.job_id)

    @staticmethod
    def _training_payload(job_id: str, training: Mapping[str, Any]) -> dict[str, Any]:
        """The ``training`` section of ``/policies/jain-fair`` and ``/predictions/min-gpus``. Raises ValueError when a
        field is missing."""
        training_payload = {
            "model_name": training.get("model_name"),
            "method": training.get("method"),
            "tokens_per_sample": training.get("tokens_per_sample"),
            "batch_size": training.get("batch_size"),
        }
        missing = [k for k, v in training_payload.items() if v is None or v == ""]
        if not job_id or missing:
            attribute = f"training.{missing[0]}" if missing else "job_id"
            raise ValueError(f"admission recommender: job {job_id!r} is missing required attribute '{attribute}'")
        return training_payload

    def recommend_jain_fair(self, request: CandidatesRequest) -> BestCandidate | None:
        """Ask the service for the best of the candidate sizes (``POST /policies/jain-fair``); None when it has none."""
        payload = {
            "job_id": request.job_id,
            "training": self._training_payload(request.job_id, request.training),
            "candidates": [{"gpus": g, "jain_index": j} for g, j in request.candidates],
            "max_nodes": request.max_nodes,
        }
        if request.orig_gpus is not None:
            payload["orig_gpus"] = request.orig_gpus
        selection_rule = request.selection_rule or self.selection_rule
        if selection_rule is not None:
            payload["selection_rule"] = selection_rule
        if self.min_efficiency_ratio is not None:
            payload["min_efficiency_ratio"] = self.min_efficiency_ratio
        if self.flags:
            payload["flags"] = self.flags
        if self.scheduling_policy is not None:
            payload["scheduling_policy"] = self.scheduling_policy
        data = self._post_json("/policies/jain-fair", payload, request.job_id)
        if data is _FAILED:
            return None
        best = self._parse_best_candidate(data, request.job_id)
        if best is not None and self.record_selections:
            self.selections[str(request.job_id)] = best  # the latest answer per job, for the details output
        return best

    def predict_min_gpus(self, request: MinGpusRequest) -> MinGpus | None:
        """Ask the service for the fewest GPUs the job needs to avoid OOM (``POST /predictions/min-gpus``).

        None only when the request failed (with ``on_error="fallback"``, the reason is in ``last_fallback_reason``).
        ``MinGpus(gpus=None)`` means the min-GPU recommender has no answer for the job.
        """
        payload = {"job_id": request.job_id, "training": self._training_payload(request.job_id, request.training)}
        data = self._post_json("/predictions/min-gpus", payload, request.job_id)
        if data is _FAILED:
            return None
        return self._parse_min_gpus(data, request.job_id)

    def recommend_alpha_fair(self, request: AlphaSizeRequest) -> AlphaSize | None:
        """Ask the service for the α-fair size of a job (``POST /policies/alpha-fair``).

        None only when the request failed (with ``on_error="fallback"``, the reason is in ``last_fallback_reason``).
        ``AlphaSize(gpus=None, ...)`` means the service has no throughput for the job.
        """
        payload: dict[str, Any] = {
            "job_id": request.job_id,
            "training": self._training_payload(request.job_id, request.training),
            "orig_gpus": request.orig_gpus,
            "candidate_gpus": list(request.candidate_gpus),
            "max_nodes": request.max_nodes,
            "free_gpus": request.free_gpus,
            "bar": request.bar,
            "now_s": request.now_s,
            "trace_start_s": request.trace_start_s,
            "recent_submits_s": list(request.recent_submits_s),
            "mean_duration_s": request.mean_duration_s,
        }
        if self.flags:
            payload["flags"] = self.flags
        if self.scheduling_policy is not None:
            payload["scheduling_policy"] = self.scheduling_policy
        data = self._post_json("/policies/alpha-fair", payload, request.job_id)
        if data is _FAILED:
            return None
        return self._parse_alpha_size(data, request.job_id)

    def _post_json(self, path: str, payload: dict[str, Any], job_id: str) -> Any:
        """POST ``payload`` to ``path``; the decoded JSON, or ``_FAILED`` after a recoverable error."""
        self.requests_count += 1
        self.last_fallback_reason = None
        self.last_min_gpus = None
        body_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    self._handle_http_error(resp.status, f"HTTP {resp.status}", job_id)
                raw = resp.read(MAX_BODY_BYTES + 1)
                if len(raw) > MAX_BODY_BYTES:
                    self._handle_recoverable_error("invalid-answer", f"response body exceeds {MAX_BODY_BYTES} bytes", job_id)
                    return _FAILED
                try:
                    return json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._handle_recoverable_error("invalid-answer", f"malformed JSON: {exc}", job_id)
                    return _FAILED
        except urllib.error.HTTPError as exc:
            error_body = ""
            try:
                error_body = exc.read(MAX_BODY_BYTES).decode("utf-8", errors="replace")
                err_json = json.loads(error_body)
                if isinstance(err_json, dict) and "error" in err_json:
                    error_body = str(err_json["error"])
            except Exception:
                pass
            if exc.code == 400:
                msg = error_body or exc.reason
                raise RuntimeError(f"recommendation service rejected request for job {job_id}: {msg}") from exc
            if 400 <= exc.code < 500:
                raise RuntimeError(f"recommendation service returned HTTP {exc.code} for job {job_id}: {exc.reason}") from exc
            # 5xx
            self._handle_recoverable_error("service-error", f"HTTP {exc.code} ({error_body or exc.reason})", job_id)
        except (socket.timeout, TimeoutError) as exc:
            self._handle_recoverable_error("timeout", str(exc), job_id)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                self._handle_recoverable_error("timeout", str(exc.reason), job_id)
            else:
                self._handle_recoverable_error("unavailable", str(exc.reason), job_id)
        except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError, ConnectionError) as exc:
            self._handle_recoverable_error("unavailable", str(exc), job_id)
        except Exception as exc:
            self._handle_recoverable_error("invalid-answer", str(exc), job_id)
        return _FAILED

    def _parse_best_candidate(self, data: Any, job_id: str) -> BestCandidate | None:
        """Validate the ``POST /policies/jain-fair`` response."""
        if not isinstance(data, dict):
            return self._handle_recoverable_error("invalid-answer", f"expected JSON object, got {type(data).__name__}", job_id)
        recommended = data.get("recommended")
        if not isinstance(recommended, bool):
            return self._handle_recoverable_error("invalid-answer", "'recommended' field must be a boolean", job_id)
        min_gpus = data.get("min_gpus")
        if min_gpus is not None and (isinstance(min_gpus, bool) or not isinstance(min_gpus, int) or min_gpus < 1):
            return self._handle_recoverable_error("invalid-answer", f"invalid 'min_gpus': {min_gpus!r}", job_id)
        self.last_min_gpus = min_gpus
        if not recommended:
            # No candidate size is valid for the job (e.g. all are below its minimum GPUs)
            self.no_recommendation_count += 1
            self.last_fallback_reason = "no-valid-size"
            return None

        def number(key: str, nullable: bool = False) -> float | None:
            value = data.get(key)
            if value is None and nullable:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"invalid '{key}': {value!r}")
            return float(value)

        try:
            gpus, nodes = data.get("gpus"), data.get("nodes")
            if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
                raise ValueError(f"invalid 'gpus': {gpus!r}")
            if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 1:
                raise ValueError(f"invalid 'nodes': {nodes!r}")
            throughput = number("throughput", nullable=True)
            orig_throughput = number("orig_throughput", nullable=True)  # absent from older services: None
            jain_index = number("jain_index")
            throughput_gain = number("throughput_gain")
            selection_rule = data.get("selection_rule")
            if selection_rule is not None and not isinstance(selection_rule, str):
                raise ValueError(f"invalid 'selection_rule': {selection_rule!r}")
            steps = self._parse_steps(data.get("steps"))
        except ValueError as exc:
            return self._handle_recoverable_error("invalid-answer", str(exc), job_id)
        self.answered_count += 1
        return BestCandidate(
            gpus, nodes, throughput, jain_index, throughput_gain, selection_rule, steps,  # type: ignore[arg-type]
            orig_throughput=orig_throughput,
        )

    def _parse_min_gpus(self, data: Any, job_id: str) -> MinGpus | None:
        """Validate the ``POST /predictions/min-gpus`` response."""
        if not isinstance(data, dict):
            message = f"expected JSON object, got {type(data).__name__}"
            return self._handle_recoverable_error("invalid-answer", message, job_id)
        recommended = data.get("recommended")
        if not isinstance(recommended, bool):
            return self._handle_recoverable_error("invalid-answer", "'recommended' field must be a boolean", job_id)
        if not recommended:
            self.no_recommendation_count += 1
            return MinGpus(None)
        gpus = data.get("min_gpus")
        if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
            return self._handle_recoverable_error("invalid-answer", f"invalid 'min_gpus': {gpus!r}", job_id)
        self.answered_count += 1
        return MinGpus(gpus)

    def _parse_alpha_size(self, data: Any, job_id: str) -> AlphaSize | None:
        """Validate the ``POST /policies/alpha-fair`` response."""
        if not isinstance(data, dict):
            self._handle_recoverable_error("invalid-answer", f"expected JSON object, got {type(data).__name__}", job_id)
            return None
        recommended = data.get("recommended")
        if not isinstance(recommended, bool):
            self._handle_recoverable_error("invalid-answer", "'recommended' field must be a boolean", job_id)
            return None
        if not recommended:
            self.no_recommendation_count += 1
            return AlphaSize(None, None, None, None, data)

        def number(key: str) -> float | None:
            value = data.get(key)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"invalid '{key}': {value!r}")
            return float(value)

        try:
            gpus = data.get("gpus")
            if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
                raise ValueError(f"invalid 'gpus': {gpus!r}")
            answer = AlphaSize(gpus, number("gain"), number("throughput"), number("orig_throughput"), data)
        except ValueError as exc:
            self._handle_recoverable_error("invalid-answer", str(exc), job_id)
            return None
        self.answered_count += 1
        return answer

    @staticmethod
    def _parse_steps(raw: Any) -> tuple[SelectionStep, ...]:
        """The ``steps`` of a ``POST /policies/jain-fair`` response: [{"step": str, "candidates": [{"gpus": int,
        ...}]}]; () when absent. Raises ValueError when malformed."""
        if raw is None:
            return ()
        if not isinstance(raw, list):
            raise ValueError("'steps' must be a list")
        steps = []
        for item in raw:
            if not isinstance(item, dict) or not isinstance(item.get("step"), str):
                raise ValueError(f"invalid entry in 'steps': {item!r}")
            candidates = item.get("candidates")
            if not isinstance(candidates, list) or not all(
                isinstance(c, dict) and isinstance(c.get("gpus"), int) and not isinstance(c.get("gpus"), bool)
                for c in candidates
            ):
                raise ValueError(f"invalid 'candidates' in step {item['step']!r}")
            steps.append(SelectionStep(item["step"], tuple(candidates)))
        return tuple(steps)

    def _parse_and_validate_response(self, data: Any, job_id: str) -> Recommendation | None:
        """Validate response object structure and field ranges."""
        if not isinstance(data, dict):
            return self._handle_recoverable_error("invalid-answer", f"expected JSON object, got {type(data).__name__}", job_id)

        recommended = data.get("recommended")
        if isinstance(recommended, bool):
            if not recommended:
                self.no_recommendation_count += 1
                self.last_fallback_reason = "no-recommendation"
                return None
        else:
            return self._handle_recoverable_error("invalid-answer", "'recommended' field must be a boolean", job_id)

        gpus = data.get("gpus")
        if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
            return self._handle_recoverable_error("invalid-answer", f"invalid recommended 'gpus': {gpus!r}", job_id)

        nodes = data.get("nodes")
        if nodes is not None:
            if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 1:
                return self._handle_recoverable_error("invalid-answer", f"invalid recommended 'nodes': {nodes!r}", job_id)

        est_duration_s = data.get("est_duration_s")
        if est_duration_s is not None:
            if (
                isinstance(est_duration_s, bool)
                or not isinstance(est_duration_s, (int, float))
                or not math.isfinite(est_duration_s)
                or est_duration_s <= 0
            ):
                return self._handle_recoverable_error("invalid-answer", f"invalid recommended 'est_duration_s': {est_duration_s!r}", job_id)

        est_duration_linear_s = data.get("est_duration_linear_s")
        if est_duration_linear_s is not None:
            if (
                isinstance(est_duration_linear_s, bool)
                or not isinstance(est_duration_linear_s, (int, float))
                or not math.isfinite(est_duration_linear_s)
                or est_duration_linear_s <= 0
            ):
                return self._handle_recoverable_error("invalid-answer", f"invalid 'est_duration_linear_s': {est_duration_linear_s!r}", job_id)

        self.answered_count += 1
        return Recommendation(
            gpus=int(gpus),
            nodes=int(nodes) if nodes is not None else None,
            duration_s=float(est_duration_s) if est_duration_s is not None else None,
            est_duration_linear_s=float(est_duration_linear_s) if est_duration_linear_s is not None else None,
        )

    def _handle_http_error(self, code: int, reason: str, job_id: str) -> None:
        raise RuntimeError(f"recommendation service returned HTTP {code} for job {job_id}: {reason}")

    def _handle_recoverable_error(self, reason: Literal["timeout", "unavailable", "service-error", "invalid-answer"], msg: str, job_id: str) -> None:
        if self.on_error == "fail":
            raise RuntimeError(f"recommendation service error ({reason}) for job {job_id}: {msg}")
        self.fallbacks[reason] += 1
        self.last_fallback_reason = reason
        return None