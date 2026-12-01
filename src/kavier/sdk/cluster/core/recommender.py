"""Recommendation client and data classes for kavier's admission policy.

Stdlib-only HTTP client that communicates with an external recommendation service.
"""

from __future__ import annotations

import json
import math
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from kavier.sdk.cluster.core.admission import FairnessSpec

MAX_BODY_BYTES = 1024 * 1024  # 1 MiB


@dataclass(frozen=True)
class RecommendationRequest:
    """A request to the recommendation service for a job the policy decided to resize."""

    job_id: str
    direction: Literal["up", "down"]
    training: Mapping[str, Any]
    orig_gpus: int
    orig_nodes: int
    target_gpus: int | None
    target_nodes: int | None
    train_runtime_s: float | None
    duration_s: float
    training_time_s: float | None = None  # metadata.training_time_seconds; None when the trace has no such column
    cluster_capacity_gpus: int | None = None  # total GPUs of the cluster: the service never recommends more (None = no limit)
    # every size the policy weighed, best Jain index first; () = not sent
    targets_by_fairness: tuple[FairnessSpec, ...] = ()


@dataclass(frozen=True)
class Recommendation:
    """A recommendation returned by the recommendation service (or loaded from file)."""

    gpus: int
    nodes: int | None = None
    duration_s: float | None = None
    est_duration_linear_s: float | None = None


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
    if request.direction not in ("up", "down"):
        raise ValueError(f"admission recommender: job {request.job_id!r} has invalid direction {request.direction!r}")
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

    if request.direction == "up":
        if (
            isinstance(request.target_gpus, bool)
            or not isinstance(request.target_gpus, int)
            or request.target_gpus < 1
        ):
            raise ValueError(
                f"admission recommender: job {request.job_id!r} is missing required attribute 'target_gpus'"
            )
        if (
            isinstance(request.target_nodes, bool)
            or not isinstance(request.target_nodes, int)
            or request.target_nodes < 1
        ):
            raise ValueError(
                f"admission recommender: job {request.job_id!r} is missing required attribute 'target_nodes'"
            )


class RecommendationClient:
    """HTTP client for querying an external recommendation service."""

    def __init__(
        self,
        url: str,
        timeout_s: float = 120.0,
        on_error: Literal["fail", "fallback"] = "fail",
    ) -> None:
        self.url = _validate_loopback_url(url)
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

    def recommend(self, request: RecommendationRequest) -> Recommendation | None:
        """Query the service for a recommendation for ``request``."""
        _validate_request_fields(request)
        self.requests_count += 1
        self.last_fallback_reason = None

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

        admission_policy_payload: dict[str, Any] = {"resize": request.direction}
        if request.cluster_capacity_gpus is not None:
            admission_policy_payload["cluster_capacity_gpus"] = request.cluster_capacity_gpus
        if request.direction == "up":
            admission_policy_payload["new_gpus"] = request.target_gpus
            admission_policy_payload["new_nodes"] = request.target_nodes
        else:
            if request.target_gpus is not None:
                admission_policy_payload["target_gpu"] = request.target_gpus
            if request.target_nodes is not None:
                admission_policy_payload["target_nodes"] = request.target_nodes
        if request.targets_by_fairness:
            admission_policy_payload["targets_by_fairness"] = [asdict(t) for t in request.targets_by_fairness]

        payload = {
            "job_id": request.job_id,
            "training": training_payload,
            "resources": resources_payload,
            "output": output_payload,
            "admission_policy": admission_policy_payload,
        }

        body_bytes = json.dumps(payload).encode("utf-8")
        req_url = f"{self.url}/recommend"
        req = urllib.request.Request(
            req_url,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    self._handle_http_error(resp.status, f"HTTP {resp.status}", request.job_id)
                raw = resp.read(MAX_BODY_BYTES + 1)
                if len(raw) > MAX_BODY_BYTES:
                    return self._handle_recoverable_error("invalid-answer", f"response body exceeds {MAX_BODY_BYTES} bytes", request.job_id)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    return self._handle_recoverable_error("invalid-answer", f"malformed JSON: {exc}", request.job_id)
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
                raise RuntimeError(f"recommendation service rejected request for job {request.job_id}: {msg}") from exc
            if 400 <= exc.code < 500:
                raise RuntimeError(f"recommendation service returned HTTP {exc.code} for job {request.job_id}: {exc.reason}") from exc
            # 5xx
            return self._handle_recoverable_error(
                "service-error", f"HTTP {exc.code} ({error_body or exc.reason})", request.job_id
            )
        except (socket.timeout, TimeoutError) as exc:
            return self._handle_recoverable_error("timeout", str(exc), request.job_id)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                return self._handle_recoverable_error("timeout", str(exc.reason), request.job_id)
            if isinstance(exc.reason, (ConnectionRefusedError, ConnectionResetError, BrokenPipeError)) or "refused" in str(exc.reason).lower():
                return self._handle_recoverable_error("unavailable", str(exc.reason), request.job_id)
            return self._handle_recoverable_error("unavailable", str(exc.reason), request.job_id)
        except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError, ConnectionError) as exc:
            return self._handle_recoverable_error("unavailable", str(exc), request.job_id)
        except Exception as exc:
            return self._handle_recoverable_error("invalid-answer", str(exc), request.job_id)

        return self._parse_and_validate_response(data, request.job_id)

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
