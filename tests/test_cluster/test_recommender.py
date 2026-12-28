"""Unit and integration tests for RecommendationClient and recommendation service contract."""

from __future__ import annotations

import dataclasses
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import urlparse

import pytest

from kavier.sdk.cluster.core.admission.recommender import (
    MAX_BODY_BYTES,
    Recommendation,
    RecommendationClient,
    RecommendationRequest,
    _validate_loopback_url,
)


class _FakeServiceHandler(BaseHTTPRequestHandler):
    """Configurable fake HTTP handler for testing RecommendationClient."""

    # Handlers can set these on the server instance
    # server.health_status = 200, server.health_body = {"status": "ok"}
    # server.recommend_responses = [ ... ] or handler function

    def log_message(self, format: str, *args: Any) -> None:
        pass  # Suppress logging in tests

    def do_GET(self) -> None:
        if self.path == "/health":
            status = getattr(self.server, "health_status", 200)
            body = getattr(self.server, "health_body", {"status": "ok"})
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if isinstance(body, (dict, list)):
                self.wfile.write(json.dumps(body).encode("utf-8"))
            elif isinstance(body, bytes):
                self.wfile.write(body)
            elif isinstance(body, str):
                self.wfile.write(body.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        if getattr(self.server, "delay_s", 0) > 0:
            time.sleep(self.server.delay_s)

        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/predictions/duration")
            self.end_headers()
            return

        if self.path == "/predictions/duration":
            content_length = int(self.headers.get("Content-Length", 0))
            req_body = self.rfile.read(content_length)
            try:
                parsed_json = json.loads(req_body.decode("utf-8"))
            except Exception:
                parsed_json = None

            if hasattr(self.server, "received_requests"):
                self.server.received_requests.append((parsed_json, req_body))

            custom_handler = getattr(self.server, "recommend_handler", None)
            if custom_handler:
                status, headers, resp_body = custom_handler(parsed_json, req_body)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                if isinstance(resp_body, bytes):
                    self.wfile.write(resp_body)
                elif isinstance(resp_body, str):
                    self.wfile.write(resp_body.encode("utf-8"))
                elif isinstance(resp_body, (dict, list)):
                    self.wfile.write(json.dumps(resp_body).encode("utf-8"))
                return

            status = getattr(self.server, "recommend_status", 200)
            body = getattr(self.server, "recommend_body", {
                "job_id": parsed_json.get("job_id") if parsed_json else "test",
                "recommended": True,
                "gpus": 32,
                "nodes": 4,
                "est_duration_s": 28249.88,
                "est_duration_linear_s": 7800.5,
            })
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if isinstance(body, (dict, list)):
                self.wfile.write(json.dumps(body).encode("utf-8"))
            elif isinstance(body, bytes):
                self.wfile.write(body)
            elif isinstance(body, str):
                self.wfile.write(body.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture
def fake_service():
    """Starts a fake recommendation service on 127.0.0.1:0 in a daemon thread."""
    server = HTTPServer(("127.0.0.1", 0), _FakeServiceHandler)
    server.received_requests = []
    server.delay_s = 0
    server.health_status = 200
    server.health_body = {"status": "ok"}
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.url = url
    yield server
    server.shutdown()
    server.server_close()


def _valid_request(
    job_id: str = "fa814613-3233-48a2-9969-2e1684b0f22f.yaml",
    orig_gpus: int = 8,
    orig_nodes: int = 1,
    target_gpus: int | None = 64,
    target_nodes: int | None = 8,
    train_runtime_s: float | None = 3993.77,
    duration_s: float = 31202.0,
    training: dict[str, Any] | None = None,
    training_time_s: float | None = None,
) -> RecommendationRequest:
    if training is None:
        training = {
            "model_name": "granite-3.1-8b-instruct",
            "method": "full",
            "tokens_per_sample": 20000,
            "batch_size": 8,
            "per_device_batch_size": 1,
        }
    return RecommendationRequest(
        job_id=job_id,
        training=training,
        orig_gpus=orig_gpus,
        orig_nodes=orig_nodes,
        target_gpus=target_gpus,
        target_nodes=target_nodes,
        train_runtime_s=train_runtime_s,
        duration_s=duration_s,
        training_time_s=training_time_s,
    )


# ---------------------------------------------------------------- URL & init validation


def test_url_validation() -> None:
    assert _validate_loopback_url("http://127.0.0.1:8765") == "http://127.0.0.1:8765"
    assert _validate_loopback_url("http://localhost:8765/") == "http://localhost:8765"
    assert _validate_loopback_url("http://[::1]:8765") == "http://[::1]:8765"

    with pytest.raises(ValueError, match="scheme"):
        _validate_loopback_url("https://127.0.0.1:8765")

    with pytest.raises(ValueError, match="loopback"):
        _validate_loopback_url("http://example.com:8765")

    with pytest.raises(ValueError, match="invalid"):
        _validate_loopback_url("")


def test_client_init_validation() -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        RecommendationClient("http://127.0.0.1:8765", timeout_s=0)
    with pytest.raises(ValueError, match="on_error"):
        RecommendationClient("http://127.0.0.1:8765", on_error="bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------- preflight check_service


def test_check_service_success(fake_service) -> None:
    client = RecommendationClient(fake_service.url)
    client.check_service()


def test_check_service_unreachable() -> None:
    # Port 1 is not open
    client = RecommendationClient("http://127.0.0.1:1", timeout_s=0.5)
    with pytest.raises(RuntimeError, match="not reachable"):
        client.check_service()


def test_check_service_bad_status(fake_service) -> None:
    fake_service.health_status = 500
    client = RecommendationClient(fake_service.url)
    with pytest.raises(RuntimeError, match="500"):
        client.check_service()


def test_check_service_invalid_body(fake_service) -> None:
    fake_service.health_body = {"status": "error"}
    client = RecommendationClient(fake_service.url)
    with pytest.raises(RuntimeError, match="invalid health response"):
        client.check_service()


# ---------------------------------------------------------------- request formatting & response parsing


def test_successful_recommendation(fake_service) -> None:
    client = RecommendationClient(fake_service.url)
    req = _valid_request()
    rec = client.predict_duration(req)

    assert rec == Recommendation(
        gpus=32,
        nodes=4,
        duration_s=28249.88,
        est_duration_linear_s=7800.5,
    )
    assert client.requests_count == 1
    assert client.answered_count == 1
    assert client.no_recommendation_count == 0
    assert sum(client.fallbacks.values()) == 0

    # Verify request payload shape sent over HTTP
    assert len(fake_service.received_requests) == 1
    payload, raw = fake_service.received_requests[0]
    assert payload == {
        "job_id": "fa814613-3233-48a2-9969-2e1684b0f22f.yaml",
        "training": {
            "model_name": "granite-3.1-8b-instruct",
            "method": "full",
            "tokens_per_sample": 20000,
            "batch_size": 8,
            "per_device_batch_size": 1,
        },
        "resources": {"gpus": 8, "nodes": 1},
        "output": {"train_runtime": 3993.77, "duration_s": 31202.0, "training_time_seconds": None},
        "admission_policy": {"new_gpus": 64, "new_nodes": 8},
    }


def test_training_time_seconds_sent_in_output(fake_service) -> None:
    client = RecommendationClient(fake_service.url)
    client.predict_duration(_valid_request(training_time_s=31030.25856))
    output = fake_service.received_requests[0][0]["output"]
    assert output == {"train_runtime": 3993.77, "duration_s": 31202.0, "training_time_seconds": 31030.25856}


def test_throughputs_sent_when_set(fake_service) -> None:
    client = RecommendationClient(fake_service.url)
    client.predict_duration(dataclasses.replace(_valid_request(), new_throughput=56.5, orig_throughput=20.0))
    payload = fake_service.received_requests[0][0]
    assert (payload["new_throughput"], payload["orig_throughput"]) == (56.5, 20.0)
    client.predict_duration(_valid_request())
    assert "new_throughput" not in fake_service.received_requests[1][0]
    assert "orig_throughput" not in fake_service.received_requests[1][0]


def test_optional_per_device_batch_size_omitted_when_none(fake_service) -> None:
    client = RecommendationClient(fake_service.url)
    training = {
        "model_name": "granite-3.1-8b-instruct",
        "method": "full",
        "tokens_per_sample": 20000,
        "batch_size": 8,
    }
    req = _valid_request(training=training)
    client.predict_duration(req)
    payload = fake_service.received_requests[0][0]
    assert "per_device_batch_size" not in payload["training"]


def test_null_train_runtime_s(fake_service) -> None:
    client = RecommendationClient(fake_service.url)
    req = _valid_request(train_runtime_s=None)
    fake_service.recommend_body = {
        "job_id": req.job_id,
        "recommended": True,
        "gpus": 16,
        "nodes": 2,
        "est_duration_s": None,
        "est_duration_linear_s": None,
    }
    rec = client.predict_duration(req)
    assert rec.duration_s is None
    payload = fake_service.received_requests[0][0]
    assert payload["output"]["train_runtime"] is None


def test_recommended_false_returns_none_in_both_modes(fake_service) -> None:
    fake_service.recommend_body = {
        "job_id": "job1",
        "recommended": False,
    }
    # fail mode
    client_fail = RecommendationClient(fake_service.url, on_error="fail")
    assert client_fail.predict_duration(_valid_request()) is None
    assert client_fail.no_recommendation_count == 1
    assert client_fail.last_fallback_reason == "no-recommendation"

    # fallback mode
    client_fallback = RecommendationClient(fake_service.url, on_error="fallback")
    assert client_fallback.predict_duration(_valid_request()) is None
    assert client_fallback.no_recommendation_count == 1
    assert client_fallback.last_fallback_reason == "no-recommendation"


# ---------------------------------------------------------------- error handling table (Section 2.3)


def test_http_400_always_aborts_with_service_error(fake_service) -> None:
    fake_service.recommend_status = 400
    fake_service.recommend_body = {"error": "invalid request: unknown model"}

    for on_error in ("fail", "fallback"):
        client = RecommendationClient(fake_service.url, on_error=on_error)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="invalid request: unknown model"):
            client.predict_duration(_valid_request())


def test_http_404_always_aborts(fake_service) -> None:
    fake_service.recommend_status = 404
    fake_service.recommend_body = "Not found"

    for on_error in ("fail", "fallback"):
        client = RecommendationClient(fake_service.url, on_error=on_error)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="HTTP 404"):
            client.predict_duration(_valid_request())


def test_http_500_service_error(fake_service) -> None:
    fake_service.recommend_status = 500
    fake_service.recommend_body = {"error": "the recommender failed"}

    client_fail = RecommendationClient(fake_service.url, on_error="fail")
    with pytest.raises(RuntimeError, match="service-error"):
        client_fail.predict_duration(_valid_request())

    client_fallback = RecommendationClient(fake_service.url, on_error="fallback")
    assert client_fallback.predict_duration(_valid_request()) is None
    assert client_fallback.fallbacks["service-error"] == 1
    assert client_fallback.last_fallback_reason == "service-error"


def test_timeout_error(fake_service) -> None:
    fake_service.delay_s = 0.5

    client_fail = RecommendationClient(fake_service.url, timeout_s=0.1, on_error="fail")
    with pytest.raises(RuntimeError, match="timeout"):
        client_fail.predict_duration(_valid_request())

    client_fallback = RecommendationClient(fake_service.url, timeout_s=0.1, on_error="fallback")
    assert client_fallback.predict_duration(_valid_request()) is None
    assert client_fallback.fallbacks["timeout"] == 1
    assert client_fallback.last_fallback_reason == "timeout"


def test_connection_unavailable() -> None:
    # Port 1 is not open
    client_fail = RecommendationClient("http://127.0.0.1:1", timeout_s=0.5, on_error="fail")
    with pytest.raises(RuntimeError, match="unavailable"):
        client_fail.predict_duration(_valid_request())

    client_fallback = RecommendationClient("http://127.0.0.1:1", timeout_s=0.5, on_error="fallback")
    assert client_fallback.predict_duration(_valid_request()) is None
    assert client_fallback.fallbacks["unavailable"] == 1
    assert client_fallback.last_fallback_reason == "unavailable"


@pytest.mark.parametrize(
    "bad_body",
    [
        "not json at all",
        [1, 2, 3],  # JSON array instead of object
        {"job_id": "x"},  # missing 'recommended' boolean
        {"job_id": "x", "recommended": "true"},  # recommended is string, not bool
        {"job_id": "x", "recommended": True, "gpus": 0},  # gpus < 1
        {"job_id": "x", "recommended": True, "gpus": True},  # gpus is bool
        {"job_id": "x", "recommended": True, "gpus": 8, "nodes": 0},  # nodes < 1
        {"job_id": "x", "recommended": True, "gpus": 8, "est_duration_s": -10},  # negative duration
        {"job_id": "x", "recommended": True, "gpus": 8, "est_duration_s": "fast"},
    ],
)
def test_invalid_answer_handling(fake_service, bad_body) -> None:
    fake_service.recommend_body = bad_body

    client_fail = RecommendationClient(fake_service.url, on_error="fail")
    with pytest.raises(RuntimeError, match="invalid-answer"):
        client_fail.predict_duration(_valid_request())

    client_fallback = RecommendationClient(fake_service.url, on_error="fallback")
    assert client_fallback.predict_duration(_valid_request()) is None
    assert client_fallback.fallbacks["invalid-answer"] == 1
    assert client_fallback.last_fallback_reason == "invalid-answer"


def test_oversized_response_body(fake_service) -> None:
    fake_service.recommend_body = "x" * (MAX_BODY_BYTES + 10)

    client_fail = RecommendationClient(fake_service.url, on_error="fail")
    with pytest.raises(RuntimeError, match="invalid-answer"):
        client_fail.predict_duration(_valid_request())

    client_fallback = RecommendationClient(fake_service.url, on_error="fallback")
    assert client_fallback.predict_duration(_valid_request()) is None
    assert client_fallback.fallbacks["invalid-answer"] == 1


# ---------------------------------------------------------------- missing attributes validation (Section 2.5)


@pytest.mark.parametrize(
    "kw,missing_field",
    [
        ({"job_id": ""}, "job_id"),
        ({"orig_gpus": 0}, "orig_gpus"),
        ({"orig_nodes": 0}, "orig_nodes"),
        ({"duration_s": -1}, "duration_s"),
        ({"training": {"method": "f", "tokens_per_sample": 100, "batch_size": 8}}, "training.model_name"),
        ({"training": {"model_name": "m", "tokens_per_sample": 100, "batch_size": 8}}, "training.method"),
        ({"training": {"model_name": "m", "method": "f", "batch_size": 8}}, "training.tokens_per_sample"),
        ({"training": {"model_name": "m", "method": "f", "tokens_per_sample": 100}}, "training.batch_size"),
        ({"target_gpus": None}, "target_gpus"),
        ({"target_nodes": None}, "target_nodes"),
    ],
)
def test_missing_required_request_field_aborts(fake_service, kw, missing_field) -> None:
    req_kwargs = {
        "job_id": "test-job",
        "training": {"model_name": "m", "method": "f", "tokens_per_sample": 100, "batch_size": 8},
        "orig_gpus": 8,
        "orig_nodes": 1,
        "target_gpus": 32,
        "target_nodes": 4,
        "train_runtime_s": 100.0,
        "duration_s": 500.0,
    }
    req_kwargs.update(kw)
    req = RecommendationRequest(**req_kwargs)

    for on_error in ("fail", "fallback"):
        client = RecommendationClient(fake_service.url, on_error=on_error)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=missing_field):
            client.predict_duration(req)

    # Confirm no request was sent over HTTP
    assert len(fake_service.received_requests) == 0


# ---------------------------------------------------------------- selection rule, efficiency floor, scheduling policy


def test_client_init_validation_of_selection_options() -> None:
    with pytest.raises(ValueError, match="min_efficiency_ratio"):
        RecommendationClient("http://127.0.0.1:8765", min_efficiency_ratio=1.5)
    with pytest.raises(ValueError, match="scheduling_policy"):
        RecommendationClient("http://127.0.0.1:8765", scheduling_policy="lifo")  # type: ignore[arg-type]


def test_duration_request_carries_the_scheduling_policy_only_when_set(fake_service) -> None:
    RecommendationClient(fake_service.url).predict_duration(_valid_request())
    RecommendationClient(fake_service.url, scheduling_policy="backfill").predict_duration(_valid_request())
    plain, with_policy = (body for body, _ in fake_service.received_requests)
    assert "scheduling_policy" not in plain
    assert with_policy["scheduling_policy"] == "backfill"


def test_recommend_request_carries_rule_efficiency_floor_and_scheduling_policy_only_when_set(monkeypatch) -> None:
    from kavier.sdk.cluster.core.admission.recommender import CandidatesRequest

    request = CandidatesRequest(
        job_id="a.yaml",
        training={"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 1},
        candidates=((1, 0.5), (2, 0.7)),
        max_nodes=1,
        orig_gpus=1,
    )
    sent: list[dict[str, Any]] = []

    def run(client: RecommendationClient) -> dict[str, Any]:
        monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: sent.append(payload) or {"recommended": False})
        client.recommend_jain_fair(request)
        return sent[-1]

    plain = run(RecommendationClient("http://127.0.0.1:8765"))
    assert not {"selection_rule", "min_efficiency_ratio", "scheduling_policy"} & plain.keys()
    full = run(RecommendationClient(
        "http://127.0.0.1:8765",
        selection_rule="pick_most_efficient_among_fairest",
        min_efficiency_ratio=0.2,
        scheduling_policy="fcfs",
    ))
    assert full["selection_rule"] == "pick_most_efficient_among_fairest"
    assert full["min_efficiency_ratio"] == 0.2
    assert full["scheduling_policy"] == "fcfs"


def test_best_candidate_reads_the_original_throughput_and_reports_no_valid_size(monkeypatch) -> None:
    from kavier.sdk.cluster.core.admission.recommender import CandidatesRequest

    request = CandidatesRequest(
        job_id="a.yaml",
        training={"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 1},
        candidates=((1, 0.5), (2, 0.7)),
        max_nodes=1,
        orig_gpus=2,
    )
    client = RecommendationClient("http://127.0.0.1:8765")
    answer = {"recommended": True, "gpus": 1, "nodes": 1, "throughput": 10.0, "jain_index": 0.5, "throughput_gain": 0.0}

    def answers(body: dict[str, Any]) -> None:
        monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: body)

    answers({**answer, "orig_throughput": 18.0})
    assert client.recommend_jain_fair(request).orig_throughput == 18.0
    answers({**answer, "orig_throughput": None})
    assert client.recommend_jain_fair(request).orig_throughput is None
    answers(answer)  # an older service without the field
    assert client.recommend_jain_fair(request).orig_throughput is None
    answers({"recommended": False})
    assert client.recommend_jain_fair(request) is None
    assert client.last_fallback_reason == "no-valid-size"
    assert client.no_recommendation_count == 1


def test_the_rule_of_a_request_replaces_the_rule_of_the_client(monkeypatch) -> None:
    from kavier.sdk.cluster.core.admission.recommender import CandidatesRequest

    training = {"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 1}
    client = RecommendationClient("http://127.0.0.1:8765", selection_rule="of-the-client")
    sent: list[Any] = []
    monkeypatch.setattr(
        client, "_post_json",
        lambda path, payload, job_id: sent.append(payload["selection_rule"]) or {"recommended": False})
    for rule in ("fairest", None):
        client.recommend_jain_fair(CandidatesRequest("a.yaml", training, ((1, 0.5),), 1, 1, selection_rule=rule))
    assert sent == ["fairest", "of-the-client"]  # only for that request


def test_the_minimum_gpus_are_read_from_the_answer_also_without_a_size(monkeypatch) -> None:
    from kavier.sdk.cluster.core.admission.recommender import CandidatesRequest

    training = {"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 1}
    request = CandidatesRequest("a.yaml", training, ((1, 0.5), (2, 0.7)), 1, 1)
    client = RecommendationClient("http://127.0.0.1:8765", on_error="fallback")
    best = {"recommended": True, "gpus": 2, "nodes": 1, "throughput": None, "jain_index": 0.7, "throughput_gain": 0.0}

    class _Response(io.BytesIO):
        status = 200

    def ask(body: Any) -> tuple[bool, int | None, str | None]:
        monkeypatch.setattr(client._opener, "open", lambda req, timeout: _Response(json.dumps(body).encode()))
        return client.recommend_jain_fair(request) is not None, client.last_min_gpus, client.last_fallback_reason

    assert ask({**best, "min_gpus": 2}) == (True, 2, None)
    assert ask({"recommended": False, "min_gpus": 4}) == (False, 4, "no-valid-size")
    assert ask([]) == (False, None, "invalid-answer")  # the minimum of the earlier answer is not kept
    assert ask({**best, "min_gpus": None}) == (True, None, None)
    assert ask({**best, "min_gpus": 0}) == (False, None, "invalid-answer")


@pytest.mark.parametrize("record", [True, False])
def test_selections_are_kept_only_when_recorded(monkeypatch, record: bool) -> None:
    # Only the details JSON reads the selections, so they are not kept without it
    from kavier.sdk.cluster.core.admission.recommender import CandidatesRequest

    request = CandidatesRequest(
        job_id="a.yaml",
        training={"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 1},
        candidates=((1, 0.5), (2, 0.7)),
        max_nodes=1,
        orig_gpus=2,
    )
    client = RecommendationClient("http://127.0.0.1:8765", record_selections=record)
    answer = {"recommended": True, "gpus": 1, "nodes": 1, "throughput": 10.0, "jain_index": 0.5, "throughput_gain": 0.0}
    monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: answer)
    assert client.recommend_jain_fair(request).gpus == 1  # the answer is the same either way
    assert list(client.selections) == (["a.yaml"] if record else [])


def test_recommend_request_carries_the_flags_as_is_only_when_set(monkeypatch) -> None:
    from kavier.sdk.cluster.core.admission.recommender import CandidatesRequest

    request = CandidatesRequest(
        job_id="a.yaml",
        training={"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 1},
        candidates=((1, 0.5), (2, 0.7)),
        max_nodes=1,
        orig_gpus=1,
    )
    sent: list[dict[str, Any]] = []

    def run(client: RecommendationClient) -> dict[str, Any]:
        monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: sent.append(payload) or {"recommended": False})
        client.recommend_jain_fair(request)
        return sent[-1]

    assert "flags" not in run(RecommendationClient("http://127.0.0.1:8765"))
    assert "flags" not in run(RecommendationClient("http://127.0.0.1:8765", flags=[]))
    # kavier does not look at the flags: an unknown flag is sent untouched (the service validates it)
    flags = ["--max-shrink-slowdown", "1.5", "--unknown-to-kavier", "x"]
    assert run(RecommendationClient("http://127.0.0.1:8765", flags=flags))["flags"] == flags



# ---------------------------------------------------------------- POST /predictions/min-gpus


def _min_gpus_request(**training: Any):  # noqa: ANN202
    from kavier.sdk.cluster.core.admission.recommender import MinGpusRequest

    fields = {"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 8, "per_device_batch_size": 1}
    return MinGpusRequest(job_id="a.yaml", training={**fields, **training})


def test_min_gpus_sends_the_job_and_reads_the_minimum_or_no_answer(monkeypatch) -> None:
    from kavier.sdk.cluster.core.admission.recommender import MinGpus

    client = RecommendationClient("http://127.0.0.1:8765")
    sent: list[tuple[str, dict[str, Any]]] = []

    def answers(body: Any) -> None:
        monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: sent.append((path, payload)) or body)

    answers({"job_id": "a.yaml", "recommended": True, "min_gpus": 4})
    assert client.predict_min_gpus(_min_gpus_request()) == MinGpus(4)
    assert sent[-1] == ("/predictions/min-gpus", {
        "job_id": "a.yaml", "training": {"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 8},
    })
    answers({"job_id": "a.yaml", "recommended": False, "min_gpus": None})
    assert client.predict_min_gpus(_min_gpus_request()) == MinGpus(None)
    assert (client.answered_count, client.no_recommendation_count) == (1, 1)


@pytest.mark.parametrize("body", [[], {"recommended": "yes"}, {"recommended": True, "min_gpus": 0},
                                  {"recommended": True, "min_gpus": True}, {"recommended": True}])
def test_min_gpus_invalid_answer(monkeypatch, body: Any) -> None:
    for on_error in ("fail", "fallback"):
        client = RecommendationClient("http://127.0.0.1:8765", on_error=on_error)  # type: ignore[arg-type]
        monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: body)
        if on_error == "fail":
            with pytest.raises(RuntimeError, match="invalid-answer"):
                client.predict_min_gpus(_min_gpus_request())
        else:
            assert client.predict_min_gpus(_min_gpus_request()) is None
            assert client.fallbacks["invalid-answer"] == 1 and client.last_fallback_reason == "invalid-answer"


def test_min_gpus_missing_training_field_aborts_before_any_request(monkeypatch) -> None:
    client = RecommendationClient("http://127.0.0.1:8765")
    monkeypatch.setattr(client, "_post_json", lambda *args: pytest.fail("no request expected"))
    with pytest.raises(ValueError, match="training.batch_size"):
        client.predict_min_gpus(_min_gpus_request(batch_size=None))


def test_min_gpus_unreachable_service() -> None:
    with pytest.raises(RuntimeError, match="unavailable"):
        RecommendationClient("http://127.0.0.1:1", timeout_s=0.5, on_error="fail").predict_min_gpus(_min_gpus_request())
    client = RecommendationClient("http://127.0.0.1:1", timeout_s=0.5, on_error="fallback")
    assert client.predict_min_gpus(_min_gpus_request()) is None
    assert client.last_fallback_reason == "unavailable"


# ---------------------------------------------------------------- POST /policies/alpha-fair (alpha-fair-thr-resize)


def _alpha_size_request(**training: Any):  # noqa: ANN202
    from kavier.sdk.cluster.core.admission.recommender import AlphaSizeRequest

    fields = {"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 8}
    return AlphaSizeRequest(
        job_id="a.yaml", training={**fields, **training}, orig_gpus=4, candidate_gpus=(1, 2, 4, 8), max_nodes=2,
        free_gpus=12, bar=0.25,
        now_s=30.0, trace_start_s=0.0, recent_submits_s=(0.0, 10.0), mean_duration_s=50.0,
    )


def test_alpha_size_sends_the_state_and_reads_the_size_or_no_answer(monkeypatch) -> None:
    from kavier.sdk.cluster.core.admission.recommender import AlphaSize

    client = RecommendationClient("http://127.0.0.1:8765", flags=["--alpha-threshold", "0.7"], scheduling_policy="fcfs")
    sent: list[tuple[str, dict[str, Any]]] = []

    def answers(body: Any) -> None:
        monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: sent.append((path, payload)) or body)

    body = {"job_id": "a.yaml", "recommended": True, "gpus": 6, "gain": 0.2, "throughput": 30, "orig_throughput": 20.0}
    answers(body)
    assert client.recommend_alpha_fair(_alpha_size_request()) == AlphaSize(6, 0.2, 30.0, 20.0, body)
    assert sent[-1] == ("/policies/alpha-fair", {
        "job_id": "a.yaml", "training": {"model_name": "m", "method": "full", "tokens_per_sample": 1, "batch_size": 8},
        "orig_gpus": 4, "candidate_gpus": [1, 2, 4, 8], "max_nodes": 2, "free_gpus": 12, "bar": 0.25, "now_s": 30.0,
        "trace_start_s": 0.0,
        "recent_submits_s": [0.0, 10.0], "mean_duration_s": 50.0, "flags": ["--alpha-threshold", "0.7"],
        "scheduling_policy": "fcfs",
    })
    answers({"job_id": "a.yaml", "recommended": True, "gpus": 6, "gain": None, "throughput": None})
    assert client.recommend_alpha_fair(_alpha_size_request()).gain is None  # unknown values stay None
    answers({"job_id": "a.yaml", "recommended": False, "gpus": None})
    assert client.recommend_alpha_fair(_alpha_size_request()).gpus is None
    assert (client.answered_count, client.no_recommendation_count) == (2, 1)


@pytest.mark.parametrize("body", [[], {"recommended": "yes"}, {"recommended": True, "gpus": 0},
                                  {"recommended": True, "gpus": True}, {"recommended": True},
                                  {"recommended": True, "gpus": 2, "gain": "high"},
                                  {"recommended": True, "gpus": 2, "throughput": float("nan")}])
def test_alpha_size_invalid_answer(monkeypatch, body: Any) -> None:
    for on_error in ("fail", "fallback"):
        client = RecommendationClient("http://127.0.0.1:8765", on_error=on_error)  # type: ignore[arg-type]
        monkeypatch.setattr(client, "_post_json", lambda path, payload, job_id: body)
        if on_error == "fail":
            with pytest.raises(RuntimeError, match="invalid-answer"):
                client.recommend_alpha_fair(_alpha_size_request())
        else:
            assert client.recommend_alpha_fair(_alpha_size_request()) is None
            assert client.fallbacks["invalid-answer"] == 1 and client.last_fallback_reason == "invalid-answer"


def test_alpha_size_missing_training_field_aborts_before_any_request(monkeypatch) -> None:
    client = RecommendationClient("http://127.0.0.1:8765")
    monkeypatch.setattr(client, "_post_json", lambda *args: pytest.fail("no request expected"))
    with pytest.raises(ValueError, match="training.batch_size"):
        client.recommend_alpha_fair(_alpha_size_request(batch_size=None))
