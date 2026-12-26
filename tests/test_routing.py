from unittest.mock import patch
import httpx
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import settings
from app.registry import (
    workers,
    metrics,
    update_worker_status,
    get_least_busy_worker,
    acquire_worker,
    release_worker,
)

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-gateway-key"}


@pytest.fixture(autouse=True)
def reset_registry_and_auth():
    orig_keys = settings.gateway_api_keys
    orig_secret = settings.worker_shared_secret
    settings.gateway_api_keys = "test-gateway-key"
    settings.worker_shared_secret = "test-worker-secret-0123456789abcdef"
    workers.clear()
    yield
    workers.clear()
    settings.gateway_api_keys = orig_keys
    settings.worker_shared_secret = orig_secret


def test_no_workers_available():
    payload = {"model": "dummy", "messages": [{"role": "user", "content": "hi"}]}
    response = client.post("/v1/chat/completions", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 503


def test_heartbeat_preserves_inflight():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    assert workers["worker1"]["inflight"] == 0

    acquire_worker("worker1")
    assert workers["worker1"]["inflight"] == 1

    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 20.0)
    assert workers["worker1"]["inflight"] == 1

    release_worker("worker1")
    assert workers["worker1"]["inflight"] == 0


def test_routing_picks_lower_inflight():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    update_worker_status("worker2", "localhost", 8002, "ready", 0, "dummy", 10.0)

    acquire_worker("worker1")
    assert get_least_busy_worker() == "worker2"


def test_retry_on_worker_failure():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    update_worker_status("worker2", "localhost", 8002, "ready", 0, "dummy", 10.0)

    class MockResponse:
        def __init__(self, status_code, json_data):
            self.status_code = status_code
            self._json = json_data

        def json(self):
            return self._json

    side_effect = [
        httpx.ConnectError("Connection refused"),
        MockResponse(200, {"choices": []})
    ]

    with patch("httpx.AsyncClient.send", side_effect=side_effect):
        response = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert workers["worker1"]["status"] == "OFFLINE"
    assert workers["worker2"]["status"] == "ready"


def test_retry_fails_all():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)

    with patch("httpx.AsyncClient.send", side_effect=httpx.ConnectError("Connection refused")):
        response = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert response.status_code == 502
    assert workers["worker1"]["status"] == "OFFLINE"


def test_no_retry_on_4xx():
    initial_failed = metrics["failed_requests"]
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    update_worker_status("worker2", "localhost", 8002, "ready", 0, "dummy", 10.0)

    class MockResponse:
        def __init__(self, status_code, json_data):
            self.status_code = status_code
            self._json = json_data
            self.headers = {"content-type": "application/json"}

        def json(self):
            return self._json

        async def aread(self):
            pass

        async def aclose(self):
            pass

    with patch("httpx.AsyncClient.send", return_value=MockResponse(429, {"error": "Too Many Requests"})):
        response = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert response.status_code == 429
    assert workers["worker1"]["status"] == "ready"
    assert metrics["failed_requests"] == initial_failed + 1


def test_pruned_worker_during_inflight_no_keyerror():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)

    def prune_and_fail(*args, **kwargs):
        workers.clear()
        raise httpx.ConnectError("Connection refused")

    with patch("httpx.AsyncClient.send", side_effect=prune_and_fail):
        response = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert response.status_code == 502


def test_stream_error_closes_upstream_response():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    closed = {"count": 0}

    class MockStreamErrorResponse:
        def __init__(self, status_code):
            self.status_code = status_code
            self.text = "error"

        def json(self):
            return {"error": "bad"}

        async def aread(self):
            pass

        async def aclose(self):
            closed["count"] += 1

    with patch("httpx.AsyncClient.send", return_value=MockStreamErrorResponse(500)):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "dummy", "messages": [], "stream": True},
            headers=AUTH_HEADERS,
        )

    assert response.status_code == 502
    assert closed["count"] == 1

    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    closed["count"] = 0
    with patch("httpx.AsyncClient.send", return_value=MockStreamErrorResponse(400)):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "dummy", "messages": [], "stream": True},
            headers=AUTH_HEADERS,
        )

    assert response.status_code == 400
    assert closed["count"] == 1


def test_get_workers_endpoint_returns_snapshot():
    empty = client.get("/workers", headers=AUTH_HEADERS)
    assert empty.status_code == 200
    assert empty.json() == {"workers": {}, "alive": 0, "total": 0}

    update_worker_status("w1", "localhost", 8001, "ready", 0, "m1", 10.0)
    update_worker_status("w2", "localhost", 8002, "OFFLINE", 0, "m2", 5.0)
    resp = client.get("/workers", headers=AUTH_HEADERS)
    assert resp.status_code == 200
    data = resp.json()
    assert data["alive"] == 1
    assert data["total"] == 2
    assert set(data["workers"].keys()) == {"w1", "w2"}


@pytest.mark.xfail(strict=True, reason="B-02: response.json() failure on 200 leaks inflight and records success")
def test_non_json_200_does_not_leak_inflight_or_record_success():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)

    class BadJsonResponse:
        status_code = 200

        def json(self):
            raise ValueError("Invalid JSON")

    safe_client = TestClient(app, raise_server_exceptions=False)
    with patch("httpx.AsyncClient.send", return_value=BadJsonResponse()):
        resp = safe_client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert resp.status_code >= 500
    assert workers["worker1"]["inflight"] == 0
    assert metrics["successful_requests"] == 0


def test_non_stream_500_marks_degraded_and_retries_once_counted():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    update_worker_status("worker2", "localhost", 8002, "ready", 0, "dummy", 10.0)

    class MockResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body

        def json(self):
            return self._body

    with patch("httpx.AsyncClient.send", side_effect=[MockResp(500, {}), MockResp(200, {"choices": []})]):
        resp = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert resp.status_code == 200
    assert workers["worker1"]["status"] == "degraded"
    assert workers["worker2"]["status"] == "ready"
    assert metrics["total_requests"] == 1
    assert metrics["successful_requests"] == 1
    assert metrics["failed_requests"] == 0


def test_max_retries_caps_attempts_leaving_fourth_worker_untouched():
    orig_retries = settings.max_retries
    settings.max_retries = 2
    try:
        for i in (1, 2, 3, 4):
            update_worker_status(f"w{i}", "localhost", 8000 + i, "ready", 0, "dummy", 10.0)

        class FailResp:
            status_code = 503

            def json(self):
                return {}

        with patch("httpx.AsyncClient.send", return_value=FailResp()) as mock_send:
            resp = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

        assert resp.status_code == 502
        assert mock_send.call_count == 3
        statuses = [workers[f"w{i}"]["status"] for i in (1, 2, 3, 4)]
        assert statuses.count("degraded") == 3
        assert statuses.count("ready") == 1
        assert metrics["total_requests"] == 1
        assert metrics["failed_requests"] == 1
    finally:
        settings.max_retries = orig_retries


def test_max_retries_zero_makes_single_attempt():
    orig_retries = settings.max_retries
    settings.max_retries = 0
    try:
        update_worker_status("w1", "localhost", 8001, "ready", 0, "dummy", 10.0)
        update_worker_status("w2", "localhost", 8002, "ready", 0, "dummy", 10.0)

        with patch("httpx.AsyncClient.send", side_effect=httpx.ConnectError("boom")) as mock_send:
            resp = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

        assert resp.status_code == 502
        assert mock_send.call_count == 1
    finally:
        settings.max_retries = orig_retries


@pytest.mark.parametrize("stream", [False, True])
def test_4xx_non_json_body_falls_back_to_generic_detail(stream):
    update_worker_status("w1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    closed = {"count": 0}

    class PlainText4xx:
        status_code = 400

        def json(self):
            raise ValueError("not json")

        async def aread(self):
            pass

        async def aclose(self):
            closed["count"] += 1

    with patch("httpx.AsyncClient.send", return_value=PlainText4xx()):
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "dummy", "messages": [], "stream": stream},
            headers=AUTH_HEADERS,
        )

    assert resp.status_code == 400
    assert resp.json()["detail"] == "Upstream request rejected"
    if stream:
        assert closed["count"] == 1


def test_worker_401_forwarded_without_retry_or_offline():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    update_worker_status("w2", "localhost", 8002, "ready", 0, "dummy", 10.0)

    class Auth401:
        status_code = 401

        def json(self):
            return {"detail": "Invalid worker secret"}

    with patch("httpx.AsyncClient.send", return_value=Auth401()) as mock_send:
        resp = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert resp.status_code == 401
    assert mock_send.call_count == 1
    assert workers["w1"]["status"] == "ready"
    assert metrics["failed_requests"] == 1


def test_read_timeout_marks_offline_and_retries():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    update_worker_status("w2", "localhost", 8002, "ready", 0, "dummy", 10.0)

    class OkResp:
        status_code = 200

        def json(self):
            return {"choices": []}

    with patch("httpx.AsyncClient.send", side_effect=[httpx.ReadTimeout("timeout"), OkResp()]):
        resp = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert resp.status_code == 200
    assert workers["w1"]["status"] == "OFFLINE"
    assert workers["w1"]["inflight"] == 0
    assert workers["w2"]["inflight"] == 0


def test_mixed_connect_error_then_500_then_200():
    for i in (1, 2, 3):
        update_worker_status(f"w{i}", "localhost", 8000 + i, "ready", 0, "dummy", 10.0)

    class Resp:
        def __init__(self, code):
            self.status_code = code

        def json(self):
            return {"choices": []}

    with patch("httpx.AsyncClient.send", side_effect=[httpx.ConnectError("refused"), Resp(500), Resp(200)]):
        resp = client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)

    assert resp.status_code == 200
    assert workers["w1"]["status"] == "OFFLINE"
    assert workers["w2"]["status"] == "degraded"
    assert workers["w3"]["status"] == "ready"


@pytest.mark.xfail(strict=True, reason="B-03: non-RequestError exception during send() leaks inflight")
def test_unexpected_exception_during_send_releases_worker():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    safe_client = TestClient(app, raise_server_exceptions=False)
    with patch("httpx.AsyncClient.send", side_effect=RuntimeError("boom")):
        resp = safe_client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)
    assert resp.status_code == 500
    assert workers["w1"]["inflight"] == 0


@pytest.mark.xfail(strict=True, reason="B-02: 302 redirect calls response.json() and leaks inflight")
def test_302_redirect_does_not_leak_inflight():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "dummy", 10.0)

    class RedirectResp:
        status_code = 302

        def json(self):
            raise ValueError("HTML redirect body")

    safe_client = TestClient(app, raise_server_exceptions=False)
    with patch("httpx.AsyncClient.send", return_value=RedirectResp()):
        resp = safe_client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=AUTH_HEADERS)
    assert resp.status_code >= 500
    assert workers["w1"]["inflight"] == 0


def test_heartbeat_returns_429_when_registry_full():
    from app.registry import MAX_WORKERS

    for i in range(MAX_WORKERS):
        update_worker_status(f"w-{i}", "localhost", 3000 + i, "ready", 0, "m", 1.0)
    resp = client.post(
        "/worker/heartbeat",
        json={
            "worker_name": "w-overflow",
            "host": "localhost",
            "port": 9999,
            "status": "ready",
            "active_requests": 0,
            "model_name": "m",
            "uptime": 1.0,
        },
        headers={"X-Worker-Secret": settings.worker_shared_secret},
    )
    assert resp.status_code == 429


@pytest.mark.parametrize("status", ["busy", "draining", "OFFLINE"])
def test_heartbeat_accepts_non_ready_statuses(status):
    resp = client.post(
        "/worker/heartbeat",
        json={
            "worker_name": "w-status",
            "host": "localhost",
            "port": 8001,
            "status": status,
            "active_requests": 2,
            "model_name": "m",
            "uptime": 10.0,
        },
        headers={"X-Worker-Secret": settings.worker_shared_secret},
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert workers["w-status"]["status"] == status


def test_gateway_forwards_extra_openai_fields_and_secret():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    captured = {}

    class OkResp:
        status_code = 200

        def json(self):
            return {"choices": []}

    async def fake_send(self, request, stream=False):
        captured["body"] = request.content.decode("utf-8")
        captured["secret"] = request.headers.get("X-Worker-Secret")
        return OkResp()

    with patch("httpx.AsyncClient.send", new=fake_send):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "assistant", "content": None, "tool_calls": [{"id": "tc1"}]}],
                "tools": [{"type": "function", "function": {"name": "ping"}}],
                "response_format": {"type": "json_object"},
            },
            headers=AUTH_HEADERS,
        )

    assert resp.status_code == 200
    assert captured["secret"] == settings.worker_shared_secret
    assert '"tool_calls"' in captured["body"]
    assert '"tools"' in captured["body"]
    assert '"response_format"' in captured["body"]


@pytest.mark.asyncio
async def test_http_client_singleton_recreate_and_idempotent_close():
    from app import routes

    await routes.close_http_client()  # Safe when None
    c1 = routes.get_http_client()
    c2 = routes.get_http_client()
    assert c1 is c2

    await routes.close_http_client()
    assert routes.http_client is None
    await routes.close_http_client()  # Idempotent

    c3 = routes.get_http_client()
    assert c3 is not c1
    await routes.close_http_client()
