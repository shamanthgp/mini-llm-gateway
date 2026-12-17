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
