import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import settings
from app.registry import workers

client = TestClient(app)
TEST_WORKER_SECRET = "test-worker-secret-0123456789abcdef"


@pytest.fixture(autouse=True)
def restore_settings():
    orig_keys = settings.gateway_api_keys
    orig_secret = settings.worker_shared_secret
    orig_allow_unauth = settings.allow_unauthenticated
    orig_allowed_hosts = settings.worker_allowed_hosts
    workers.clear()
    yield
    settings.gateway_api_keys = orig_keys
    settings.worker_shared_secret = orig_secret
    settings.allow_unauthenticated = orig_allow_unauth
    settings.worker_allowed_hosts = orig_allowed_hosts
    workers.clear()


def test_heartbeat_without_secret_fails():
    settings.worker_shared_secret = TEST_WORKER_SECRET
    payload = {
        "worker_name": "test-worker",
        "host": "localhost",
        "port": 9999,
        "status": "ready",
        "active_requests": 0,
        "model_name": "mock-model",
        "uptime": 100.0
    }
    response = client.post("/worker/heartbeat", json=payload)
    assert response.status_code == 401


def test_heartbeat_with_secret_succeeds():
    settings.worker_shared_secret = TEST_WORKER_SECRET
    payload = {
        "worker_name": "test-worker",
        "host": "localhost",
        "port": 9999,
        "status": "ready",
        "active_requests": 0,
        "model_name": "mock-model",
        "uptime": 100.0
    }
    headers = {"X-Worker-Secret": TEST_WORKER_SECRET}
    response = client.post("/worker/heartbeat", json=payload, headers=headers)
    assert response.status_code == 200


def test_client_auth_missing_or_wrong():
    settings.gateway_api_keys = "key1,key2"
    settings.allow_unauthenticated = False

    response = client.get("/metrics")
    assert response.status_code == 401

    response = client.get("/metrics", headers={"Authorization": "Bearer wrong-key"})
    assert response.status_code == 401

    response = client.get("/metrics", headers={"Authorization": "Bearer key1"})
    assert response.status_code == 200
