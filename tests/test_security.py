from unittest.mock import patch
import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.worker import app as worker_app
from app.config import settings
from app.registry import workers, MAX_WORKERS, update_worker_status, RegistryFullError
from app.schemas import ChatCompletionRequest, WorkerHeartbeat
from app.services.api_inference import ApiInferenceEngine
from app.services.ollama_inference import OllamaInferenceEngine

gateway_client = TestClient(app)
worker_client = TestClient(worker_app)

VALID_WORKER_SECRET = "test-worker-secret-0123456789abcdef"
VALID_CLIENT_KEY = "test-client-key-0123456789abcdef"


@pytest.fixture(autouse=True)
def clean_security_state():
    orig_keys = settings.gateway_api_keys
    orig_secret = settings.worker_shared_secret
    orig_allow_unauth = settings.allow_unauthenticated
    orig_allowed_hosts = settings.worker_allowed_hosts
    orig_api_key = settings.api_key
    workers.clear()
    yield
    workers.clear()
    settings.gateway_api_keys = orig_keys
    settings.worker_shared_secret = orig_secret
    settings.allow_unauthenticated = orig_allow_unauth
    settings.worker_allowed_hosts = orig_allowed_hosts
    settings.api_key = orig_api_key


def test_fail_closed_client_auth_when_keys_empty():
    settings.gateway_api_keys = ""
    settings.allow_unauthenticated = False
    assert gateway_client.get("/metrics").status_code == 503
    assert gateway_client.get("/workers").status_code == 503
    assert gateway_client.post("/v1/chat/completions", json={"model": "gpt-3.5-turbo", "messages": []}).status_code == 503


def test_explicit_allow_unauthenticated_opt_in():
    settings.gateway_api_keys = ""
    settings.allow_unauthenticated = True
    assert gateway_client.get("/metrics").status_code == 200


@pytest.mark.parametrize("bad_secret", ["", "secret-placeholder", "changeme", "replace-with-random-worker-secret"])
def test_worker_auth_rejects_empty_or_placeholder_secrets(bad_secret):
    settings.worker_shared_secret = bad_secret
    payload = {
        "worker_name": "w1",
        "host": "localhost",
        "port": 8001,
        "status": "ready",
        "active_requests": 0,
        "model_name": "mock",
        "uptime": 1.0,
    }
    resp = gateway_client.post("/worker/heartbeat", json=payload, headers={"X-Worker-Secret": bad_secret})
    assert resp.status_code == 503

    w_resp = worker_client.post(
        "/generate",
        json={"model": "gpt-3.5-turbo", "messages": []},
        headers={"X-Worker-Secret": bad_secret},
    )
    assert w_resp.status_code == 503


def test_worker_generate_requires_auth_and_gateway_forwards_secret():
    settings.gateway_api_keys = VALID_CLIENT_KEY
    settings.worker_shared_secret = VALID_WORKER_SECRET

    assert worker_client.post("/generate", json={"model": "gpt-3.5-turbo", "messages": []}).status_code == 401
    assert worker_client.post(
        "/generate",
        json={"model": "gpt-3.5-turbo", "messages": []},
        headers={"X-Worker-Secret": "wrong"},
    ).status_code == 401

    update_worker_status("w1", "::1", 8001, "ready", 0, "mock", 1.0)
    captured = {}

    class MockResp:
        status_code = 200
        def json(self):
            return {"choices": []}

    async def fake_send(self, request, stream=False):
        captured["url"] = str(request.url)
        captured["secret"] = request.headers.get("X-Worker-Secret")
        return MockResp()

    with patch("httpx.AsyncClient.send", new=fake_send):
        resp = gateway_client.post(
            "/v1/chat/completions",
            json={"model": "gpt-3.5-turbo", "messages": []},
            headers={"Authorization": f"Bearer {VALID_CLIENT_KEY}"},
        )
    assert resp.status_code == 200
    assert captured["url"] == "http://[::1]:8001/generate"
    assert captured["secret"] == VALID_WORKER_SECRET


@pytest.mark.parametrize("bad_host", [
    "evil.com#@127.0.0.1",
    "http://localhost",
    "localhost/path",
    "localhost:8000",
    "user@localhost",
    "bad host",
    "",
])
def test_heartbeat_blocks_ssrf_host_injection(bad_host):
    settings.worker_shared_secret = VALID_WORKER_SECRET
    resp = gateway_client.post(
        "/worker/heartbeat",
        json={
            "worker_name": "w1",
            "host": bad_host,
            "port": 8001,
            "status": "ready",
            "active_requests": 0,
            "model_name": "mock",
            "uptime": 1.0,
        },
        headers={"X-Worker-Secret": VALID_WORKER_SECRET},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("bad_port", [0, -1, 65536])
def test_heartbeat_blocks_invalid_ports(bad_port):
    settings.worker_shared_secret = VALID_WORKER_SECRET
    resp = gateway_client.post(
        "/worker/heartbeat",
        json={
            "worker_name": "w1",
            "host": "localhost",
            "port": bad_port,
            "status": "ready",
            "active_requests": 0,
            "model_name": "mock",
            "uptime": 1.0,
        },
        headers={"X-Worker-Secret": VALID_WORKER_SECRET},
    )
    assert resp.status_code == 422


def test_heartbeat_blocks_bad_worker_name():
    with pytest.raises(Exception):
        WorkerHeartbeat(
            worker_name="../admin<script>",
            host="localhost",
            port=8001,
            status="ready",
            active_requests=0,
            model_name="mock",
            uptime=1.0,
        )


def test_security_headers_and_no_store_on_api():
    settings.gateway_api_keys = VALID_CLIENT_KEY
    root_resp = gateway_client.get("/")
    assert root_resp.headers["x-content-type-options"] == "nosniff"
    assert root_resp.headers["x-frame-options"] == "DENY"
    assert root_resp.headers["referrer-policy"] == "no-referrer"
    assert "frame-ancestors 'none'" in root_resp.headers["content-security-policy"]
    assert "unsafe-inline" not in root_resp.headers["content-security-policy"]

    api_resp = gateway_client.get("/metrics", headers={"Authorization": f"Bearer {VALID_CLIENT_KEY}"})
    assert api_resp.status_code == 200
    assert api_resp.headers["cache-control"] == "no-store"


def test_pre_auth_body_size_limit_rejects_oversized_payload():
    oversized = b"x" * (settings.max_request_body_bytes + 128)
    resp = gateway_client.post(
        "/v1/chat/completions",
        content=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413
    assert resp.headers["x-content-type-options"] == "nosniff"


def test_max_tokens_and_temperature_validation():
    with pytest.raises(Exception):
        ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], max_tokens=10**9)
    with pytest.raises(Exception):
        ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], max_tokens=0)
    with pytest.raises(Exception):
        ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], temperature=5.0)


def test_registry_capacity_cap():
    for i in range(MAX_WORKERS):
        update_worker_status(f"w-{i}", "localhost", 1000 + i, "ready", 0, "mock", 1.0)
    with pytest.raises(RegistryFullError):
        update_worker_status("w-overflow", "localhost", 8001, "ready", 0, "mock", 1.0)


@pytest.mark.asyncio
async def test_api_inference_rejects_unconfigured_key_and_redacts_secret():
    settings.api_key = ""
    engine = ApiInferenceEngine("w1")
    with pytest.raises(Exception) as exc_info:
        await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[]))
    assert exc_info.value.status_code == 503

    settings.api_key = "super-secret-upstream-key"
    engine = ApiInferenceEngine("w1")

    class SecretEchoResponse:
        status_code = 401
        text = "Invalid key super-secret-upstream-key provided"

        def raise_for_status(self):
            raise httpx.HTTPStatusError(
                "Error",
                request=httpx.Request("POST", "https://api.example.com/v1/chat/completions"),
                response=self,
            )

    with patch("httpx.AsyncClient.post", return_value=SecretEchoResponse()):
        with pytest.raises(Exception) as err:
            await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[]))
    assert "super-secret-upstream-key" not in err.value.detail
    assert "[REDACTED]" in err.value.detail


@pytest.mark.asyncio
async def test_error_responses_do_not_leak_internal_urls():
    settings.gateway_api_keys = VALID_CLIENT_KEY
    settings.worker_shared_secret = VALID_WORKER_SECRET
    update_worker_status("w1", "10.0.0.42", 9123, "ready", 0, "mock", 1.0)

    with patch("httpx.AsyncClient.send", side_effect=httpx.ConnectError("secret socket 10.0.0.42:9123 detail")):
        resp = gateway_client.post(
            "/v1/chat/completions",
            json={"model": "gpt-3.5-turbo", "messages": []},
            headers={"Authorization": f"Bearer {VALID_CLIENT_KEY}"},
        )
    assert resp.status_code == 502
    assert "10.0.0.42" not in resp.json()["detail"]
    assert "9123" not in resp.json()["detail"]

    ollama_engine = OllamaInferenceEngine("w1")
    with patch("httpx.AsyncClient.post", side_effect=httpx.ConnectError("refused http://host.docker.internal:11434")):
        with pytest.raises(Exception) as err:
            await ollama_engine.generate(ChatCompletionRequest(model="llama3", messages=[]))
    assert "11434" not in err.value.detail
    assert "host.docker.internal" not in err.value.detail


@pytest.mark.asyncio
async def test_chunked_body_size_limit_without_content_length():
    from app.middleware import MaxBodySizeMiddleware

    async def dummy_app(scope, receive, send):
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    guarded = MaxBodySizeMiddleware(dummy_app, max_bytes=10)
    chunks = [
        {"type": "http.request", "body": b"123456", "more_body": True},
        {"type": "http.request", "body": b"78901", "more_body": False},
    ]

    async def receive():
        return chunks.pop(0)

    sent = []

    async def send(msg):
        sent.append(msg)

    await guarded({"type": "http", "headers": []}, receive, send)
    assert sent[0]["status"] == 413


def test_settings_rejects_bad_urls_and_header_injection():
    from app.config import Settings

    with pytest.raises(Exception):
        Settings(api_base_url="file:///etc/passwd")
    with pytest.raises(Exception):
        Settings(ollama_url="javascript:alert(1)")
    with pytest.raises(Exception):
        Settings(worker_shared_secret="abc\r\nX-Injected: 1")
    with pytest.raises(Exception):
        Settings(api_key="sk-test\n")


def test_worker_allowed_hosts_case_insensitive():
    settings.worker_shared_secret = VALID_WORKER_SECRET
    settings.worker_allowed_hosts = "Worker-One.local"
    base = {
        "worker_name": "w1",
        "port": 8001,
        "status": "ready",
        "active_requests": 0,
        "model_name": "mock",
        "uptime": 1.0,
    }
    ok = gateway_client.post(
        "/worker/heartbeat",
        json={**base, "host": "worker-one.local"},
        headers={"X-Worker-Secret": VALID_WORKER_SECRET},
    )
    assert ok.status_code == 200

    blocked = gateway_client.post(
        "/worker/heartbeat",
        json={**base, "host": "evil.example"},
        headers={"X-Worker-Secret": VALID_WORKER_SECRET},
    )
    assert blocked.status_code == 403


def test_cors_wildcard_disables_credentials():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from app.security import build_cors_config

    origins, allow_creds = build_cors_config("*,http://localhost:8000")
    assert origins == ["*"]
    assert allow_creds is False

    cors_app = FastAPI()
    cors_app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @cors_app.get("/ping")
    def ping():
        return {"ok": True}

    c = TestClient(cors_app)
    resp = c.options(
        "/ping",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert resp.headers.get("access-control-allow-credentials") != "true"

    strict_origins, strict_creds = build_cors_config("http://localhost:8000")
    assert strict_origins == ["http://localhost:8000"]
    assert strict_creds is True


@pytest.mark.parametrize("auth_header,expected_status", [
    ("Basic test-client-key-0123456789abcdef", 401),
    ("Bearer ", 401),
    ("bearer key2", 200),
    ("Bearer key1", 200),
    ("Bearer key2", 200),
])
def test_client_auth_scheme_and_multiple_keys(auth_header, expected_status):
    settings.gateway_api_keys = " key1 , , key2 "
    settings.allow_unauthenticated = False
    resp = gateway_client.get("/metrics", headers={"Authorization": auth_header})
    assert resp.status_code == expected_status


@pytest.mark.parametrize("header_value", ["wrong-secret", ""])
def test_heartbeat_rejects_wrong_or_empty_secret(header_value):
    settings.worker_shared_secret = VALID_WORKER_SECRET
    resp = gateway_client.post(
        "/worker/heartbeat",
        json={
            "worker_name": "w1",
            "host": "localhost",
            "port": 8001,
            "status": "ready",
            "active_requests": 0,
            "model_name": "mock",
            "uptime": 1.0,
        },
        headers={"X-Worker-Secret": header_value},
    )
    assert resp.status_code == 401


@pytest.mark.xfail(strict=True, reason="B-07: allowlist compares unnormalized IPv6 strings")
def test_worker_allowed_hosts_matches_equivalent_ipv6():
    settings.worker_shared_secret = VALID_WORKER_SECRET
    settings.worker_allowed_hosts = "::1"
    resp = gateway_client.post(
        "/worker/heartbeat",
        json={
            "worker_name": "w1",
            "host": "0:0:0:0:0:0:0:1",
            "port": 8001,
            "status": "ready",
            "active_requests": 0,
            "model_name": "mock",
            "uptime": 1.0,
        },
        headers={"X-Worker-Secret": VALID_WORKER_SECRET},
    )
    assert resp.status_code == 200


def test_constant_time_contains_edge_cases():
    from app.security import constant_time_contains

    assert constant_time_contains("a", []) is False
    assert constant_time_contains("a", ["a", "b", "c"]) is True
    assert constant_time_contains("b", ["a", "b", "c"]) is True
    assert constant_time_contains("c", ["a", "b", "c"]) is True
    assert constant_time_contains("ab", ["a", "abc"]) is False
    assert constant_time_contains("", [""]) is True
    assert constant_time_contains("héllo", ["world", "héllo"]) is True


def test_verify_worker_secret_edge_cases():
    from fastapi import HTTPException
    from app.security import verify_worker_secret

    with pytest.raises(HTTPException) as exc:
        verify_worker_secret("anything", "   ")
    assert exc.value.status_code == 503

    with pytest.raises(HTTPException) as exc:
        verify_worker_secret(None, "strong-secret-0123456789")
    assert exc.value.status_code == 401

    verify_worker_secret("strong-secret-0123456789", "  strong-secret-0123456789  ")


def test_security_url_host_and_cors_helpers():
    from app.security import (
        build_cors_config,
        format_http_url,
        is_valid_hostname_or_ip,
        validate_http_url,
    )

    assert is_valid_hostname_or_ip(" 127.0.0.1 ") == "127.0.0.1"
    assert is_valid_hostname_or_ip("::1") == "::1"
    assert is_valid_hostname_or_ip("a") == "a"
    assert is_valid_hostname_or_ip("a" * 63 + ".local") == "a" * 63 + ".local"
    max_host = ".".join(["a" * 61, "b" * 61, "c" * 61, "d" * 61, "e" * 5])  # 253 chars
    assert len(max_host) == 253
    assert is_valid_hostname_or_ip(max_host) == max_host

    for bad in ["a" * 64, max_host + "z", "-bad", "bad-", "a\\b", "a?b", "a\tb", "a\nb"]:
        with pytest.raises(ValueError):
            is_valid_hostname_or_ip(bad)

    assert format_http_url("0:0:0:0:0:0:0:1", 8001, "/generate") == "http://[::1]:8001/generate"
    assert format_http_url("127.0.0.1", 8001) == "http://127.0.0.1:8001"
    assert format_http_url("worker-1", 8001, "/health") == "http://worker-1:8001/health"

    assert validate_http_url("  https://example.com/v1  ") == "https://example.com/v1"
    for bad_url in ["", "http://", "ftp://example.com", "http://example.com\nX: 1", "http://example.com\x00"]:
        with pytest.raises(ValueError):
            validate_http_url(bad_url)

    assert build_cors_config("") == ([], False)
    assert build_cors_config(" , , ") == ([], False)
    assert build_cors_config("https://a.test, https://b.test") == (["https://a.test", "https://b.test"], True)
    assert build_cors_config("*") == (["*"], False)


def test_app_cors_preflight_and_error_security_headers():
    settings.gateway_api_keys = VALID_CLIENT_KEY
    preflight_ok = gateway_client.options(
        "/metrics",
        headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "GET"},
    )
    assert preflight_ok.headers.get("access-control-allow-origin") == "http://localhost:8000"

    preflight_bad = gateway_client.options(
        "/metrics",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert preflight_bad.headers.get("access-control-allow-origin") is None

    unauth = gateway_client.get("/metrics")
    assert unauth.status_code == 401
    assert unauth.headers["x-content-type-options"] == "nosniff"
    assert unauth.headers["cache-control"] == "no-store"

    root = gateway_client.get("/")
    assert "cache-control" not in root.headers or root.headers["cache-control"] != "no-store"



