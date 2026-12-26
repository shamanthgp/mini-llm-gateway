import json
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from app.config import settings
from app.services.mock_inference import MockInferenceEngine
from app.services.api_inference import ApiInferenceEngine
from app.schemas import ChatCompletionRequest, ChatMessage


@pytest.fixture(autouse=True)
def restore_worker_settings():
    orig_secret = settings.worker_shared_secret
    orig_key = settings.api_key
    settings.worker_shared_secret = "test-worker-secret-0123456789abcdef"
    settings.api_key = "test-upstream-api-key"
    yield
    settings.worker_shared_secret = orig_secret
    settings.api_key = orig_key


@pytest.mark.asyncio
async def test_mock_inference():
    engine = MockInferenceEngine("test-worker")
    req = ChatCompletionRequest(model="dummy", messages=[ChatMessage(role="user", content="hi")], max_tokens=10)
    resp = await engine.generate(req)
    assert isinstance(resp, dict)
    assert "[MOCK]" not in resp["choices"][0]["message"]["content"]
    assert "test-worker" not in resp["choices"][0]["message"]["content"]


@pytest.mark.asyncio
async def test_api_inference_params_and_pass_through():
    engine = ApiInferenceEngine("test-worker")

    req_data = {
        "model": "gpt-4",
        "messages": [{"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}],
        "temperature": 0.5,
        "max_tokens": 200,
        "stream": False
    }
    req = ChatCompletionRequest(**req_data)

    class MockResponse:
        def __init__(self, json_data, status_code=200):
            self._json = json_data
            self.status_code = status_code

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                import httpx
                request = httpx.Request("POST", "http://test")
                raise httpx.HTTPStatusError("Error", request=request, response=self)

    fake_resp = {
        "id": "123",
        "choices": [{"message": {"role": "assistant", "content": "hello"}}]
    }

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_post.return_value = MockResponse(fake_resp)
        resp = await engine.generate(req)

        call_kwargs = mock_post.call_args[1]
        payload = call_kwargs["json"]
        assert payload["temperature"] == 0.5
        assert payload["max_tokens"] == 200
        assert payload["messages"][0]["tool_calls"] == [{"id": "1"}]
        assert "content" not in payload["messages"][0]
        assert resp["choices"][0]["message"]["content"] == "hello"


@pytest.mark.asyncio
async def test_api_inference_sse_error_quotes():
    engine = ApiInferenceEngine("test-worker")
    req = ChatCompletionRequest(model="gpt-4", messages=[], stream=True)

    class MockStreamContextManager:
        async def __aenter__(self):
            class MockResponse:
                status_code = 500
                text = 'Error with "quotes"'
                async def aread(self): pass
            return MockResponse()
        async def __aexit__(self, exc_type, exc_val, exc_tb): pass

    with patch("httpx.AsyncClient.stream", return_value=MockStreamContextManager()):
        gen = await engine.generate(req)
        chunks = [c async for c in gen]

        data_str = chunks[0][6:-2]
        parsed = json.loads(data_str)
        assert parsed["error"]["message"] == 'API Error 500: Error with "quotes"'
        assert parsed["error"]["type"] == "api_error"


@pytest.mark.asyncio
async def test_mock_inference_streaming_respects_max_tokens():
    engine = MockInferenceEngine("test-worker")
    req = ChatCompletionRequest(
        model="gpt-3.5-turbo",
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=4,
        stream=True,
    )
    gen = await engine.generate(req)
    chunks = [c async for c in gen]
    assert len(chunks) == 6
    assert chunks[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_ollama_inference_normalizes_content_and_stream():
    from app.services.ollama_inference import OllamaInferenceEngine

    engine = OllamaInferenceEngine("test-worker")
    req = ChatCompletionRequest(
        model="llama3",
        messages=[
            ChatMessage(role="user", content=[{"type": "text", "text": "hello"}]),
            ChatMessage(role="assistant", content=None),
        ],
        stream=None,
    )

    class MockResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "world"}}

    with patch("httpx.AsyncClient.post", return_value=MockResp()) as mock_post:
        resp = await engine.generate(req)
        payload = mock_post.call_args[1]["json"]
        assert payload["messages"][0]["content"] == "hello"
        assert payload["messages"][1]["content"] == ""
        assert payload["stream"] is False
        assert resp["choices"][0]["message"]["content"] == "world"


def test_worker_ollama_prefix_removal():
    from app.worker import app as worker_app

    w_client = TestClient(worker_app)

    async def fake_generate(req):
        return {"model": req.model, "choices": []}

    with patch("app.worker.ollama_engine.generate", side_effect=fake_generate):
        resp = w_client.post(
            "/generate",
            json={"model": "ollama-llama-ollama-test", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-Worker-Secret": settings.worker_shared_secret},
        )

    assert resp.status_code == 200
    assert resp.json()["model"] == "llama-ollama-test"


def test_worker_generate_dispatches_mock_and_api_with_served_by_header():
    from app import worker as worker_mod

    w_client = TestClient(worker_mod.app)
    headers = {"X-Worker-Secret": settings.worker_shared_secret}

    async def fake_mock(req):
        return {"engine": "mock", "model": req.model}

    async def fake_api(req):
        return {"engine": "api", "model": req.model}

    with patch("app.worker.mock_engine.generate", side_effect=fake_mock):
        r_mock = w_client.post("/generate", json={"model": "gpt-3.5-turbo", "messages": []}, headers=headers)
    assert r_mock.status_code == 200
    assert r_mock.json()["engine"] == "mock"
    assert r_mock.headers["x-served-by"] == worker_mod.WORKER_NAME

    with patch("app.worker.api_engine.generate", side_effect=fake_api):
        r_api = w_client.post("/generate", json={"model": "gpt-4o", "messages": []}, headers=headers)
    assert r_api.status_code == 200
    assert r_api.json()["engine"] == "api"
    assert r_api.headers["x-served-by"] == worker_mod.WORKER_NAME


@pytest.mark.asyncio
async def test_worker_generate_streaming_tracks_active_requests():
    from app import worker as worker_mod
    from app.schemas import ChatCompletionRequest

    observed = []

    async def fake_stream(req):
        async def gen():
            observed.append(worker_mod.active_requests)
            yield "data: one\n\n"
            observed.append(worker_mod.active_requests)
            yield "data: [DONE]\n\n"
        return gen()

    from fastapi import Response

    with patch("app.worker.mock_engine.generate", side_effect=fake_stream):
        resp = await worker_mod.generate(
            ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], stream=True),
            Response(),
        )
        assert resp.headers["X-Served-By"] == worker_mod.WORKER_NAME
        chunks = [c async for c in resp.body_iterator]

    assert chunks == ["data: one\n\n", "data: [DONE]\n\n"]
    assert observed == [1, 1]
    assert worker_mod.active_requests == 0


@pytest.mark.asyncio
async def test_worker_generate_streaming_error_decrements_active_requests():
    from app import worker as worker_mod
    from app.schemas import ChatCompletionRequest
    from fastapi import Response

    async def failing_stream(req):
        async def gen():
            yield "data: start\n\n"
            raise RuntimeError("boom")
        return gen()

    with patch("app.worker.mock_engine.generate", side_effect=failing_stream):
        resp = await worker_mod.generate(
            ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], stream=True),
            Response(),
        )
        with pytest.raises(RuntimeError, match="boom"):
            _ = [c async for c in resp.body_iterator]

    assert worker_mod.active_requests == 0


def test_worker_generate_non_stream_exception_decrements_active_requests():
    from app import worker as worker_mod

    w_client = TestClient(worker_mod.app, raise_server_exceptions=False)
    with patch("app.worker.mock_engine.generate", side_effect=RuntimeError("boom")):
        resp = w_client.post(
            "/generate",
            json={"model": "gpt-3.5-turbo", "messages": []},
            headers={"X-Worker-Secret": settings.worker_shared_secret},
        )
    assert resp.status_code == 500
    assert worker_mod.active_requests == 0


@pytest.mark.xfail(strict=True, reason="B-09: model='ollama-' strips prefix to empty string")
def test_worker_rejects_empty_ollama_model_suffix():
    from app import worker as worker_mod

    w_client = TestClient(worker_mod.app)
    resp = w_client.post(
        "/generate",
        json={"model": "ollama-", "messages": [{"role": "user", "content": "hi"}]},
        headers={"X-Worker-Secret": settings.worker_shared_secret},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_worker_post_heartbeat_skips_insecure_secret():
    from app import worker as worker_mod
    import httpx

    settings.worker_shared_secret = "changeme"
    with patch("httpx.AsyncClient.post") as mock_post:
        async with httpx.AsyncClient() as client:
            await worker_mod.post_heartbeat(client, "ready")
    mock_post.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_host,expected_host", [("0.0.0.0", "my-container-host"), ("worker-1.local", "worker-1.local")])
async def test_worker_post_heartbeat_payload_and_headers(configured_host, expected_host):
    from app import worker as worker_mod
    import httpx

    settings.worker_host = configured_host
    settings.worker_port = 8009
    settings.worker_gateway_url = "http://gateway.test:8000"

    class OkResp:
        def raise_for_status(self):
            pass

    with (
        patch("app.worker.socket.gethostname", return_value="my-container-host"),
        patch("httpx.AsyncClient.post", return_value=OkResp()) as mock_post,
    ):
        async with httpx.AsyncClient() as client:
            await worker_mod.post_heartbeat(client, "ready", timeout=3.0)

    call_args, call_kwargs = mock_post.call_args
    assert call_args[0] == "http://gateway.test:8000/worker/heartbeat"
    assert call_kwargs["json"]["host"] == expected_host
    assert call_kwargs["json"]["port"] == 8009
    assert call_kwargs["json"]["status"] == "ready"
    assert call_kwargs["headers"]["X-Worker-Secret"] == settings.worker_shared_secret
    assert call_kwargs["timeout"] == 3.0


@pytest.mark.asyncio
async def test_worker_announce_offline_swallows_errors():
    from app import worker as worker_mod

    with patch("app.worker.post_heartbeat", side_effect=RuntimeError("gateway down")) as mock_hb:
        await worker_mod.announce_offline()
    mock_hb.assert_awaited_once()
    assert mock_hb.call_args[0][1] == "OFFLINE"
    assert mock_hb.call_args[1]["timeout"] == 2.0


@pytest.mark.asyncio
async def test_worker_send_heartbeat_retries_and_propagates_cancel():
    import asyncio
    from app import worker as worker_mod

    calls = 0

    async def fake_post(client, status):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary outage")
        raise asyncio.CancelledError()

    with (
        patch("app.worker.post_heartbeat", side_effect=fake_post),
        patch("app.worker.asyncio.sleep", return_value=None),
    ):
        with pytest.raises(asyncio.CancelledError):
            await worker_mod.send_heartbeat()
    assert calls == 2


@pytest.mark.asyncio
async def test_worker_lifespan_warns_and_announces_offline(capsys):
    from app import worker as worker_mod

    settings.worker_shared_secret = ""
    called = {"offline": 0}

    async def fake_hb_loop():
        import asyncio
        await asyncio.sleep(60)

    async def fake_offline():
        called["offline"] += 1

    with (
        patch("app.worker.send_heartbeat", side_effect=fake_hb_loop),
        patch("app.worker.announce_offline", side_effect=fake_offline),
    ):
        async with worker_mod.lifespan(worker_mod.app):
            pass

    assert "WARNING: WORKER_SHARED_SECRET" in capsys.readouterr().out
    assert called["offline"] == 1


def test_worker_enforces_body_size_limit():
    from app import worker as worker_mod

    w_client = TestClient(worker_mod.app)
    oversized = b"x" * (settings.max_request_body_bytes + 64)
    resp = w_client.post(
        "/generate",
        content=oversized,
        headers={"Content-Type": "application/json", "X-Worker-Secret": settings.worker_shared_secret},
    )
    assert resp.status_code == 413


@pytest.mark.parametrize("argv,exc_type", [
    (["worker.py", "--port"], SystemExit),
    (["worker.py", "--port", "0"], SystemExit),
    (["worker.py", "--port", "65536"], SystemExit),
    (["worker.py", "--port", "notanint"], ValueError),
])
def test_worker_cli_port_validation(argv, exc_type):
    import runpy, sys

    with patch.object(sys, "argv", argv), patch("uvicorn.run"):
        with pytest.raises(exc_type):
            runpy.run_module("app.worker", run_name="__main__")


def test_worker_cli_valid_port_override():
    import runpy, sys

    with patch.object(sys, "argv", ["worker.py", "--port", "8123"]), patch("uvicorn.run") as mock_run:
        runpy.run_module("app.worker", run_name="__main__")
    assert mock_run.call_args.kwargs["port"] == 8123


@pytest.mark.asyncio
async def test_mock_inference_schema_usage_and_capping():
    engine = MockInferenceEngine("test-worker")
    with patch("app.services.mock_inference.asyncio.sleep", return_value=None):
        resp_default = await engine.generate(ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], max_tokens=None))
        assert resp_default["id"].startswith("chatcmpl-")
        assert resp_default["object"] == "chat.completion"
        assert isinstance(resp_default["created"], int)
        assert resp_default["model"] == "gpt-3.5-turbo"
        assert resp_default["choices"][0]["finish_reason"] == "stop"
        assert resp_default["usage"]["completion_tokens"] == 50
        assert resp_default["usage"]["total_tokens"] == 60

        resp_capped = await engine.generate(ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], max_tokens=32768))
        assert resp_capped["usage"]["completion_tokens"] == 4096


@pytest.mark.asyncio
async def test_mock_inference_streaming_cycles_words_and_shares_id():
    engine = MockInferenceEngine("test-worker")
    req = ChatCompletionRequest(model="gpt-3.5-turbo", messages=[], max_tokens=15, stream=True)
    with patch("app.services.mock_inference.asyncio.sleep", return_value=None):
        gen = await engine.generate(req)
        chunks = [c async for c in gen]

    assert chunks[-1] == "data: [DONE]\n\n"
    parsed = [json.loads(c[6:-2]) for c in chunks[:-1]]
    assert len(parsed) == 16  # 15 word chunks + 1 stop chunk
    assert len({p["id"] for p in parsed}) == 1
    assert parsed[-1]["choices"][0]["delta"] == {}
    assert parsed[-1]["choices"][0]["finish_reason"] == "stop"
    assert parsed[0]["choices"][0]["delta"]["content"] == parsed[9]["choices"][0]["delta"]["content"]
