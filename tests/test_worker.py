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
