import json
from unittest.mock import patch

import httpx
import pytest
from fastapi import HTTPException

from app.schemas import ChatCompletionRequest, ChatMessage
from app.services.ollama_inference import OllamaInferenceEngine, _normalize_content


class _MockOllamaStreamCtx:
    def __init__(self, status_code=200, lines=None, error=None):
        self.status_code = status_code
        self._lines = lines or []
        self._error = error

    async def __aenter__(self):
        if self._error is not None:
            raise self._error
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False

    async def aread(self):
        pass

    async def aiter_lines(self):
        for line in self._lines:
            yield line


def test_normalize_content_all_branches():
    assert _normalize_content(None) == ""
    assert _normalize_content("plain text") == "plain text"
    assert _normalize_content([
        {"type": "text", "text": "hello"},
        {"type": "text", "text": ""},
        "world",
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
    ]) == 'hello\nworld\n{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}'
    assert _normalize_content(12345) == "12345"


@pytest.mark.asyncio
async def test_ollama_options_temperature_zero_and_none():
    engine = OllamaInferenceEngine("w1")

    class OkResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "ok"}}

    with patch("httpx.AsyncClient.post", return_value=OkResp()) as mock_post:
        await engine.generate(ChatCompletionRequest(
            model="llama3",
            messages=[ChatMessage(role="user", content="hi")],
            temperature=0.0,
            max_tokens=None,
        ))
        assert mock_post.call_args.kwargs["json"]["options"] == {"temperature": 0.0}

        await engine.generate(ChatCompletionRequest(
            model="llama3",
            messages=[ChatMessage(role="user", content="hi")],
            temperature=None,
            max_tokens=None,
        ))
        assert "options" not in mock_post.call_args.kwargs["json"]


@pytest.mark.asyncio
async def test_ollama_streaming_happy_path_and_done_chunk():
    engine = OllamaInferenceEngine("w1")
    lines = [
        json.dumps({"message": {"content": "Hel"}, "done": False}),
        "",
        json.dumps({"message": {"content": "lo!"}, "done": True}),
    ]
    req = ChatCompletionRequest(model="llama3", messages=[ChatMessage(role="user", content="hi")], stream=True)

    with patch("httpx.AsyncClient.stream", return_value=_MockOllamaStreamCtx(lines=lines)):
        gen = await engine.generate(req)
        chunks = [c async for c in gen]

    assert chunks[-1] == "data: [DONE]\n\n"
    parsed = [json.loads(c[6:-2]) for c in chunks[:-1]]
    assert [p["choices"][0]["delta"].get("content") for p in parsed] == ["Hel", "lo!", None]
    assert parsed[-1]["choices"][0]["delta"] == {}
    assert parsed[-1]["choices"][0]["finish_reason"] == "stop"
    assert len({p["id"] for p in parsed}) == 1


@pytest.mark.asyncio
async def test_ollama_streaming_skips_malformed_json_lines():
    engine = OllamaInferenceEngine("w1")
    lines = [
        json.dumps({"message": {"content": "ok"}, "done": False}),
        "{not valid json",
        json.dumps({"message": {"content": ""}, "done": True}),
    ]
    req = ChatCompletionRequest(model="llama3", messages=[ChatMessage(role="user", content="hi")], stream=True)

    with patch("httpx.AsyncClient.stream", return_value=_MockOllamaStreamCtx(lines=lines)):
        gen = await engine.generate(req)
        chunks = [c async for c in gen]

    assert chunks[-1] == "data: [DONE]\n\n"
    parsed = [json.loads(c[6:-2]) for c in chunks[:-1]]
    assert parsed[0]["choices"][0]["delta"]["content"] == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 500])
async def test_ollama_streaming_non_200_emits_sanitized_error(status_code):
    engine = OllamaInferenceEngine("w1")
    engine.ollama_url = "http://secret-ollama.internal:11434"
    req = ChatCompletionRequest(model="missing", messages=[], stream=True)

    with patch("httpx.AsyncClient.stream", return_value=_MockOllamaStreamCtx(status_code=status_code)):
        gen = await engine.generate(req)
        chunks = [c async for c in gen]

    assert len(chunks) == 2
    assert chunks[1] == "data: [DONE]\n\n"
    err = json.loads(chunks[0][6:-2])["error"]
    assert err["type"] == "ollama_error"
    assert str(status_code) in err["message"]
    assert "secret-ollama" not in err["message"]
    assert "11434" not in err["message"]


@pytest.mark.asyncio
async def test_ollama_streaming_network_exception_emits_sanitized_error():
    engine = OllamaInferenceEngine("w1")
    engine.ollama_url = "http://secret-ollama.internal:11434"
    req = ChatCompletionRequest(model="llama3", messages=[], stream=True)

    with patch(
        "httpx.AsyncClient.stream",
        return_value=_MockOllamaStreamCtx(error=httpx.ConnectError("refused secret-ollama.internal:11434")),
    ):
        gen = await engine.generate(req)
        chunks = [c async for c in gen]

    assert len(chunks) == 2
    assert chunks[1] == "data: [DONE]\n\n"
    err = json.loads(chunks[0][6:-2])["error"]
    assert err["type"] == "ollama_error"
    assert "secret-ollama" not in err["message"]
    assert "11434" not in err["message"]


@pytest.mark.asyncio
async def test_ollama_non_stream_http_status_error_sanitizes_detail():
    engine = OllamaInferenceEngine("w1")

    class ErrResp:
        status_code = 404
        text = "model 'secret' not found at http://internal:11434"

        def raise_for_status(self):
            raise httpx.HTTPStatusError(
                "not found",
                request=httpx.Request("POST", "http://internal:11434/api/chat"),
                response=self,
            )

    with patch("httpx.AsyncClient.post", return_value=ErrResp()):
        with pytest.raises(HTTPException) as exc_info:
            await engine.generate(ChatCompletionRequest(model="missing", messages=[]))

    assert exc_info.value.status_code == 404
    assert "404" in exc_info.value.detail
    assert "internal:11434" not in exc_info.value.detail


@pytest.mark.asyncio
async def test_ollama_non_stream_missing_message_defaults_empty():
    engine = OllamaInferenceEngine("w1")

    class EmptyResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {}

    with patch("httpx.AsyncClient.post", return_value=EmptyResp()):
        resp = await engine.generate(ChatCompletionRequest(model="llama3", messages=[]))
    assert resp["choices"][0]["message"]["content"] == ""


@pytest.mark.xfail(strict=True, reason="B-11: Ollama stream closing without done=true omits [DONE]")
@pytest.mark.asyncio
async def test_ollama_streaming_without_done_still_terminates():
    engine = OllamaInferenceEngine("w1")
    lines = [json.dumps({"message": {"content": "partial"}, "done": False})]
    req = ChatCompletionRequest(model="llama3", messages=[], stream=True)

    with patch("httpx.AsyncClient.stream", return_value=_MockOllamaStreamCtx(lines=lines)):
        gen = await engine.generate(req)
        chunks = [c async for c in gen]
    assert chunks[-1] == "data: [DONE]\n\n"
