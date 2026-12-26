import json
from unittest.mock import patch

import httpx
import pytest
from fastapi import HTTPException

from app.config import settings
from app.schemas import ChatCompletionRequest
from app.services.api_inference import ApiInferenceEngine


class _MockApiStreamCtx:
    def __init__(self, status_code=200, lines=None, text="", error=None):
        self.status_code = status_code
        self._lines = lines or []
        self.text = text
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


@pytest.mark.asyncio
async def test_api_inference_streaming_happy_path():
    settings.api_key = "sk-real-test-key"
    engine = ApiInferenceEngine("w1")
    lines = [
        ": keepalive comment",
        "",
        'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}',
        "data: [DONE]",
    ]
    with patch("httpx.AsyncClient.stream", return_value=_MockApiStreamCtx(lines=lines)):
        gen = await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[], stream=True))
        chunks = [c async for c in gen]

    assert chunks == [
        'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n',
        "data: [DONE]\n\n",
    ]


@pytest.mark.asyncio
async def test_api_inference_streaming_redacts_api_key_in_error():
    settings.api_key = "sk-ultra-secret-value"
    engine = ApiInferenceEngine("w1")
    ctx = _MockApiStreamCtx(status_code=401, text="Bad key sk-ultra-secret-value (dup: sk-ultra-secret-value)")

    with patch("httpx.AsyncClient.stream", return_value=ctx):
        gen = await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[], stream=True))
        chunks = [c async for c in gen]

    assert len(chunks) == 2
    assert chunks[1] == "data: [DONE]\n\n"
    msg = json.loads(chunks[0][6:-2])["error"]["message"]
    assert "sk-ultra-secret-value" not in msg
    assert msg.count("[REDACTED]") == 2


@pytest.mark.asyncio
async def test_api_inference_streaming_request_error():
    settings.api_key = "sk-real-test-key"
    engine = ApiInferenceEngine("w1")
    ctx = _MockApiStreamCtx(error=httpx.ConnectError("upstream down"))

    with patch("httpx.AsyncClient.stream", return_value=ctx):
        gen = await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[], stream=True))
        chunks = [c async for c in gen]

    assert chunks[1] == "data: [DONE]\n\n"
    err = json.loads(chunks[0][6:-2])["error"]
    assert err == {"message": "Upstream inference API unreachable", "type": "api_error"}


@pytest.mark.asyncio
async def test_api_inference_non_stream_request_error():
    settings.api_key = "sk-real-test-key"
    engine = ApiInferenceEngine("w1")

    with patch("httpx.AsyncClient.post", side_effect=httpx.ConnectError("connection reset")):
        with pytest.raises(HTTPException) as exc_info:
            await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[]))

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "Upstream inference API unreachable"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_key", ["sk-placeholder", "your_api_key_here"])
async def test_api_inference_rejects_placeholder_keys(bad_key):
    settings.api_key = bad_key
    engine = ApiInferenceEngine("w1")
    with pytest.raises(HTTPException) as exc_info:
        await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[]))
    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_api_inference_normalizes_trailing_slash_and_sends_bearer():
    settings.api_base_url = "https://api.example.com/v1/"
    settings.api_key = "sk-valid-key"
    engine = ApiInferenceEngine("w1")

    class OkResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": []}

    with patch("httpx.AsyncClient.post", return_value=OkResp()) as mock_post:
        await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[]))

    assert mock_post.call_args.args[0] == "https://api.example.com/v1/chat/completions"
    assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer sk-valid-key"


@pytest.mark.xfail(strict=True, reason="B-12: api_inference drops SSE lines lacking space after 'data:'")
@pytest.mark.asyncio
async def test_api_inference_streaming_forwards_no_space_data_prefix():
    settings.api_key = "sk-real-test-key"
    engine = ApiInferenceEngine("w1")
    with patch("httpx.AsyncClient.stream", return_value=_MockApiStreamCtx(lines=["data:[DONE]"])):
        gen = await engine.generate(ChatCompletionRequest(model="gpt-4o", messages=[], stream=True))
        chunks = [c async for c in gen]
    assert len(chunks) == 1
