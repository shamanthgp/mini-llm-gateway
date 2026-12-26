import asyncio
import json
from unittest.mock import patch

import httpx
import pytest

from app.config import settings
from app.main import app
from app.registry import metrics, update_worker_status, workers

AUTH_HEADERS = {"Authorization": "Bearer test-gateway-key"}


@pytest.fixture(autouse=True)
def configure_auth():
    settings.gateway_api_keys = "test-gateway-key"
    settings.worker_shared_secret = "test-worker-secret-0123456789abcdef"


class _ChunkedStreamResponse:
    def __init__(self, chunks, status_code=200, error_after=None, on_chunk=None):
        self.status_code = status_code
        self._chunks = chunks
        self._error_after = error_after
        self._on_chunk = on_chunk
        self.closed = False

    async def aiter_raw(self):
        for idx, chunk in enumerate(self._chunks):
            if self._on_chunk:
                self._on_chunk(idx)
            if self._error_after is not None and idx == self._error_after:
                raise RuntimeError("upstream socket reset")
            yield chunk

    async def aread(self):
        pass

    async def aclose(self):
        self.closed = True


class _FakeGatewayClient:
    def __init__(self, responses):
        self._responses = list(responses)

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, headers=kwargs.get("headers"))

    async def send(self, request, stream=False):
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_stream_proxy_happy_path_tracks_inflight_and_metrics():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 10.0)
    inflight_during_stream = []
    chunks = [b'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n', b"data: [DONE]\n\n"]
    upstream = _ChunkedStreamResponse(
        chunks,
        on_chunk=lambda _: inflight_during_stream.append(workers["w1"]["inflight"]),
    )

    transport = httpx.ASGITransport(app=app)
    with patch("app.routes.get_http_client", return_value=_FakeGatewayClient([upstream])):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "dummy", "messages": [], "stream": True},
                headers=AUTH_HEADERS,
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                body = await resp.aread()

    assert body == b"".join(chunks)
    assert inflight_during_stream == [1, 1]
    assert workers["w1"]["inflight"] == 0
    assert upstream.closed is True
    assert metrics["total_requests"] == 1
    assert metrics["successful_requests"] == 1
    assert metrics["failed_requests"] == 0


@pytest.mark.asyncio
async def test_stream_proxy_midstream_exception_emits_error_and_done():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 10.0)
    upstream = _ChunkedStreamResponse(
        [b'data: {"id":"1"}\n\n', b"never-sent"],
        error_after=1,
    )

    transport = httpx.ASGITransport(app=app)
    with patch("app.routes.get_http_client", return_value=_FakeGatewayClient([upstream])):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "dummy", "messages": [], "stream": True},
                headers=AUTH_HEADERS,
            ) as resp:
                assert resp.status_code == 200
                text = (await resp.aread()).decode("utf-8")

    events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    error_payload = json.loads(events[-2])
    assert error_payload["error"]["type"] == "stream_error"
    assert error_payload["error"]["message"] == "Upstream stream interrupted"
    assert workers["w1"]["inflight"] == 0
    assert upstream.closed is True
    assert metrics["failed_requests"] == 1
    assert metrics["successful_requests"] == 0


@pytest.mark.asyncio
async def test_stream_proxy_relays_split_multibyte_utf8_intact():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 10.0)
    encoded = 'data: {"text":"hello 🚀 world"}\n\ndata: [DONE]\n\n'.encode("utf-8")
    split = encoded.index(b"\xf0") + 2  # Split inside the 4-byte emoji sequence
    upstream = _ChunkedStreamResponse([encoded[:split], encoded[split:]])

    transport = httpx.ASGITransport(app=app)
    with patch("app.routes.get_http_client", return_value=_FakeGatewayClient([upstream])):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "dummy", "messages": [], "stream": True},
                headers=AUTH_HEADERS,
            ) as resp:
                raw = await resp.aread()

    assert raw.decode("utf-8") == encoded.decode("utf-8")


@pytest.mark.asyncio
async def test_stream_proxy_retries_after_500_before_headers():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 10.0)
    update_worker_status("w2", "localhost", 8002, "ready", 0, "m", 10.0)
    bad = _ChunkedStreamResponse([], status_code=500)
    good = _ChunkedStreamResponse([b"data: ok\n\n", b"data: [DONE]\n\n"], status_code=200)

    transport = httpx.ASGITransport(app=app)
    with patch("app.routes.get_http_client", return_value=_FakeGatewayClient([bad, good])):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "dummy", "messages": [], "stream": True},
                headers=AUTH_HEADERS,
            ) as resp:
                assert resp.status_code == 200
                body = await resp.aread()

    assert body == b"data: ok\n\ndata: [DONE]\n\n"
    assert bad.closed is True
    assert good.closed is True
    assert workers["w1"]["status"] == "degraded"
    assert workers["w2"]["status"] == "ready"
    assert workers["w1"]["inflight"] == 0
    assert workers["w2"]["inflight"] == 0


@pytest.mark.asyncio
async def test_stream_proxy_early_disconnect_releases_worker_and_closes():
    from app import routes
    from app.schemas import ChatCompletionRequest

    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 10.0)

    class InfiniteStream:
        status_code = 200
        closed = False

        async def aiter_raw(self):
            yield b"data: first\n\n"
            await asyncio.sleep(10)
            yield b"data: never\n\n"

        async def aclose(self):
            self.closed = True

    upstream = InfiniteStream()
    with patch("httpx.AsyncClient.send", return_value=upstream):
        streaming_resp = await routes.chat_completions(
            ChatCompletionRequest(model="dummy", messages=[], stream=True)
        )
        gen = streaming_resp.body_iterator
        first = await gen.__anext__()
        assert first == b"data: first\n\n"
        assert workers["w1"]["inflight"] == 1
        await gen.aclose()

    assert workers["w1"]["inflight"] == 0
    assert upstream.closed is True


@pytest.mark.xfail(strict=True, reason="B-05: early client disconnect skips record_metrics()")
@pytest.mark.asyncio
async def test_stream_proxy_early_disconnect_records_metric():
    from app import routes
    from app.schemas import ChatCompletionRequest

    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 10.0)

    class TwoChunkStream:
        status_code = 200

        async def aiter_raw(self):
            yield b"data: 1\n\n"
            yield b"data: 2\n\n"

        async def aclose(self):
            pass

    with patch("httpx.AsyncClient.send", return_value=TwoChunkStream()):
        streaming_resp = await routes.chat_completions(
            ChatCompletionRequest(model="dummy", messages=[], stream=True)
        )
        gen = streaming_resp.body_iterator
        await gen.__anext__()
        await gen.aclose()

    assert metrics["total_requests"] == 1


@pytest.mark.xfail(strict=True, reason="B-04: release_worker called before response.aread() on streaming 4xx")
@pytest.mark.asyncio
async def test_stream_4xx_holds_inflight_until_aread_completes():
    from app import routes
    from app.schemas import ChatCompletionRequest
    from fastapi import HTTPException

    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 10.0)
    inflight_during_read = []

    class Slow4xxStream:
        status_code = 429

        async def aread(self):
            inflight_during_read.append(workers["w1"]["inflight"])

        def json(self):
            return {"error": "slow down"}

        async def aclose(self):
            pass

    with patch("httpx.AsyncClient.send", return_value=Slow4xxStream()):
        with pytest.raises(HTTPException) as exc_info:
            await routes.chat_completions(
                ChatCompletionRequest(model="dummy", messages=[], stream=True)
            )
    assert exc_info.value.status_code == 429
    assert inflight_during_read == [1]
