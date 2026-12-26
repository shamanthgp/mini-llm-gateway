import asyncio
import json
from unittest.mock import patch

import httpx
import pytest

from app import routes
from app.config import settings
from app.main import app as gateway_app
from app.registry import workers
from app.worker import app as worker_app

CLIENT_KEY = "e2e-client-key-0123456789abcdef"
WORKER_SECRET = "e2e-worker-secret-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {CLIENT_KEY}"}
W_HEADERS = {"X-Worker-Secret": WORKER_SECRET}


@pytest.fixture(autouse=True)
def configure_e2e_auth():
    settings.gateway_api_keys = CLIENT_KEY
    settings.worker_shared_secret = WORKER_SECRET


def _worker_payload(name, port, status="ready"):
    return {
        "worker_name": name,
        "host": "127.0.0.1",
        "port": port,
        "status": status,
        "active_requests": 0,
        "model_name": "dynamic",
        "uptime": 1.0,
    }


@pytest.mark.asyncio
async def test_e2e_gateway_and_worker_non_stream_and_stream():
    worker_transport = httpx.ASGITransport(app=worker_app)
    gw_transport = httpx.ASGITransport(app=gateway_app)

    async with httpx.AsyncClient(transport=worker_transport) as routed_client:
        with (
            patch("app.routes.get_http_client", return_value=routed_client),
            patch("app.services.mock_inference.asyncio.sleep", return_value=None),
        ):
            async with httpx.AsyncClient(transport=gw_transport, base_url="http://gateway") as gw:
                for name, port in (("w-a", 8001), ("w-b", 8002)):
                    hb = await gw.post("/worker/heartbeat", json=_worker_payload(name, port), headers=W_HEADERS)
                    assert hb.status_code == 200

                listing = await gw.get("/workers", headers=AUTH)
                assert listing.status_code == 200
                assert (listing.json()["alive"], listing.json()["total"]) == (2, 2)

                non_stream = await gw.post(
                    "/v1/chat/completions",
                    json={"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5},
                    headers=AUTH,
                )
                assert non_stream.status_code == 200
                assert non_stream.json()["object"] == "chat.completion"
                assert non_stream.json()["usage"]["completion_tokens"] == 5

                async with gw.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": True},
                    headers=AUTH,
                ) as stream_resp:
                    assert stream_resp.status_code == 200
                    body = (await stream_resp.aread()).decode("utf-8")

                events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
                assert events[-1] == "[DONE]"
                assert json.loads(events[-2])["choices"][0]["finish_reason"] == "stop"

                m = (await gw.get("/metrics", headers=AUTH)).json()
                assert (m["total_requests"], m["successful_requests"], m["failed_requests"], m["active_requests"]) == (2, 2, 0, 0)


@pytest.mark.asyncio
async def test_e2e_graceful_shutdown_and_replacement_on_same_port():
    worker_transport = httpx.ASGITransport(app=worker_app)
    gw_transport = httpx.ASGITransport(app=gateway_app)

    async with httpx.AsyncClient(transport=worker_transport) as routed_client:
        with (
            patch("app.routes.get_http_client", return_value=routed_client),
            patch("app.services.mock_inference.asyncio.sleep", return_value=None),
        ):
            async with httpx.AsyncClient(transport=gw_transport, base_url="http://gateway") as gw:
                await gw.post("/worker/heartbeat", json=_worker_payload("old-w", 8001, "ready"), headers=W_HEADERS)
                await gw.post("/worker/heartbeat", json=_worker_payload("old-w", 8001, "OFFLINE"), headers=W_HEADERS)
                await gw.post("/worker/heartbeat", json=_worker_payload("new-w", 8001, "ready"), headers=W_HEADERS)

                snap = (await gw.get("/workers", headers=AUTH)).json()
                assert (snap["alive"], snap["total"]) == (1, 1)
                assert "old-w" not in snap["workers"]
                assert "new-w" in snap["workers"]

                resp = await gw.post(
                    "/v1/chat/completions",
                    json={"model": "gpt-3.5-turbo", "messages": [], "max_tokens": 2},
                    headers=AUTH,
                )
                assert resp.status_code == 200


@pytest.mark.asyncio
async def test_e2e_unclean_worker_death_fails_over():
    worker_transport = httpx.ASGITransport(app=worker_app)
    gw_transport = httpx.ASGITransport(app=gateway_app)
    real_client = httpx.AsyncClient(transport=worker_transport)

    class FailingPort8001Client:
        def build_request(self, method, url, **kwargs):
            return real_client.build_request(method, url, **kwargs)

        async def send(self, request, stream=False):
            if request.url.port == 8001:
                raise httpx.ConnectError("worker crashed")
            return await real_client.send(request, stream=stream)

    try:
        with (
            patch("app.routes.get_http_client", return_value=FailingPort8001Client()),
            patch("app.services.mock_inference.asyncio.sleep", return_value=None),
        ):
            async with httpx.AsyncClient(transport=gw_transport, base_url="http://gateway") as gw:
                await gw.post("/worker/heartbeat", json=_worker_payload("w-dead", 8001), headers=W_HEADERS)
                await gw.post("/worker/heartbeat", json=_worker_payload("w-live", 8002), headers=W_HEADERS)

                resp = await gw.post(
                    "/v1/chat/completions",
                    json={"model": "gpt-3.5-turbo", "messages": [], "max_tokens": 2},
                    headers=AUTH,
                )
                assert resp.status_code == 200
                assert workers["w-dead"]["status"] == "OFFLINE"
                assert workers["w-live"]["status"] == "ready"
    finally:
        await real_client.aclose()


@pytest.mark.asyncio
async def test_e2e_high_fanout_concurrency_mixed_stream_and_non_stream():
    gw_transport = httpx.ASGITransport(app=gateway_app)
    hits = {8001: 0, 8002: 0, 8003: 0}

    class FakeWorkerResponse:
        def __init__(self, port, stream):
            self.status_code = 200
            self._port = port
            self._stream = stream

        def json(self):
            return {"worker_port": self._port, "choices": []}

        async def aiter_raw(self):
            await asyncio.sleep(0.01)
            yield f"data: {json.dumps({'port': self._port})}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            pass

    class FanoutClient:
        def build_request(self, method, url, **kwargs):
            return httpx.Request(method, url, content=json.dumps(kwargs.get("json", {})).encode("utf-8"))

        async def send(self, request, stream=False):
            port = request.url.port
            hits[port] += 1
            if port == 8003:
                raise httpx.ConnectError("w3 unreachable")
            await asyncio.sleep(0.02)
            return FakeWorkerResponse(port, stream)

    with patch("app.routes.get_http_client", return_value=FanoutClient()):
        async with httpx.AsyncClient(transport=gw_transport, base_url="http://gateway") as gw:
            for port in (8001, 8002, 8003):
                await gw.post("/worker/heartbeat", json=_worker_payload(f"w-{port}", port), headers=W_HEADERS)

            async def send_one(i):
                is_stream = (i % 2 == 0)
                if is_stream:
                    async with gw.stream(
                        "POST",
                        "/v1/chat/completions",
                        json={"model": "dummy", "messages": [], "stream": True},
                        headers=AUTH,
                    ) as r:
                        body = await r.aread()
                        assert r.status_code == 200
                        assert b"[DONE]" in body
                else:
                    r = await gw.post(
                        "/v1/chat/completions",
                        json={"model": "dummy", "messages": [], "stream": False},
                        headers=AUTH,
                    )
                    assert r.status_code == 200

            await asyncio.gather(*(send_one(i) for i in range(20)))
            m = (await gw.get("/metrics", headers=AUTH)).json()

    assert hits[8001] > 0 and hits[8002] > 0
    assert workers["w-8003"]["status"] == "OFFLINE"
    assert all(w["inflight"] == 0 for w in workers.values())
    assert m["total_requests"] == 20
    assert m["successful_requests"] == 20
    assert m["failed_requests"] == 0
    assert m["active_requests"] == 0
    assert routes.http_client is None
