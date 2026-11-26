import asyncio
from unittest.mock import patch
import httpx
import pytest
from app.main import app
from app.registry import workers, update_worker_status


@pytest.fixture(autouse=True)
def reset_registry():
    workers.clear()


@pytest.mark.asyncio
async def test_concurrent_requests_distribute_across_workers():
    update_worker_status("worker1", "localhost", 8001, "ready", 0, "dummy", 10.0)
    update_worker_status("worker2", "localhost", 8002, "ready", 0, "dummy", 10.0)

    seen_urls = []

    class MockResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    class MockClient:
        def build_request(self, method, url, **kwargs):
            return httpx.Request(method, url)

        async def send(self, request, stream=False):
            seen_urls.append(str(request.url))
            await asyncio.sleep(0.05)
            return MockResponse()

    transport = httpx.ASGITransport(app=app)
    with patch("app.routes.get_http_client", return_value=MockClient()):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            responses = await asyncio.gather(
                client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}),
                client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}),
            )

    assert all(r.status_code == 200 for r in responses)
    assert len(seen_urls) == 2
    assert any(":8001" in u for u in seen_urls)
    assert any(":8002" in u for u in seen_urls)
    assert workers["worker1"]["inflight"] == 0
    assert workers["worker2"]["inflight"] == 0
