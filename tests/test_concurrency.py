import asyncio
from unittest.mock import patch
import httpx
import pytest
from app.main import app
from app.config import settings
from app.registry import workers, update_worker_status


@pytest.fixture(autouse=True)
def setup_auth_and_registry():
    orig_keys = settings.gateway_api_keys
    orig_secret = settings.worker_shared_secret
    settings.gateway_api_keys = "test-gateway-key"
    settings.worker_shared_secret = "test-worker-secret-0123456789abcdef"
    workers.clear()
    yield
    workers.clear()
    settings.gateway_api_keys = orig_keys
    settings.worker_shared_secret = orig_secret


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
            return httpx.Request(method, url, headers=kwargs.get("headers"))

        async def send(self, request, stream=False):
            seen_urls.append(str(request.url))
            await asyncio.sleep(0.05)
            return MockResponse()

    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer test-gateway-key"}
    with patch("app.routes.get_http_client", return_value=MockClient()):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            responses = await asyncio.gather(
                client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=headers),
                client.post("/v1/chat/completions", json={"model": "dummy", "messages": []}, headers=headers),
            )

    assert all(r.status_code == 200 for r in responses)
    assert len(seen_urls) == 2
    assert any(":8001" in u for u in seen_urls)
    assert any(":8002" in u for u in seen_urls)
    assert workers["worker1"]["inflight"] == 0
    assert workers["worker2"]["inflight"] == 0
