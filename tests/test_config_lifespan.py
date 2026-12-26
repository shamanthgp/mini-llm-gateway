import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import main
from app.config import Settings, settings


def test_settings_numeric_boundaries_and_extra_ignored():
    s = Settings(
        gateway_port=1,
        worker_port=65535,
        max_retries=0,
        max_request_body_bytes=1024,
        UNKNOWN_EXTRA_FLAG="ignored",
    )
    assert s.max_retries == 0
    assert Settings(max_retries=10, max_request_body_bytes=100 * 1024 * 1024).max_retries == 10

    for bad in [
        {"gateway_port": 0},
        {"gateway_port": 65536},
        {"worker_port": 0},
        {"worker_port": 65536},
        {"max_retries": -1},
        {"max_retries": 11},
        {"max_request_body_bytes": 1023},
        {"max_request_body_bytes": 100 * 1024 * 1024 + 1},
        {"worker_gateway_url": "ftp://gateway:8000"},
        {"worker_shared_secret": "abc\x00def"},
        {"api_key": "sk\x00key"},
    ]:
        with pytest.raises(ValidationError):
            Settings(**bad)


@pytest.mark.asyncio
@pytest.mark.parametrize("keys,allow_unauth,secret,expected_substrings,forbidden_substrings", [
    ("", False, "a" * 20, ["GATEWAY_API_KEYS is empty"], ["ALLOW_UNAUTHENTICATED"]),
    ("", True, "a" * 20, ["WITHOUT client auth"], []),
    ("client-key", False, "changeme", ["insecure placeholder"], []),
    ("client-key", False, "short", ["WORKER_SHARED_SECRET is weak"], []),
    ("client-key", False, "my-secret-token", ["WORKER_SHARED_SECRET is weak"], []),
    ("client-key", False, "s" * 24, [], ["WARNING:"]),
])
async def test_gateway_lifespan_warnings_and_shutdown_cleanup(
    capsys, keys, allow_unauth, secret, expected_substrings, forbidden_substrings
):
    settings.gateway_api_keys = keys
    settings.allow_unauthenticated = allow_unauth
    settings.worker_shared_secret = secret

    close_mock = AsyncMock()

    async def idle_pruner():
        await asyncio.sleep(60)

    with (
        patch("app.main.background_pruner", side_effect=idle_pruner),
        patch("app.main.close_http_client", new=close_mock),
    ):
        async with main.lifespan(main.app):
            pass

    out = capsys.readouterr().out
    for expected in expected_substrings:
        assert expected in out
    for forbidden in forbidden_substrings:
        assert forbidden not in out
    close_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_background_pruner_logs_offline_workers(capsys):
    async def stop_after_one_cycle(_):
        raise asyncio.CancelledError()

    with (
        patch("app.main.prune_stale_workers", return_value=["w-dead-1"]),
        patch("app.main.asyncio.sleep", side_effect=stop_after_one_cycle),
    ):
        with pytest.raises(asyncio.CancelledError):
            await main.background_pruner()

    assert "Marked worker w-dead-1 as offline" in capsys.readouterr().out


def test_serve_frontend_missing_index_fallback():
    client = TestClient(main.app)
    with patch("app.main.os.path.exists", return_value=False):
        resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json() == {"message": "Frontend not found"}


def test_static_assets_served_with_security_headers():
    client = TestClient(main.app)
    for path in ("/static/styles.css", "/static/script.js"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "cache-control" not in resp.headers or resp.headers["cache-control"] != "no-store"
