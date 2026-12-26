import json

import pytest

from app.middleware import MaxBodySizeMiddleware, SecurityHeadersMiddleware


async def _ok_app(scope, receive, send):
    if scope["type"] == "http":
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


async def _invoke(app, scope, chunks=None):
    queue = list(chunks or [{"type": "http.request", "body": b"", "more_body": False}])
    sent = []

    async def receive():
        return queue.pop(0)

    async def send(msg):
        sent.append(msg)

    await app(scope, receive, send)
    return sent


@pytest.mark.asyncio
async def test_max_body_invalid_content_length_returns_400():
    guarded = MaxBodySizeMiddleware(_ok_app, max_bytes=100)
    sent = await _invoke(guarded, {"type": "http", "headers": [(b"content-length", b"abc")]})
    assert sent[0]["status"] == 400
    assert json.loads(sent[1]["body"])["detail"] == "Invalid Content-Length header"


@pytest.mark.asyncio
@pytest.mark.parametrize("size,expected", [(10, 200), (11, 413)])
async def test_max_body_exact_boundary_content_length_and_chunked(size, expected):
    guarded = MaxBodySizeMiddleware(_ok_app, max_bytes=10)
    body = b"a" * size

    sent_cl = await _invoke(
        guarded,
        {"type": "http", "headers": [(b"content-length", str(size).encode())]},
        chunks=[{"type": "http.request", "body": body, "more_body": False}],
    )
    assert sent_cl[0]["status"] == expected

    sent_chunked = await _invoke(
        guarded,
        {"type": "http", "headers": []},
        chunks=[
            {"type": "http.request", "body": body[:5], "more_body": True},
            {"type": "http.request", "body": body[5:], "more_body": False},
        ],
    )
    assert sent_chunked[0]["status"] == expected


@pytest.mark.asyncio
async def test_max_body_spoofed_small_content_length_still_capped():
    guarded = MaxBodySizeMiddleware(_ok_app, max_bytes=10)
    sent = await _invoke(
        guarded,
        {"type": "http", "headers": [(b"content-length", b"2")]},
        chunks=[{"type": "http.request", "body": b"0123456789X", "more_body": False}],
    )
    assert sent[0]["status"] == 413


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_type", ["lifespan", "websocket"])
async def test_middlewares_pass_through_non_http_scopes(scope_type):
    called = []

    async def spy_app(scope, receive, send):
        called.append(scope["type"])

    await MaxBodySizeMiddleware(spy_app, max_bytes=10)({"type": scope_type}, None, None)
    await SecurityHeadersMiddleware(spy_app)({"type": scope_type}, None, None)
    assert called == [scope_type, scope_type]


@pytest.mark.asyncio
async def test_security_headers_do_not_overwrite_existing_headers():
    async def custom_app(scope, receive, send):
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"x-frame-options", b"SAMEORIGIN"),
                (b"cache-control", b"public, max-age=60"),
            ],
        })
        await send({"type": "http.response.body", "body": b"ok"})

    wrapped = SecurityHeadersMiddleware(custom_app)
    sent = await _invoke(wrapped, {"type": "http", "path": "/metrics", "headers": []})
    hdrs = dict(sent[0]["headers"])
    assert hdrs[b"x-frame-options"] == b"SAMEORIGIN"
    assert hdrs[b"cache-control"] == b"public, max-age=60"
    assert hdrs[b"x-content-type-options"] == b"nosniff"


@pytest.mark.asyncio
async def test_max_body_does_not_send_duplicate_response_after_start():
    async def stream_then_read_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await receive()  # Exceeds max_bytes after response started

    guarded = MaxBodySizeMiddleware(stream_then_read_app, max_bytes=5)
    sent = await _invoke(
        guarded,
        {"type": "http", "headers": []},
        chunks=[{"type": "http.request", "body": b"123456", "more_body": False}],
    )
    assert len([m for m in sent if m["type"] == "http.response.start"]) == 1


@pytest.mark.xfail(strict=True, reason="B-08: duplicate Content-Length headers overwrite silently instead of returning 400")
@pytest.mark.asyncio
async def test_max_body_rejects_duplicate_content_length_headers():
    guarded = MaxBodySizeMiddleware(_ok_app, max_bytes=100)
    sent = await _invoke(
        guarded,
        {"type": "http", "headers": [(b"content-length", b"9999"), (b"content-length", b"5")]},
        chunks=[{"type": "http.request", "body": b"hello", "more_body": False}],
    )
    assert sent[0]["status"] == 400
