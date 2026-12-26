import pytest
from pydantic import ValidationError

from app.schemas import ChatCompletionRequest, ChatMessage, WorkerHeartbeat


def _valid_hb(**overrides):
    base = {
        "worker_name": "worker-1_a.b",
        "host": "127.0.0.1",
        "port": 8001,
        "status": "ready",
        "active_requests": 0,
        "model_name": "gpt-3.5-turbo",
        "uptime": 0.0,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("bad_char", ["\x00", "\x1f", "\n", "\r", "\x7f"])
def test_control_chars_rejected_in_model_name_and_model(bad_char):
    with pytest.raises(ValidationError):
        WorkerHeartbeat(**_valid_hb(model_name=f"llama{bad_char}3"))
    with pytest.raises(ValidationError):
        ChatCompletionRequest(model=f"gpt{bad_char}4", messages=[])


@pytest.mark.parametrize("bad_model", ["", "   ", "gpt 4", "a\tb", "x" * 257])
def test_model_validation_rejects_invalid_values(bad_model):
    with pytest.raises(ValidationError):
        ChatCompletionRequest(model=bad_model, messages=[])


def test_model_whitespace_is_trimmed():
    req = ChatCompletionRequest(model="  gpt-4o  ", messages=[])
    assert req.model == "gpt-4o"


def test_worker_heartbeat_boundaries():
    assert WorkerHeartbeat(**_valid_hb(worker_name="a", active_requests=0, model_name="m")).uptime == 0.0
    assert WorkerHeartbeat(**_valid_hb(worker_name="w" * 64, active_requests=100000, model_name="m" * 128))

    for bad in [
        {"worker_name": ""},
        {"worker_name": "w" * 65},
        {"worker_name": "bad name"},
        {"status": "READY"},
        {"status": "degraded"},
        {"status": "offline"},
        {"active_requests": -1},
        {"active_requests": 100001},
        {"model_name": ""},
        {"model_name": "m" * 129},
        {"uptime": -0.1},
    ]:
        with pytest.raises(ValidationError):
            WorkerHeartbeat(**_valid_hb(**bad))


@pytest.mark.parametrize("role", ["system", "user", "assistant", "tool", "function", "developer"])
def test_chat_message_accepts_all_supported_roles_and_extras(role):
    msg = ChatMessage(role=role, content="hi", name="tester", tool_calls=[{"id": "1"}])
    assert msg.role == role
    assert msg.model_extra["name"] == "tester"


def test_chat_message_invalid_role_and_content_type():
    with pytest.raises(ValidationError):
        ChatMessage(role="moderator", content="hi")
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content={"nested": "dict"})


def test_chat_completion_request_boundaries_and_extras():
    assert len(ChatCompletionRequest(model="m", messages=[ChatMessage(role="user", content="x")] * 1000).messages) == 1000
    assert ChatCompletionRequest(model="m", messages=[], temperature=0.0, max_tokens=1, response_format={"type": "json_object"}).model_extra["response_format"] == {"type": "json_object"}
    assert ChatCompletionRequest(model="m", messages=[], temperature=2.0, max_tokens=32768, top_p=0.9)
    assert ChatCompletionRequest(model="m", messages=[], max_tokens=None).max_tokens is None

    for bad in [
        {"messages": [ChatMessage(role="user", content="x")] * 1001},
        {"temperature": -0.01},
        {"temperature": 2.01},
        {"max_tokens": -1},
        {"max_tokens": 32769},
    ]:
        payload = {"model": "m", "messages": []}
        payload.update(bad)
        with pytest.raises(ValidationError):
            ChatCompletionRequest(**payload)


@pytest.mark.parametrize("factory", [
    lambda: ChatCompletionRequest(model="m", messages=[], temperature=float("nan")),
    lambda: ChatCompletionRequest(model="m", messages=[], temperature=float("inf")),
    lambda: WorkerHeartbeat(**_valid_hb(uptime=float("nan"))),
])
def test_non_finite_floats_rejected_by_bounds(factory):
    with pytest.raises(ValidationError):
        factory()


@pytest.mark.xfail(strict=True, reason="B-13: uptime has no upper bound or allow_inf_nan=False so +inf passes")
def test_uptime_rejects_positive_infinity():
    with pytest.raises(ValidationError):
        WorkerHeartbeat(**_valid_hb(uptime=float("inf")))
