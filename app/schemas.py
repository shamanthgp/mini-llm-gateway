from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import List, Optional, Dict, Union, Literal
from app.security import is_valid_hostname_or_ip


def _reject_control_chars(value: str, field_name: str) -> str:
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{field_name} contains invalid control characters")
    return value


class WorkerHeartbeat(BaseModel):
    worker_name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    host: str = Field(..., min_length=1, max_length=253)
    port: int = Field(..., ge=1, le=65535)
    status: Literal["ready", "busy", "draining", "OFFLINE"]
    active_requests: int = Field(..., ge=0, le=100000)
    model_name: str = Field(..., min_length=1, max_length=128)
    uptime: float = Field(..., ge=0.0)

    @field_validator("host")
    @classmethod
    def validate_host(cls, v: str) -> str:
        return is_valid_hostname_or_ip(v)

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        return _reject_control_chars(v, "model_name")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "user", "assistant", "tool", "function", "developer"]
    content: Optional[Union[str, list]] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = Field(..., min_length=1, max_length=256)
    messages: List[ChatMessage] = Field(..., max_length=1000)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=100, ge=1, le=32768)
    stream: Optional[bool] = False

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        cleaned = _reject_control_chars(v.strip(), "model")
        if not cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError("model must not be empty or contain whitespace")
        return cleaned


class ChatCompletionChoice(BaseModel):
    index: int
    message: Optional[ChatMessage] = None
    delta: Optional[ChatMessage] = None
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Optional[Dict[str, int]] = None
