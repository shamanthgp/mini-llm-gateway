from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from app.security import validate_http_url


class Settings(BaseSettings):
    gateway_host: str = "0.0.0.0"
    gateway_port: int = Field(default=8000, ge=1, le=65535)

    worker_host: str = "0.0.0.0"
    worker_port: int = Field(default=8001, ge=1, le=65535)
    worker_gateway_url: str = "http://localhost:8000"

    inference_engine: str = "mock"  # "mock" or "ollama"
    ollama_url: str = "http://localhost:11434"

    api_base_url: str = "https://api.openai.com/v1"
    api_key: str = ""

    max_retries: int = Field(default=2, ge=0, le=10)
    max_request_body_bytes: int = Field(default=2 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)

    gateway_api_keys: str = ""
    allow_unauthenticated: bool = False
    worker_shared_secret: str = ""
    worker_allowed_hosts: str = ""
    cors_origins: str = "http://localhost:8000"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("worker_gateway_url", "ollama_url", "api_base_url")
    @classmethod
    def check_urls(cls, v: str, info) -> str:
        return validate_http_url(v, info.field_name)

    @field_validator("api_key", "worker_shared_secret")
    @classmethod
    def check_no_header_injection(cls, v: str, info) -> str:
        if any(ch in v for ch in ("\r", "\n", "\x00")):
            raise ValueError(f"{info.field_name} must not contain newline or null characters")
        return v


settings = Settings()
