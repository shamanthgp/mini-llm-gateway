import logging
import httpx
import json
from fastapi import HTTPException
from typing import AsyncGenerator, Union
from app.services.inference import InferenceEngine
from app.schemas import ChatCompletionRequest
from app.config import settings
from app.security import INSECURE_API_KEYS

logger = logging.getLogger(__name__)


class ApiInferenceEngine(InferenceEngine):
    def __init__(self, worker_name: str):
        self.worker_name = worker_name
        self.api_url = settings.api_base_url.rstrip("/") + "/chat/completions"
        self.api_key = settings.api_key.strip()
        self.model_name = "cloud-api-proxy"

    def _redact_secret(self, text: str) -> str:
        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "[REDACTED]")
        return text

    def _ensure_api_key_configured(self) -> None:
        if self.api_key in INSECURE_API_KEYS:
            raise HTTPException(status_code=503, detail="Cloud inference API key is not configured")

    async def generate(self, request: ChatCompletionRequest) -> Union[dict, AsyncGenerator[str, None]]:
        self._ensure_api_key_configured()
        payload = request.model_dump(exclude_none=True)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        if request.stream:
            async def stream_generator() -> AsyncGenerator[str, None]:
                async with httpx.AsyncClient() as client:
                    try:
                        async with client.stream("POST", self.api_url, json=payload, headers=headers, timeout=120.0) as response:
                            if response.status_code != 200:
                                await response.aread()
                                error_msg = f"API Error {response.status_code}: {self._redact_secret(response.text)}"
                                error_json = json.dumps({"error": {"message": error_msg, "type": "api_error"}})
                                yield f"data: {error_json}\n\n"
                                yield "data: [DONE]\n\n"
                                return

                            async for line in response.aiter_lines():
                                if line and line.startswith("data: "):
                                    yield f"{line}\n\n"
                    except Exception:
                        logger.exception("Cloud API streaming error")
                        error_json = json.dumps({"error": {"message": "Upstream inference API unreachable", "type": "api_error"}})
                        yield f"data: {error_json}\n\n"
                        yield "data: [DONE]\n\n"
            return stream_generator()
        else:
            async with httpx.AsyncClient() as client:
                try:
                    response = await client.post(self.api_url, json=payload, headers=headers, timeout=120.0)
                    response.raise_for_status()
                    return response.json()
                except httpx.HTTPStatusError as e:
                    raise HTTPException(
                        status_code=e.response.status_code,
                        detail=f"API Error: {self._redact_secret(e.response.text)}"
                    )
                except httpx.RequestError as e:
                    logger.warning("Cloud API unreachable: %s", e)
                    raise HTTPException(status_code=502, detail="Upstream inference API unreachable")
