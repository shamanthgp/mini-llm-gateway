import sys
import time
import socket
import asyncio
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Response, Depends, Header
from fastapi.responses import StreamingResponse
import httpx

from app.schemas import ChatCompletionRequest
from app.config import settings
from app.middleware import MaxBodySizeMiddleware
from app.security import verify_worker_secret, INSECURE_WORKER_SECRETS
from app.services.mock_inference import MockInferenceEngine
from app.services.ollama_inference import OllamaInferenceEngine
from app.services.api_inference import ApiInferenceEngine


def verify_gateway_secret(x_worker_secret: str = Header(None)):
    verify_worker_secret(x_worker_secret, settings.worker_shared_secret)


@asynccontextmanager
async def lifespan(app: FastAPI):
    secret = settings.worker_shared_secret.strip()
    if secret in INSECURE_WORKER_SECRETS:
        print("WARNING: WORKER_SHARED_SECRET is unset or insecure; /generate and heartbeats cannot authenticate.")
    task = asyncio.create_task(send_heartbeat())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await announce_offline()


app = FastAPI(title="Mini LLM Gateway Worker", lifespan=lifespan)
app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.max_request_body_bytes)

WORKER_NAME = f"worker-{uuid.uuid4().hex[:6]}"
active_requests = 0
start_time = time.time()

mock_engine = MockInferenceEngine(WORKER_NAME)
ollama_engine = OllamaInferenceEngine(WORKER_NAME)
api_engine = ApiInferenceEngine(WORKER_NAME)


@app.post("/generate", dependencies=[Depends(verify_gateway_secret)])
async def generate(request: ChatCompletionRequest, response: Response):
    global active_requests
    active_requests += 1
    try:
        if request.model == "gpt-3.5-turbo":
            result = await mock_engine.generate(request)
        elif request.model.startswith("ollama-"):
            ollama_request = request.model_copy(update={"model": request.model.removeprefix("ollama-")})
            result = await ollama_engine.generate(ollama_request)
        else:
            result = await api_engine.generate(request)

        response.headers["X-Served-By"] = WORKER_NAME

        if hasattr(result, "__aiter__"):  # It's an AsyncGenerator
            async def wrap_stream():
                global active_requests
                try:
                    async for chunk in result:
                        yield chunk
                finally:
                    active_requests -= 1
            return StreamingResponse(wrap_stream(), media_type="text/event-stream", headers={"X-Served-By": WORKER_NAME})

        active_requests -= 1

        # FastAPI handles serializing dict or BaseModel
        return result
    except Exception:
        active_requests -= 1
        raise


async def post_heartbeat(client: httpx.AsyncClient, status: str, timeout: float = 5.0):
    secret = settings.worker_shared_secret.strip()
    if secret in INSECURE_WORKER_SECRETS:
        return

    host = settings.worker_host if settings.worker_host != "0.0.0.0" else socket.gethostname()
    payload = {
        "worker_name": WORKER_NAME,
        "host": host,
        "port": settings.worker_port,
        "status": status,
        "active_requests": active_requests,
        "model_name": "dynamic",
        "uptime": time.time() - start_time
    }
    headers = {"X-Worker-Secret": secret}
    response = await client.post(f"{settings.worker_gateway_url}/worker/heartbeat", json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()


async def announce_offline():
    """Tell the gateway we are leaving so it need not wait for the heartbeat timeout."""
    try:
        async with httpx.AsyncClient() as client:
            await post_heartbeat(client, "OFFLINE", timeout=2.0)
    except Exception as e:
        print(f"[{WORKER_NAME}] Failed to announce shutdown: {e}")


async def send_heartbeat():
    async with httpx.AsyncClient() as client:
        while True:
            try:
                await post_heartbeat(client, "ready")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"[{WORKER_NAME}] Failed to send heartbeat to {settings.worker_gateway_url}: {e}")

            await asyncio.sleep(5)


if __name__ == "__main__":
    import uvicorn

    # Simple CLI override
    if "--port" in sys.argv:
        idx = sys.argv.index("--port")
        if idx + 1 >= len(sys.argv):
            raise SystemExit("--port requires a value")
        parsed_port = int(sys.argv[idx + 1])
        if not (1 <= parsed_port <= 65535):
            raise SystemExit("--port must be between 1 and 65535")
        settings.worker_port = parsed_port

    uvicorn.run(app, host=settings.worker_host, port=settings.worker_port, log_level="info")
