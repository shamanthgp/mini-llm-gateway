import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.routes import router, close_http_client
from app.registry import prune_stale_workers
from app.config import settings
from app.middleware import MaxBodySizeMiddleware, SecurityHeadersMiddleware
from app.security import INSECURE_WORKER_SECRETS, build_cors_config


async def background_pruner():
    while True:
        stale = prune_stale_workers()
        for name in stale:
            print(f"Gateway: Marked worker {name} as offline")
        await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    keys = [k.strip() for k in settings.gateway_api_keys.split(",") if k.strip()]
    if not keys:
        if settings.allow_unauthenticated:
            print("WARNING: ALLOW_UNAUTHENTICATED=true with empty GATEWAY_API_KEYS. Gateway is running WITHOUT client auth!")
        else:
            print("WARNING: GATEWAY_API_KEYS is empty. Client requests will be rejected (503) until configured.")
    secret = settings.worker_shared_secret.strip()
    if secret in INSECURE_WORKER_SECRETS:
        print("WARNING: WORKER_SHARED_SECRET is unset or uses an insecure placeholder; worker endpoints will return 503.")
    elif len(secret) < 16 or secret == "my-secret-token":
        print("WARNING: WORKER_SHARED_SECRET is weak; use at least 16 random bytes.")

    task = asyncio.create_task(background_pruner())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await close_http_client()


app = FastAPI(title="Mini LLM Gateway", lifespan=lifespan)

origins, allow_credentials = build_cors_config(settings.cors_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.max_request_body_bytes)
app.add_middleware(SecurityHeadersMiddleware)

app.include_router(router)

static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def serve_frontend():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend not found"}
