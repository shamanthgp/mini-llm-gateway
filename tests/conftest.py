import pytest

from app import registry, routes
from app.config import Settings, settings
from app import worker as worker_module


@pytest.fixture(autouse=True)
def reset_global_state():
    """Ensure every test runs with isolated settings, registry, metrics, and HTTP client."""
    orig_settings = {field: getattr(settings, field) for field in Settings.model_fields}
    orig_worker_active = worker_module.active_requests

    registry.workers.clear()
    registry.metrics.update({
        "total_requests": 0,
        "successful_requests": 0,
        "failed_requests": 0,
        "total_latency_ms": 0.0,
    })
    routes.http_client = None
    worker_module.active_requests = 0

    yield

    for field, value in orig_settings.items():
        setattr(settings, field, value)
    registry.workers.clear()
    registry.metrics.update({
        "total_requests": 0,
        "successful_requests": 0,
        "failed_requests": 0,
        "total_latency_ms": 0.0,
    })
    routes.http_client = None
    worker_module.active_requests = orig_worker_active
