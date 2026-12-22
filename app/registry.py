import time
from typing import Optional, Dict, Any, List

HEARTBEAT_TIMEOUT = 15.0
REPLACED_AFTER = 7.5  # More than one missed 5s heartbeat
MAX_WORKERS = 1000

workers: Dict[str, Any] = {}

metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_latency_ms": 0.0
}


class RegistryFullError(Exception):
    """Raised when the worker registry has reached MAX_WORKERS."""


def update_worker_status(worker_name: str, host: str, port: int, status: str, active_requests: int, model_name: str, uptime: float):
    if worker_name not in workers:
        if len(workers) >= MAX_WORKERS:
            raise RegistryFullError("Worker registry capacity reached")
        workers[worker_name] = {"inflight": 0}

    now = time.time()
    workers[worker_name].update({
        "host": host,
        "port": port,
        "status": status,
        "active_requests": active_requests,
        "model_name": model_name,
        "uptime": uptime,
        "last_heartbeat": now
    })

    # A restarted worker gets a new name. Drop the dead entry it replaced at the same
    # address, but only once that entry is silent, so live workers are never evicted.
    if status != "OFFLINE":
        replaced = [
            name for name, data in workers.items()
            if name != worker_name and data["host"] == host and data["port"] == port
            and (data["status"] == "OFFLINE" or now - data["last_heartbeat"] > REPLACED_AFTER)
        ]
        for name in replaced:
            del workers[name]


def is_alive(data: Dict[str, Any], now: float) -> bool:
    return data["status"] != "OFFLINE" and now - data["last_heartbeat"] <= HEARTBEAT_TIMEOUT


def get_workers_snapshot() -> Dict[str, Any]:
    """Workers plus alive/total counts, judged at read time rather than at the last prune."""
    now = time.time()
    snapshot = {
        name: data if is_alive(data, now) else {**data, "status": "OFFLINE"}
        for name, data in workers.items()
    }
    alive = sum(data["status"] != "OFFLINE" for data in snapshot.values())
    return {"workers": snapshot, "alive": alive, "total": len(snapshot)}


def get_least_busy_worker(exclude: set = None) -> Optional[str]:
    exclude = exclude or set()
    current_time = time.time()
    active_workers = {}
    for name, data in workers.items():
        if current_time - data.get("last_heartbeat", 0) <= HEARTBEAT_TIMEOUT:
            if data.get("status") == "ready" and name not in exclude:
                active_workers[name] = data

    if not active_workers:
        return None

    return min(active_workers.keys(), key=lambda name: (active_workers[name].get("inflight", 0), active_workers[name].get("active_requests", 0)))


def acquire_worker(name: str):
    if name in workers:
        workers[name]["inflight"] = workers[name].get("inflight", 0) + 1


def release_worker(name: str):
    if name in workers:
        workers[name]["inflight"] = max(0, workers[name].get("inflight", 0) - 1)


def mark_worker_offline(name: str):
    if name in workers:
        workers[name]["status"] = "OFFLINE"


def mark_worker_degraded(name: str):
    """The worker answered with an error: alive, but not routed to until its next heartbeat."""
    if name in workers and workers[name]["status"] != "OFFLINE":
        workers[name]["status"] = "degraded"


def prune_stale_workers() -> List[str]:
    current_time = time.time()
    stale = [
        name for name, data in workers.items()
        if current_time - data["last_heartbeat"] > HEARTBEAT_TIMEOUT and data["status"] != "OFFLINE"
    ]
    for name in stale:
        workers[name]["status"] = "OFFLINE"

    dead = [
        name for name, data in workers.items()
        if current_time - data["last_heartbeat"] > HEARTBEAT_TIMEOUT + 60.0
    ]
    for name in dead:
        del workers[name]

    return stale


def record_metrics(success: bool, latency_ms: float):
    metrics["total_requests"] += 1
    if success:
        metrics["successful_requests"] += 1
        metrics["total_latency_ms"] += latency_ms
    else:
        metrics["failed_requests"] += 1


def get_metrics() -> Dict[str, Any]:
    active = sum(w.get("inflight", 0) for w in workers.values() if w.get("status") == "ready")
    avg_latency = 0
    if metrics["successful_requests"] > 0:
        avg_latency = metrics["total_latency_ms"] / metrics["successful_requests"]

    return {
        "total_requests": metrics["total_requests"],
        "successful_requests": metrics["successful_requests"],
        "failed_requests": metrics["failed_requests"],
        "active_requests": active,
        "avg_latency_ms": avg_latency
    }
