import time
import pytest
from app.registry import (
    get_least_busy_worker,
    get_workers_snapshot,
    mark_worker_degraded,
    update_worker_status,
    workers,
)

@pytest.fixture(autouse=True)
def reset_registry():
    workers.clear()

def test_add_worker():
    update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 100.0)
    assert "worker-1" in workers

def test_get_least_busy_worker():
    update_worker_status("worker-1", "localhost", 8001, "ready", 5, "mock-model", 100.0)
    update_worker_status("worker-2", "localhost", 8002, "ready", 2, "mock-model", 100.0)
    assert get_least_busy_worker() == "worker-2"

def add_three_workers():
    for i in (1, 2, 3):
        update_worker_status(f"worker-{i}", "localhost", 8000 + i, "ready", 0, "mock-model", 100.0)

def test_snapshot_counts_alive_workers():
    add_three_workers()
    snapshot = get_workers_snapshot()
    assert (snapshot["alive"], snapshot["total"]) == (3, 3)

def test_snapshot_expires_silent_worker_without_prune():
    add_three_workers()
    workers["worker-3"]["last_heartbeat"] = time.time() - 16.0
    snapshot = get_workers_snapshot()
    assert (snapshot["alive"], snapshot["total"]) == (2, 3)
    assert snapshot["workers"]["worker-3"]["status"] == "OFFLINE"

def test_degraded_worker_is_alive_but_not_routed():
    add_three_workers()
    mark_worker_degraded("worker-1")
    assert get_workers_snapshot()["alive"] == 3
    assert get_least_busy_worker(exclude={"worker-2", "worker-3"}) is None

def test_degraded_does_not_revive_offline_worker():
    add_three_workers()
    update_worker_status("worker-1", "localhost", 8001, "OFFLINE", 0, "mock-model", 100.0)
    mark_worker_degraded("worker-1")
    assert get_workers_snapshot()["alive"] == 2

def test_restarted_worker_replaces_silent_entry():
    add_three_workers()
    workers["worker-3"]["last_heartbeat"] = time.time() - 9.0
    update_worker_status("worker-3b", "localhost", 8003, "ready", 0, "mock-model", 1.0)
    snapshot = get_workers_snapshot()
    assert (snapshot["alive"], snapshot["total"]) == (3, 3)
    assert "worker-3" not in snapshot["workers"]

def test_same_address_does_not_evict_live_worker():
    add_three_workers()
    update_worker_status("worker-3b", "localhost", 8003, "ready", 0, "mock-model", 1.0)
    assert "worker-3" in workers
