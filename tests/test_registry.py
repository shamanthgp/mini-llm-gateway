import time
from unittest.mock import patch
import pytest
from app.registry import (
    HEARTBEAT_TIMEOUT,
    MAX_WORKERS,
    REPLACED_AFTER,
    RegistryFullError,
    acquire_worker,
    get_least_busy_worker,
    get_metrics,
    get_workers_snapshot,
    mark_worker_degraded,
    mark_worker_offline,
    prune_stale_workers,
    record_metrics,
    release_worker,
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


def test_tie_breaker_uses_active_requests():
    update_worker_status("worker-1", "localhost", 8001, "ready", 5, "mock-model", 10.0)
    update_worker_status("worker-2", "localhost", 8002, "ready", 2, "mock-model", 10.0)
    acquire_worker("worker-1")
    acquire_worker("worker-2")
    assert get_least_busy_worker() == "worker-2"


def test_inflight_takes_priority_over_active_requests():
    update_worker_status("worker-1", "localhost", 8001, "ready", 10, "mock-model", 10.0)
    update_worker_status("worker-2", "localhost", 8002, "ready", 0, "mock-model", 10.0)
    acquire_worker("worker-2")
    assert get_least_busy_worker() == "worker-1"


@pytest.mark.parametrize("status", ["busy", "draining", "OFFLINE"])
def test_non_ready_statuses_are_excluded_from_routing(status):
    update_worker_status("worker-1", "localhost", 8001, status, 0, "mock-model", 10.0)
    assert get_least_busy_worker() is None


def test_expired_ready_worker_is_excluded_from_routing():
    update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 10.0)
    workers["worker-1"]["last_heartbeat"] = time.time() - (HEARTBEAT_TIMEOUT + 0.1)
    assert get_least_busy_worker() is None


def test_heartbeat_timeout_exact_boundary():
    base = 1_000_000.0
    with patch("app.registry.time.time", return_value=base):
        update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 10.0)
    with patch("app.registry.time.time", return_value=base + HEARTBEAT_TIMEOUT):
        assert get_workers_snapshot()["alive"] == 1
        assert get_least_busy_worker() == "worker-1"
    with patch("app.registry.time.time", return_value=base + HEARTBEAT_TIMEOUT + 0.01):
        assert get_workers_snapshot()["alive"] == 0
        assert get_least_busy_worker() is None


def test_offline_worker_is_replaced_immediately_on_restart():
    update_worker_status("worker-1", "localhost", 8001, "OFFLINE", 0, "mock-model", 10.0)
    update_worker_status("worker-1b", "localhost", 8001, "ready", 0, "mock-model", 1.0)
    assert "worker-1" not in workers
    assert "worker-1b" in workers


def test_replaced_after_boundary():
    base = 1_000_000.0
    with patch("app.registry.time.time", return_value=base):
        update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 10.0)
    with patch("app.registry.time.time", return_value=base + REPLACED_AFTER - 0.1):
        update_worker_status("worker-1b", "localhost", 8001, "ready", 0, "mock-model", 1.0)
    assert "worker-1" in workers

    with patch("app.registry.time.time", return_value=base + REPLACED_AFTER + 0.1):
        update_worker_status("worker-1c", "localhost", 8001, "ready", 0, "mock-model", 1.0)
    assert "worker-1" not in workers
    assert "worker-1b" in workers  # Only 0.2s old, still live
    assert "worker-1c" in workers


def test_offline_registration_does_not_evict_silent_worker():
    base = 1_000_000.0
    with patch("app.registry.time.time", return_value=base):
        update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 10.0)
    with patch("app.registry.time.time", return_value=base + REPLACED_AFTER + 2.0):
        update_worker_status("worker-1b", "localhost", 8001, "OFFLINE", 0, "mock-model", 1.0)
    assert "worker-1" in workers
    assert "worker-1b" in workers


@pytest.mark.xfail(strict=True, reason="B-07: host comparison in registry.py is case-sensitive")
def test_restarted_worker_replaces_case_variant_host():
    base = 1_000_000.0
    with patch("app.registry.time.time", return_value=base):
        update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 10.0)
    with patch("app.registry.time.time", return_value=base + REPLACED_AFTER + 1.0):
        update_worker_status("worker-1b", "LOCALHOST", 8001, "ready", 0, "mock-model", 1.0)
    assert "worker-1" not in workers


def test_degraded_or_offline_worker_recovers_on_ready_heartbeat():
    update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 10.0)
    acquire_worker("worker-1")
    mark_worker_degraded("worker-1")
    assert get_least_busy_worker() is None

    update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 15.0)
    assert get_least_busy_worker() == "worker-1"
    assert workers["worker-1"]["inflight"] == 1


def test_updating_existing_worker_succeeds_at_max_capacity():
    for i in range(MAX_WORKERS):
        update_worker_status(f"w-{i}", "localhost", 2000 + i, "ready", 0, "mock", 1.0)
    update_worker_status("w-0", "localhost", 2000, "ready", 3, "mock", 99.0)
    assert workers["w-0"]["uptime"] == 99.0
    with pytest.raises(RegistryFullError):
        update_worker_status("w-new", "localhost", 9999, "ready", 0, "mock", 1.0)


def test_prune_stale_workers_return_value_and_dead_boundary():
    base = 1_000_000.0
    with patch("app.registry.time.time", return_value=base):
        update_worker_status("worker-1", "localhost", 8001, "ready", 0, "mock-model", 10.0)
    with patch("app.registry.time.time", return_value=base + HEARTBEAT_TIMEOUT + 1.0):
        assert prune_stale_workers() == ["worker-1"]
        assert prune_stale_workers() == []
        assert workers["worker-1"]["status"] == "OFFLINE"
    with patch("app.registry.time.time", return_value=base + HEARTBEAT_TIMEOUT + 59.0):
        prune_stale_workers()
        assert "worker-1" in workers
    with patch("app.registry.time.time", return_value=base + HEARTBEAT_TIMEOUT + 61.0):
        prune_stale_workers()
        assert "worker-1" not in workers


def test_snapshot_counts_busy_draining_degraded_and_preserves_backing_status():
    update_worker_status("w-ready", "localhost", 8001, "ready", 0, "m", 1.0)
    update_worker_status("w-busy", "localhost", 8002, "busy", 1, "m", 1.0)
    update_worker_status("w-drain", "localhost", 8003, "draining", 1, "m", 1.0)
    update_worker_status("w-deg", "localhost", 8004, "ready", 0, "m", 1.0)
    mark_worker_degraded("w-deg")
    update_worker_status("w-off", "localhost", 8005, "OFFLINE", 0, "m", 1.0)
    update_worker_status("w-stale", "localhost", 8006, "ready", 0, "m", 1.0)
    workers["w-stale"]["last_heartbeat"] = time.time() - (HEARTBEAT_TIMEOUT + 5.0)

    snap = get_workers_snapshot()
    assert (snap["alive"], snap["total"]) == (4, 6)
    assert snap["workers"]["w-stale"]["status"] == "OFFLINE"
    assert workers["w-stale"]["status"] == "ready"


def test_acquire_release_and_mark_unknown_workers_and_floor_zero():
    acquire_worker("missing")
    release_worker("missing")
    mark_worker_offline("missing")
    mark_worker_degraded("missing")

    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 1.0)
    release_worker("w1")
    release_worker("w1")
    assert workers["w1"]["inflight"] == 0


def test_metrics_zero_successes_and_excludes_failed_latency():
    assert get_metrics()["avg_latency_ms"] == 0
    record_metrics(success=False, latency_ms=9999.0)
    assert get_metrics()["avg_latency_ms"] == 0
    record_metrics(success=True, latency_ms=100.0)
    record_metrics(success=True, latency_ms=200.0)
    record_metrics(success=False, latency_ms=5000.0)
    m = get_metrics()
    assert m["total_requests"] == 4
    assert m["successful_requests"] == 2
    assert m["failed_requests"] == 2
    assert m["avg_latency_ms"] == pytest.approx(150.0)


@pytest.mark.xfail(strict=True, reason="B-06: get_metrics active_requests drops inflight when worker becomes degraded")
def test_metrics_active_requests_includes_inflight_degraded_worker():
    update_worker_status("w1", "localhost", 8001, "ready", 0, "m", 1.0)
    acquire_worker("w1")
    mark_worker_degraded("w1")
    assert get_metrics()["active_requests"] == 1
