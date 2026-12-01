"""Tests for the report-usage ledger: adopted / pending / voided sample counts.

Covers the task's rules:
- only claimed dispatches that pass the original sample + gradient checks count;
- each dispatch counts at most once (including retransmissions and concurrency);
- accepted reports start 待提交 and move to 已采用 at whole-batch commit, also
  when the batch was reassigned mid-flight;
- valid reports of superseded (作废) dispatches are still rejected with the
  original 409 but their samples are booked 作废 per worker;
- a 30s post-commit verification window accepts cross-batch late reports;
  after it closes the per-dispatch records are purged and totals remain.
"""

import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import usage as usage_mod
from app.coordinator import (
    Run,
    close_verification_window,
    resize_workers,
    submit_report,
)
from app.main import app
from app.dataset import DATASET
from app.model import slice_gradient


@pytest.fixture()
def client():
    return TestClient(app)


def _new_run(client, workers=3, lr=0.5):
    r = client.post("/runs", json={"num_workers": workers, "learning_rate": lr})
    assert r.status_code == 201
    return r.json()["run_id"]


def _leases(client, run_id, worker_id):
    r = client.post(f"/runs/{run_id}/assign", json={"worker_id": worker_id})
    assert r.status_code == 200
    return r.json()["assignments"]


def _gradient_for(indices, weights):
    return slice_gradient(
        np.asarray(weights, dtype=np.float64),
        DATASET[indices, :4],
        DATASET[indices, 4],
    )


def _payload(lease, weights=None, *, worker=None, attempt=None, gradient=None):
    w = np.asarray(lease["weights"] if weights is None else weights, dtype=np.float64)
    idx = lease["sample_indices"]
    g = gradient if gradient is not None else _gradient_for(idx, w)
    return {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": worker or lease["worker_id"],
        "attempt": lease["attempt"] if attempt is None else attempt,
        "sample_indices": idx,
        "sample_count": len(idx),
        "gradient": [float(v) for v in g],
    }


def _usage(client, run_id, path="report-usage"):
    r = client.get(f"/runs/{run_id}/{path}")
    assert r.status_code == 200
    return r.json()


def _worker_row(usage, worker_id):
    return next(w for w in usage["workers"] if w["worker_id"] == worker_id)


def _capture_batch0(client, run_id, workers=("worker-0", "worker-1", "worker-2")):
    return {
        lease["shard_id"]: lease
        for w in workers
        for lease in _leases(client, run_id, w)
    }


# ---------------------------------------------------------------------------
# Endpoint shape and basic pending/adopted flow
# ---------------------------------------------------------------------------

def test_usage_endpoint_reports_all_active_workers_with_zeros(client):
    run_id = _new_run(client, workers=3)
    usage = _usage(client, run_id)
    assert usage["run_id"] == run_id
    assert usage["current_batch"] == 0
    assert [w["worker_id"] for w in usage["workers"]] == [
        "worker-0",
        "worker-1",
        "worker-2",
    ]
    for w in usage["workers"]:
        assert w["adopted_samples"] == 0
        assert w["pending_samples"] == 0
        assert w["voided_samples"] == 0
        assert w["adopted"] == 0 and w["pending"] == 0 and w["voided"] == 0
    assert usage["totals"] == {
        "adopted_samples": 0,
        "pending_samples": 0,
        "voided_samples": 0,
        "counted_samples": 0,
    }
    assert usage["verification_windows"] == []
    assert usage["window_seconds"] == 30.0
    # Aliases and 404 behaviour.
    assert client.get(f"/runs/{run_id}/usage").status_code == 200
    assert client.get(f"/runs/{run_id}/report_usage").status_code == 200
    assert client.get("/runs/does-not-exist/report-usage").status_code == 404


def test_valid_report_books_pending_samples_for_its_worker(client):
    run_id = _new_run(client, workers=3)
    leases = _capture_batch0(client, run_id)
    # b0-s0 is worker-0's 1-sample slice.
    resp = client.post(
        f"/runs/{run_id}/report", json=_payload(leases["b0-s0"], [0.0] * 5)
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["usage_event"]["category"] == "pending"
    assert body["usage_event"]["samples"] == 1
    assert body["usage_totals"]["pending"] == 1

    usage = _usage(client, run_id)
    w0 = _worker_row(usage, "worker-0")
    assert w0["pending_samples"] == 1
    assert w0["pending_dispatches"] == 1
    assert w0["adopted_samples"] == 0
    assert w0["voided_samples"] == 0
    assert _worker_row(usage, "worker-1")["pending_samples"] == 0
    assert usage["totals"]["pending_samples"] == 1
    # Batch 0 is still open: no verification window yet.
    b0 = next(b for b in usage["batches"] if b["batch_id"] == 0)
    assert b0["state"] == "open"
    assert b0["dispatch_records"] == 3


def test_pending_moves_to_adopted_when_batch_commits(client):
    run_id = _new_run(client, workers=3)
    leases = _capture_batch0(client, run_id)
    for shard_id in ("b0-s0", "b0-s1", "b0-s2"):
        resp = client.post(
            f"/runs/{run_id}/report",
            json=_payload(leases[shard_id], [0.0] * 5),
        )
        assert resp.status_code == 200, resp.text
    state = client.get(f"/runs/{run_id}").json()
    assert state["committed_samples"] == 4
    usage = _usage(client, run_id)
    # Initial 3-worker dispatch: one shard per worker; sample counts 1/2/1.
    assert _worker_row(usage, "worker-0")["adopted_samples"] == 1
    assert _worker_row(usage, "worker-1")["adopted_samples"] == 2
    assert _worker_row(usage, "worker-2")["adopted_samples"] == 1
    for w in usage["workers"]:
        assert w["pending_samples"] == 0
    assert usage["totals"]["adopted_samples"] == 4
    # The commit opened the 30s verification window with all three records.
    win = next(w for w in usage["verification_windows"] if w["batch_id"] == 0)
    assert win["dispatch_records"] == 3
    b0 = next(b for b in usage["batches"] if b["batch_id"] == 0)
    assert b0["state"] == "verifying"
    assert b0["by_worker"]["worker-1"]["adopted_samples"] == 2


def test_full_run_adopts_all_30_samples_once(client):
    run_id = _new_run(client, workers=3)
    done = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert done["finished"] is True
    assert done["verification"]["ok"] is True
    usage = _usage(client, run_id)
    assert usage["totals"]["adopted_samples"] == 30
    assert usage["totals"]["pending_samples"] == 0
    assert usage["totals"]["voided_samples"] == 0
    assert sum(w["adopted_samples"] for w in usage["workers"]) == 30


# ---------------------------------------------------------------------------
# Reassignment / voided reports (the operator's core question)
# ---------------------------------------------------------------------------

def _setup_resize_void_scenario(client, run_id):
    """Report b0-s0 by worker-0, shrink 3->1, return captured old payloads.

    Returns (old_b0s1_payload worker-1/2 samples, old_b0s2_payload worker-2/1).
    """
    leases = _capture_batch0(client, run_id)
    assert client.post(
        f"/runs/{run_id}/report", json=_payload(leases["b0-s0"], [0.0] * 5)
    ).status_code == 200
    resized = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1}).json()
    assert resized["removed_workers"] == ["worker-1", "worker-2"]
    for s in resized["shards"]:
        if s["status"] == "assigned":
            assert s["worker_id"] == "worker-0"
            assert s["attempt"] == 2
    p_s1 = _payload(leases["b0-s1"], [0.0] * 5)  # worker-1, 2 samples, a1
    p_s2 = _payload(leases["b0-s2"], [0.0] * 5)  # worker-2, 1 sample, a1
    return p_s1, p_s2


def test_resize_valid_late_reports_are_booked_voided_per_worker(client):
    run_id = _new_run(client, workers=3)
    p_s1, p_s2 = _setup_resize_void_scenario(client, run_id)

    r1 = client.post(f"/runs/{run_id}/report", json=p_s1)
    assert r1.status_code == 409
    detail = r1.json()["detail"]
    assert detail["reason"] == "stale_report"
    assert detail["usage"]["recorded_now"] is True
    assert detail["usage"]["category"] == "voided"
    assert detail["usage"]["samples"] == 2
    assert detail["usage"]["worker_id"] == "worker-1"

    r2 = client.post(f"/runs/{run_id}/report", json=p_s2)
    assert r2.status_code == 409
    assert r2.json()["detail"]["usage"]["samples"] == 1
    assert r2.json()["detail"]["usage"]["worker_id"] == "worker-2"

    usage = _usage(client, run_id)
    assert _worker_row(usage, "worker-1")["voided_samples"] == 2
    assert _worker_row(usage, "worker-1")["voided_dispatches"] == 1
    assert _worker_row(usage, "worker-2")["voided_samples"] == 1
    # worker-0's b0-s0 report is still pending (batch not committed yet).
    assert _worker_row(usage, "worker-0")["pending_samples"] == 1
    assert usage["totals"]["voided_samples"] == 3
    assert usage["totals"]["pending_samples"] == 1


def test_invalid_old_dispatch_report_is_rejected_and_not_counted(client):
    run_id = _new_run(client, workers=3)
    p_s1, _ = _setup_resize_void_scenario(client, run_id)
    # Zero gradient is not the real b0-s1 gradient at zero weights.
    bad = dict(p_s1, gradient=[0.0] * 5)
    r = client.post(f"/runs/{run_id}/report", json=bad)
    assert r.status_code == 409
    info = r.json()["detail"]["usage"]
    assert info["matched_dispatch"] is True
    assert info["verified"] is False
    assert info["validation_error"] == "gradient_mismatch"
    assert info["recorded_now"] is False

    usage = _usage(client, run_id)
    assert _worker_row(usage, "worker-1")["voided_samples"] == 0

    # The same dispatch's valid report afterwards IS counted.
    ok = client.post(f"/runs/{run_id}/report", json=p_s1)
    assert ok.status_code == 409
    assert ok.json()["detail"]["usage"]["recorded_now"] is True
    usage = _usage(client, run_id)
    assert _worker_row(usage, "worker-1")["voided_samples"] == 2


def test_voided_report_retransmit_counts_dispatch_once(client):
    run_id = _new_run(client, workers=3)
    p_s1, _ = _setup_resize_void_scenario(client, run_id)
    for _ in range(3):
        r = client.post(f"/runs/{run_id}/report", json=p_s1)
        assert r.status_code == 409
    first = client.post(f"/runs/{run_id}/report", json=p_s1).json()["detail"]["usage"]
    assert first["already_counted"] is True
    usage = _usage(client, run_id)
    w1 = _worker_row(usage, "worker-1")
    assert w1["voided_samples"] == 2
    assert w1["voided_dispatches"] == 1
    # Batch 0 still open: all five dispatch generations are retained
    # (b0-s0 a1; b0-s1 a1+a2; b0-s2 a1+a2).
    batch0 = next(b for b in usage["batches"] if b["batch_id"] == 0)
    assert batch0["dispatch_records"] == 5


def test_accepted_report_retransmit_does_not_double_pending(client):
    run_id = _new_run(client, workers=2)
    leases = _leases(client, run_id, "worker-0")
    lease = leases[0]  # b0-s0, worker-0, attempt 1
    payload = _payload(lease)
    assert client.post(f"/runs/{run_id}/report", json=payload).status_code == 200
    # Retransmit the identical accepted report -> duplicate 409, no extra count.
    dup = client.post(f"/runs/{run_id}/report", json=payload)
    assert dup.status_code == 409
    usage = _usage(client, run_id)
    assert _worker_row(usage, "worker-0")["pending_samples"] == len(
        lease["sample_indices"]
    )
    assert _worker_row(usage, "worker-0")["pending_dispatches"] == 1


def test_voided_accounting_does_not_change_training_or_reference(client):
    run_id = _new_run(client, workers=3)
    p_s1, p_s2 = _setup_resize_void_scenario(client, run_id)
    client.post(f"/runs/{run_id}/report", json=p_s1)
    client.post(f"/runs/{run_id}/report", json=p_s2)
    # Worker-0 finishes batch 0 on its re-leased slices, then the whole run.
    for lease in _leases(client, run_id, "worker-0"):
        weights = client.get(f"/runs/{run_id}").json()["weights"]
        assert client.post(
            f"/runs/{run_id}/report", json=_payload(lease, weights)
        ).status_code == 200
    done = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert done["finished"] is True
    assert done["committed_samples"] == 30
    assert done["verification"]["ok"] is True
    usage = _usage(client, run_id)
    assert usage["totals"]["adopted_samples"] == 30
    assert usage["totals"]["voided_samples"] == 3
    assert _worker_row(usage, "worker-1")["voided_samples"] == 2
    assert _worker_row(usage, "worker-2")["voided_samples"] == 1


# ---------------------------------------------------------------------------
# Cross-batch late reports and the 30s verification window
# ---------------------------------------------------------------------------

def _commit_batch0_after_resize(client, run_id):
    """Resize scenario but leave worker-2's old b0-s2 report for after commit.

    Returns the valid old-batch-0 payload for worker-2's superseded dispatch.
    """
    leases = _capture_batch0(client, run_id)
    assert client.post(
        f"/runs/{run_id}/report", json=_payload(leases["b0-s0"], [0.0] * 5)
    ).status_code == 200
    assert client.post(
        f"/runs/{run_id}/workers", json={"num_workers": 1}
    ).status_code == 200
    p_s2_old = _payload(leases["b0-s2"], [0.0] * 5)  # worker-2, b0-s2 a1
    for lease in _leases(client, run_id, "worker-0"):
        weights = client.get(f"/runs/{run_id}").json()["weights"]
        r = client.post(f"/runs/{run_id}/report", json=_payload(lease, weights))
        assert r.status_code == 200
    assert client.get(f"/runs/{run_id}").json()["committed_samples"] == 4
    return p_s2_old


def test_cross_batch_late_report_inside_window_is_voided(client):
    run_id = _new_run(client, workers=3)
    p_s2_old = _commit_batch0_after_resize(client, run_id)
    state = client.get(f"/runs/{run_id}").json()
    assert state["current_batch"] == 1  # run already advanced to batch 1

    r = client.post(f"/runs/{run_id}/report", json=p_s2_old)
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["reason"] == "stale_report"
    assert detail["batch_id"] == 0
    assert detail["current_batch"] == 1
    assert detail["verification_window_open"] is True
    assert detail["usage"]["recorded_now"] is True
    assert detail["usage"]["samples"] == 1
    assert detail["usage"]["worker_id"] == "worker-2"

    # Retransmit across batches: still rejected, counted once.
    r2 = client.post(f"/runs/{run_id}/report", json=p_s2_old)
    assert r2.status_code == 409
    assert r2.json()["detail"]["usage"]["already_counted"] is True

    usage = _usage(client, run_id)
    assert _worker_row(usage, "worker-2")["voided_samples"] == 1
    assert _worker_row(usage, "worker-0")["adopted_samples"] == 4
    win = next(w for w in usage["verification_windows"] if w["batch_id"] == 0)
    assert win["dispatch_records"] == 5  # 3 original + 2 re-dispatched


def test_verification_window_does_not_block_resize_and_commit(client):
    run_id = _new_run(client, workers=3)
    p_s2_old = _commit_batch0_after_resize(client, run_id)
    # Verify the voided cross-batch report while the window is open.
    assert client.post(f"/runs/{run_id}/report", json=p_s2_old).status_code == 409
    # The same job can still be reassigned and submit valid gradients.
    r = client.post(f"/runs/{run_id}/workers", json={"num_workers": 2})
    assert r.status_code == 200
    done = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert done["finished"] is True
    assert done["verification"]["ok"] is True
    usage = _usage(client, run_id)
    assert usage["totals"]["adopted_samples"] == 30
    assert usage["totals"]["voided_samples"] == 1


def test_window_close_purges_records_but_keeps_totals_and_rejects_late(
    client, monkeypatch
):
    monkeypatch.setattr(usage_mod, "VERIFY_WINDOW_SECONDS", 0.2)
    run_id = _new_run(client, workers=3)
    leases = _capture_batch0(client, run_id)
    # Commit batch 0 with the original 3-worker leases.
    for shard_id in ("b0-s0", "b0-s1", "b0-s2"):
        assert client.post(
            f"/runs/{run_id}/report",
            json=_payload(leases[shard_id], [0.0] * 5),
        ).status_code == 200

    usage = _usage(client, run_id)
    b0 = next(b for b in usage["batches"] if b["batch_id"] == 0)
    assert b0["state"] == "verifying"
    assert b0["dispatch_records"] == 3

    # Wait for the timer to close the window and purge per-dispatch records.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        usage = _usage(client, run_id)
        b0 = next(b for b in usage["batches"] if b["batch_id"] == 0)
        if b0["state"] == "closed" and b0["dispatch_records"] == 0:
            break
        time.sleep(0.05)
    assert b0["state"] == "closed"
    assert b0["dispatch_records"] == 0
    assert usage["verification_windows"] == []
    # Aggregate totals survive the purge (both batch-level and worker-level).
    assert b0["by_worker"]["worker-0"]["adopted_samples"] == 1
    assert b0["by_worker"]["worker-1"]["adopted_samples"] == 2
    assert b0["by_worker"]["worker-2"]["adopted_samples"] == 1
    usage = _usage(client, run_id)
    assert _worker_row(usage, "worker-1")["adopted_samples"] == 2

    # A new cross-batch report after closure is rejected from verification and
    # does not add any count.
    late = _payload(leases["b0-s2"], [0.0] * 5)
    r = client.post(f"/runs/{run_id}/report", json=late)
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["reason"] == "stale_batch"
    assert detail["verification_window"] == "closed"
    usage = _usage(client, run_id)
    assert usage["totals"]["adopted_samples"] == 4
    assert usage["totals"]["voided_samples"] == 0


def test_close_window_is_idempotent_and_waits_for_lock_holder():
    run = Run(run_id="close-lock", num_workers=3, verify_window_seconds=30.0)
    run.prepare_batch(0)
    run.usage.commit_batch(0)
    assert run.usage.batch(0).window_open is True
    records = len(run.usage.batch(0).dispatches)
    assert records == 3

    # While another critical section holds the run lock, close waits; the
    # started verification/critical section completes first.
    run.lock.acquire()
    outcome: dict = {}

    def closer():
        outcome["result"] = close_verification_window(run, 0)

    t = threading.Thread(target=closer)
    t.start()
    time.sleep(0.1)
    assert len(run.usage.batch(0).dispatches) == 3  # not purged yet
    run.lock.release()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert outcome["result"]["cleared_records"] == 3
    assert run.usage.batch(0).dispatches == {}
    # Calling again is a no-op.
    again = close_verification_window(run, 0)
    assert again["cleared_records"] == 0


# ---------------------------------------------------------------------------
# Concurrency: the same voided dispatch reported in parallel counts once
# ---------------------------------------------------------------------------

def test_concurrent_void_reports_count_dispatch_once():
    from fastapi import HTTPException as HttpError

    run = Run(run_id="conc-void", num_workers=3)
    run.prepare_batch(0)
    # worker-1 owns b0-s1 (samples [1,2], attempt 1); resize fences that lease.
    resize_workers(run, 1)
    dispatch = run.usage.get_dispatch(0, "b0-s1", "worker-1", 1)
    assert dispatch is not None and dispatch.state == "superseded"

    idx = [1, 2]
    payload = {
        "batch_id": 0,
        "shard_id": "b0-s1",
        "worker_id": "worker-1",
        "attempt": 1,
        "sample_indices": idx,
        "sample_count": 2,
        "gradient": [
            float(v)
            for v in slice_gradient(
                run.weights.copy(), DATASET[idx, :4], DATASET[idx, 4]
            )
        ],
    }
    errors = []

    def report():
        try:
            submit_report(run, payload)
        except HttpError as exc:
            assert exc.status_code == 409
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=report) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    usage = run.usage.snapshot(["worker-0"])
    w1 = next(w for w in usage["workers"] if w["worker_id"] == "worker-1")
    assert w1["voided_samples"] == 2
    assert w1["voided_dispatches"] == 1
    assert dispatch.report_arrivals == 8
    assert dispatch.counted_category == "voided"
