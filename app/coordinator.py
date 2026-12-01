"""Elastic batch coordinator for a linear classifier.

A run walks the fixed global batch sequence.  Every batch is split into
contiguous record slices.  Each slice is dispatched as one task to one of up to
three simulated workers.  A worker's report carries its slice gradient and the
``attempt`` (dispatch generation) it belongs to.  The coordinator commits a
batch only once every slice has an accepted report and none of them is
deliberately held back; weight and sample-progress updates are applied together
in that single commit step.  Reports from an attempt that has since been
re-dispatched (because workers were resized mid-batch, or because a slice was
withheld) are rejected as stale and never touch training weights.

Independently of the training path, the report-usage ledger
(``app/usage.py``) accounts the samples behind every claimed dispatch: validated
accepted reports are 待提交 until their batch commits and then 已采用; a valid
report answering a superseded (改派/作废) dispatch is still rejected with 409
but its samples are booked 作废 for the worker once.  After a batch commits its
dispatch records survive a 30s verification window for cross-batch late
reports, then are purged leaving only totals.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from fastapi import HTTPException

from . import dataset
from .model import (
    combine_slice_gradients,
    initial_weights,
    slice_gradient,
    WEIGHT_LEN,
)
from .usage import (
    CATEGORY_VOIDED,
    DISPATCH_SUPERSEDED,
    BatchUsage,
    UsageLedger,
)

MAX_WORKERS = 3
LEARNING_RATE = 0.5


@dataclass
class Shard:
    shard_id: str
    index: int
    start: int
    end: int
    status: str = "pending"  # pending | assigned | reported | committed
    worker_id: Optional[str] = None
    attempt: int = 0
    report: Optional[dict] = None
    held: bool = False

    @property
    def sample_indices(self) -> List[int]:
        return list(range(self.start, self.end))

    def public(self) -> dict:
        return {
            "shard_id": self.shard_id,
            "sample_indices": self.sample_indices,
            "status": self.status,
            "worker_id": self.worker_id,
            "attempt": self.attempt,
            "held": self.held,
        }


@dataclass
class Run:
    run_id: str
    num_workers: int
    learning_rate: float = LEARNING_RATE
    weights: np.ndarray = field(default_factory=initial_weights)
    batch_index: int = 0
    committed_samples: int = 0
    shards: List[Shard] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)
    accepted_reports: int = 0
    stale_reports: int = 0
    duplicate_reports: int = 0
    held_reports: int = 0
    finished: bool = False
    verification: Optional[dict] = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    #: Length of the post-commit window that accepts cross-batch old reports.
    verify_window_seconds: Optional[float] = None
    #: Per-worker adopted / pending / voided sample accounting.
    usage: UsageLedger = field(default_factory=UsageLedger)
    #: Background timers that close per-batch verification windows.
    window_timers: List[threading.Timer] = field(
        default_factory=list, repr=False
    )

    def __post_init__(self) -> None:
        if self.verify_window_seconds is None:
            # Looked up at construction time so tests can monkeypatch
            # ``app.usage.VERIFY_WINDOW_SECONDS`` before creating a run.
            from . import usage as _usage

            self.verify_window_seconds = _usage.VERIFY_WINDOW_SECONDS

    # ----- derived helpers -------------------------------------------------
    def active_workers(self) -> List[str]:
        return [f"worker-{i}" for i in range(self.num_workers)]

    def current_batch(self):
        if self.batch_index >= len(dataset.BATCH_BOUNDARIES):
            return None
        return dataset.batch_range(self.batch_index)

    def shard(self, shard_id: str) -> Shard:
        for s in self.shards:
            if s.shard_id == shard_id:
                return s
        raise HTTPException(status_code=404, detail=f"unknown shard {shard_id!r}")

    def prepare_batch(self, batch_index: int) -> None:
        start, _ = dataset.BATCH_BOUNDARIES[batch_index]
        self.batch_index = batch_index
        self.shards = []
        # Open the batch's usage record with the weights its gradients use.
        self.usage.begin_batch(
            batch_index,
            weights_before=[float(v) for v in self.weights],
            window_seconds=float(self.verify_window_seconds or 30.0),
        )
        for k, (a, b) in enumerate(dataset.BATCH_SHARDS[batch_index]):
            self.shards.append(
                Shard(
                    shard_id=f"b{batch_index}-s{k}",
                    index=k,
                    start=start + a,
                    end=start + b,
                )
            )
        self._dispatch_pending()

    def _dispatch_pending(self) -> None:
        """Assign every pending slice once, to the least-loaded active worker."""
        workers = self.active_workers()
        load = {w: 0 for w in workers}
        for s in self.shards:
            if s.status == "assigned":
                load[s.worker_id] += 1
        for s in self.shards:
            if s.status != "pending":
                continue
            worker = min(workers, key=lambda w: (load[w], w))
            load[worker] += 1
            s.worker_id = worker
            s.attempt += 1
            s.status = "assigned"
            # Record this lease generation as a dispatch (派工); the ledger
            # fences the previous generation of the same slice as superseded.
            self.usage.register_dispatch(
                self.batch_index,
                shard_id=s.shard_id,
                worker_id=worker,
                attempt=s.attempt,
                start=s.start,
                end=s.end,
            )

    def batch_complete(self) -> bool:
        return all(s.status in ("reported", "committed") for s in self.shards)

    def held_shards(self) -> List[Shard]:
        return [s for s in self.shards if s.held]

    def public_state(self) -> dict:
        batch = self.current_batch()
        return {
            "run_id": self.run_id,
            "num_workers": self.num_workers,
            "active_workers": self.active_workers(),
            "finished": self.finished,
            "weights": [float(v) for v in self.weights],
            "committed_samples": self.committed_samples,
            "total_samples": dataset.N_SAMPLES,
            "current_batch": None if batch is None else self.batch_index,
            "current_batch_range": None if batch is None else list(batch),
            "shards": [s.public() for s in self.shards],
            "held_shards": [s.shard_id for s in self.held_shards()],
            "history": [
                {
                    "batch_id": h["batch_id"],
                    "sample_indices": h["sample_indices"],
                    "committed_samples": h["committed_samples"],
                    "weights": h["weights_after"],
                }
                for h in self.history
            ],
            "counters": {
                "accepted_reports": self.accepted_reports,
                "stale_reports": self.stale_reports,
                "duplicate_reports": self.duplicate_reports,
                "held_reports": self.held_reports,
            },
            "verification": self.verification,
        }


# --------------------------------------------------------------------------
# Coordinator operations.  All mutate the Run while holding run.lock.
# --------------------------------------------------------------------------


def _maybe_commit(run: Run) -> Optional[dict]:
    """Atomically commit the current batch if complete and nothing is held."""
    if not run.shards or not run.batch_complete() or run.held_shards():
        return None
    if any(s.status != "reported" for s in run.shards):
        return None

    gradients = [s.report["gradient"] for s in run.shards]
    counts = [len(s.sample_indices) for s in run.shards]
    combined = combine_slice_gradients(gradients, counts)

    weights_before = run.weights.copy()
    weights_after = weights_before - run.learning_rate * combined
    committed_samples = run.committed_samples + sum(counts)
    sample_indices = [i for s in run.shards for i in s.sample_indices]
    batch_id = run.batch_index

    # Single atomic step: weights, per-slice status, sample progress, history.
    run.weights = weights_after
    run.committed_samples = committed_samples
    for s in run.shards:
        s.status = "committed"
    run.history.append(
        {
            "batch_id": batch_id,
            "sample_indices": sample_indices,
            "committed_samples": committed_samples,
            "weights_before": [float(v) for v in weights_before],
            "weights_after": [float(v) for v in weights_after],
        }
    )

    # All accepted reports of this batch were booked as 待提交; the atomic
    # batch commit turns them into 已采用 for their reporting workers.
    run.usage.commit_batch(batch_id)
    _schedule_window_close(run, batch_id)

    if run.batch_index + 1 < len(dataset.BATCH_BOUNDARIES):
        run.prepare_batch(run.batch_index + 1)
    else:
        run.finished = True
    return run.history[-1]


def _schedule_window_close(run: Run, batch_id: int) -> None:
    """Close the batch's verification window after the configured delay.

    The timer callback takes ``run.lock``; report handling holds that same lock
    for its whole verification, so a verification that has already started is
    allowed to finish before the per-dispatch records are purged.
    """
    delay = float(run.verify_window_seconds if run.verify_window_seconds is not None else 30.0)
    timer = threading.Timer(delay, _close_window_timer, args=(run, batch_id))
    timer.daemon = True
    run.window_timers.append(timer)
    timer.start()


def _close_window_timer(run: Run, batch_id: int) -> None:
    try:
        close_verification_window(run, batch_id)
    except Exception:  # pragma: no cover - a timer thread must not die loudly
        pass


def close_verification_window(run: Run, batch_id: int) -> dict:
    """Close one batch's 30s verification window and drop its dispatch records.

    The per-worker / per-batch totals in the usage ledger are retained.
    """
    with run.lock:
        return run.usage.close_window(batch_id)


def _validate_report(run: Run, shard: Shard, worker_id: str, attempt: int) -> None:
    if shard.status in ("committed",):
        run.duplicate_reports += 1
        raise HTTPException(status_code=409, detail="slice already committed")
    if shard.status == "reported":
        run.duplicate_reports += 1
        raise HTTPException(status_code=409, detail="duplicate report for slice")
    if shard.worker_id != worker_id or shard.attempt != attempt:
        run.stale_reports += 1
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "stale_report",
                "expected_worker": shard.worker_id,
                "expected_attempt": shard.attempt,
                "received_worker": worker_id,
                "received_attempt": attempt,
            },
        )


def _verify_dispatch_payload(
    batch: BatchUsage, dispatch, payload: dict
) -> Optional[str]:
    """Run the original sample + gradient checks for a retained dispatch.

    Returns ``None`` when the report is a valid answer to that dispatch, or a
    short machine-readable reason otherwise.  The gradient is checked against
    the weights the batch was running with (``weights_before``), which is what
    the dispatch's worker used.
    """
    expected_indices = dispatch.sample_indices()
    if int(payload.get("sample_count", -1)) != dispatch.sample_count:
        return "sample_count_mismatch"
    if list(payload.get("sample_indices", [])) != expected_indices:
        return "sample_indices_mismatch"
    gradient = np.asarray(payload.get("gradient"), dtype=np.float64)
    if gradient.shape != (WEIGHT_LEN,) or not np.all(np.isfinite(gradient)):
        return "malformed_gradient"
    features = dataset.FEATURES[expected_indices]
    labels = dataset.LABELS[expected_indices]
    expected = slice_gradient(
        np.asarray(batch.weights_before, dtype=np.float64), features, labels
    )
    if not np.allclose(gradient, expected, rtol=1e-12, atol=1e-12):
        return "gradient_mismatch"
    return None


def _account_old_dispatch_report(run: Run, payload: dict) -> Optional[dict]:
    """Account a report that failed the live lease protocol.

    If the payload exactly matches a dispatch the worker actually claimed
    (same batch/shard/worker/attempt) and it passes the original sample and
    gradient checks, a report answering a superseded (voided) dispatch is
    booked as ``voided`` samples for that worker -- once per dispatch.

    The caller is responsible for still rejecting the report through the
    original ``/report`` contract.  This helper never raises.
    """
    try:
        batch_id = int(payload["batch_id"])
        shard_id = str(payload["shard_id"])
        worker_id = str(payload["worker_id"])
        attempt = int(payload["attempt"])
    except (KeyError, TypeError, ValueError):
        return None

    batch = run.usage.batches.get(batch_id)
    if batch is None:
        return None
    dispatch = batch.find_dispatch(shard_id, worker_id, attempt)
    if dispatch is None:
        return None

    run.usage.note_arrival(dispatch)
    mismatch = _verify_dispatch_payload(batch, dispatch, payload)
    if mismatch is not None:
        return {
            "matched_dispatch": True,
            "verified": False,
            "validation_error": mismatch,
            "dispatch": dispatch.key,
            "batch_id": batch_id,
            "shard_id": shard_id,
            "worker_id": worker_id,
            "attempt": attempt,
            "samples": dispatch.sample_count,
            "recorded_now": False,
        }

    dispatch.valid_report_seen = True
    if dispatch.state != DISPATCH_SUPERSEDED:
        # A live / winning dispatch: its samples are already pending/adopted
        # (or this is a retransmission of them).  Never count it twice.
        return {
            "matched_dispatch": True,
            "verified": True,
            "dispatch": dispatch.key,
            "batch_id": batch_id,
            "shard_id": shard_id,
            "worker_id": worker_id,
            "attempt": attempt,
            "samples": dispatch.sample_count,
            "category": dispatch.counted_category or dispatch.state,
            "recorded_now": False,
            "already_counted": dispatch.counted_category is not None,
        }

    info = run.usage.count_voided(dispatch)
    info["matched_dispatch"] = True
    info["verified"] = True
    return info


def _attach_usage_detail(exc: HTTPException, usage_info: dict) -> None:
    """Add accounting info to a structured stale-report error detail."""
    if isinstance(exc.detail, dict):
        exc.detail["usage"] = usage_info


def _submit_cross_batch_report(run: Run, payload: dict, batch_id: int) -> dict:
    """Handle a report for a batch that is no longer the current batch.

    Cross-batch reports only enter verification while the committed batch's
    30s window is open and its per-dispatch records still exist.  Everything
    is still rejected with 409 (the original interface behaviour); a valid
    report for a retained superseded dispatch is additionally counted as
    voided usage.
    """
    run.stale_reports += 1
    batch = run.usage.batches.get(batch_id)
    window_open = batch is not None and batch.window_still_open()

    if not window_open:
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "stale_batch",
                "batch_id": batch_id,
                "current_batch": run.batch_index,
                "verification_window": "closed" if batch is not None else "unavailable",
            },
        )

    usage_info = _account_old_dispatch_report(run, payload)
    if usage_info is None:
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "stale_batch",
                "batch_id": batch_id,
                "current_batch": run.batch_index,
                "verification_window_open": True,
                "note": "no matching claimed dispatch record",
            },
        )

    reason = (
        "stale_report"
        if usage_info.get("category") == CATEGORY_VOIDED
        else "stale_batch"
    )
    raise HTTPException(
        status_code=409,
        detail={
            "reason": reason,
            "batch_id": batch_id,
            "current_batch": run.batch_index,
            "verification_window_open": True,
            "usage": usage_info,
        },
    )


def submit_report(run: Run, payload: dict) -> dict:
    with run.lock:
        batch_id = int(payload["batch_id"])
        shard_id = str(payload["shard_id"])
        worker_id = str(payload["worker_id"])
        attempt = int(payload["attempt"])
        if batch_id != run.batch_index:
            return _submit_cross_batch_report(run, payload, batch_id)
        shard = run.shard(shard_id)
        try:
            _validate_report(run, shard, worker_id, attempt)
        except HTTPException as exc:
            # The live lease protocol rejects this report (stale attempt,
            # duplicate, or already committed).  Before re-raising, check
            # whether it is a valid answer to a claimed earlier dispatch so
            # the wasted work is visible in the usage API as 作废 samples.
            usage_info = _account_old_dispatch_report(run, payload)
            if usage_info is not None:
                _attach_usage_detail(exc, usage_info)
            raise

        features = dataset.FEATURES[shard.sample_indices]
        labels = dataset.LABELS[shard.sample_indices]
        # Accept a worker-reported gradient only if it matches the slice the
        # coordinator assigned (guards against re-computed / misrouted work).
        expected = slice_gradient(run.weights, features, labels)
        gradient = np.asarray(payload["gradient"], dtype=np.float64)
        if gradient.shape != (WEIGHT_LEN,) or not np.all(np.isfinite(gradient)):
            raise HTTPException(status_code=422, detail="malformed gradient")
        if int(payload["sample_count"]) != len(shard.sample_indices):
            raise HTTPException(status_code=422, detail="sample_count mismatch")
        if list(payload["sample_indices"]) != shard.sample_indices:
            raise HTTPException(status_code=422, detail="sample_indices mismatch")
        if not np.allclose(
            gradient, expected, rtol=1e-12, atol=1e-12
        ):
            raise HTTPException(status_code=422, detail="gradient does not match slice")

        shard.report = {
            "gradient": [float(v) for v in gradient],
            "worker_id": shard.worker_id,
            "attempt": shard.attempt,
        }
        shard.status = "reported"
        run.accepted_reports += 1
        if shard.held:
            run.held_reports += 1

        # The report passed every check for the dispatch it was leased on:
        # book its samples as 待提交 (pending) until the batch commits.
        usage_event: Optional[dict] = None
        dispatch = run.usage.get_dispatch(
            run.batch_index, shard.shard_id, shard.worker_id, shard.attempt
        )
        if dispatch is not None:
            run.usage.note_arrival(dispatch, valid=True)
            if run.usage.count_pending(dispatch):
                usage_event = {
                    "category": "pending",
                    "recorded_now": True,
                    "dispatch": dispatch.key,
                    "worker_id": dispatch.worker_id,
                    "samples": dispatch.sample_count,
                }

        committed = _maybe_commit(run)
        return {
            "accepted": True,
            "shard": shard.public(),
            "held": shard.held,
            "committed": committed is not None,
            "committed_batch": None if committed is None else committed["batch_id"],
            "finished": run.finished,
            "weights": [float(v) for v in run.weights],
            "committed_samples": run.committed_samples,
            "usage_event": usage_event,
            "usage_totals": run.usage.totals(),
        }


def set_hold(run: Run, shard_id: str, held: bool) -> dict:
    with run.lock:
        shard = run.shard(shard_id)
        if shard.status == "committed":
            raise HTTPException(status_code=409, detail="slice already committed")
        if held:
            if shard.held:
                return {"shard": shard.public(), "committed": False}
            if run.held_shards():
                raise HTTPException(
                    status_code=409,
                    detail="only one slice may be held at a time",
                )
            shard.held = True
        else:
            shard.held = False
        committed = _maybe_commit(run)
        return {
            "shard": shard.public(),
            "committed": committed is not None,
            "committed_batch": None if committed is None else committed["batch_id"],
            "finished": run.finished,
            "weights": [float(v) for v in run.weights],
            "committed_samples": run.committed_samples,
        }


def resize_workers(run: Run, count: int) -> dict:
    with run.lock:
        if not 1 <= count <= MAX_WORKERS:
            raise HTTPException(
                status_code=422, detail=f"num_workers must be 1..{MAX_WORKERS}"
            )
        old = set(run.active_workers())
        run.num_workers = count
        kept = set(run.active_workers())
        # Any slice that has not reported yet is re-leased across the new
        # worker pool.  Old leases are fenced by an attempt bump, so a late
        # reply from a worker that is gone (or from a lease we replaced) is
        # rejected rather than counted.  We never wait for old workers.
        for s in run.shards:
            if s.status == "assigned":
                s.status = "pending"
                s.worker_id = None
        run._dispatch_pending()
        committed = _maybe_commit(run)
        return {
            "num_workers": run.num_workers,
            "active_workers": run.active_workers(),
            "removed_workers": sorted(old - kept),
            "shards": [s.public() for s in run.shards],
            "committed": committed is not None,
            "committed_batch": None if committed is None else committed["batch_id"],
            "finished": run.finished,
            "weights": [float(v) for v in run.weights],
            "committed_samples": run.committed_samples,
        }
