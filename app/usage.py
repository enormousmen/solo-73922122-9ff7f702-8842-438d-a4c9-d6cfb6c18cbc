"""Report-usage ledger: per-worker adopted / pending / voided sample counts.

The training drill re-dispatches slices when workers are resized mid-batch
(``attempt`` is bumped).  A worker that computed a slice for a lease that was
later superseded can still send a valid report; the coordinator keeps rejecting
that report through the original ``/report`` contract (409 stale), but the
operator needs to see the wasted computation.  This module is the accounting
side of that story:

* Every lease generation ("派工"/dispatch) is registered once, keyed by
  ``(batch_id, shard_id, worker_id, attempt)``.  A dispatch covers a fixed
  contiguous sample range; **each dispatch is counted at most once**.
* A report that passes the live lease check plus the original sample and
  gradient checks is accepted and its samples are first booked as
  ``pending`` (待提交) for the reporting worker.
* When the whole batch commits, every pending dispatch of that batch moves to
  ``adopted`` (已采用).  Reassignment inside the batch is handled exactly the
  same way for the winning (current) leases.
* A report that answers a superseded dispatch (a 作废派工) is still rejected by
  ``/report``; when its samples and gradient verify against the batch's
  original weights, its sample count is booked as ``voided`` (作废) for that
  worker, once.
* After a batch commits its per-dispatch records are retained for
  ``VERIFY_WINDOW_SECONDS`` (default 30s) so cross-batch late reports can be
  verified.  When the window closes the per-dispatch records are purged and
  only the aggregate totals (per worker / per batch) remain.  The window is a
  side ledger: the run keeps resizing and committing later batches while it is
  open.

All mutating methods are called with the owning ``Run.lock`` held (the
coordinator's operations are serialized by that RLock); the timer that closes a
window also takes that lock, so a verification that has already started runs to
completion before the records are cleared.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

#: Post-commit grace period for verifying old (cross-batch / late) reports.
#: Overridable via environment so tests and local demos can shrink it.
VERIFY_WINDOW_SECONDS = float(
    os.environ.get("REPORT_VERIFY_WINDOW_SECONDS", "30")
)

CATEGORY_ADOPTED = "adopted"
CATEGORY_PENDING = "pending"
CATEGORY_VOIDED = "voided"

#: Dispatch lifecycle states.
DISPATCH_ACTIVE = "active"        # current lease, no accepted report yet
DISPATCH_REPORTED = "reported"    # current lease's valid report accepted
DISPATCH_COMMITTED = "committed"  # its batch committed using this dispatch
DISPATCH_SUPERSEDED = "superseded"  # replaced by a re-dispatch (voided 派工)


def dispatch_key(batch_id: int, shard_id: str, worker_id: str, attempt: int) -> str:
    return f"b{batch_id}:{shard_id}:{worker_id}:a{attempt}"


@dataclass
class Dispatch:
    """One lease generation (one 派工) for one slice."""

    key: str
    batch_id: int
    shard_id: str
    worker_id: str
    attempt: int
    start: int
    end: int
    state: str = DISPATCH_ACTIVE
    #: Category this dispatch's samples were booked into, if any.  The
    #: per-dispatch-once guarantee is enforced through this field.
    counted_category: Optional[str] = None
    report_arrivals: int = 0
    valid_report_seen: bool = False
    first_report_monotonic: Optional[float] = None
    last_report_monotonic: Optional[float] = None

    @property
    def sample_count(self) -> int:
        return self.end - self.start

    def sample_indices(self) -> List[int]:
        return list(range(self.start, self.end))


@dataclass
class WorkerUsage:
    """Cumulative sample counts for one worker across the whole run."""

    worker_id: str
    adopted_samples: int = 0
    pending_samples: int = 0
    voided_samples: int = 0
    adopted_dispatches: int = 0
    pending_dispatches: int = 0
    voided_dispatches: int = 0


@dataclass
class BatchUsage:
    """Per-batch dispatch records and retained batch totals."""

    batch_id: int
    #: Weights the batch started with (the weights its gradients were computed
    #: against).  Retained so late reports can be re-validated after commit.
    weights_before: List[float]
    window_seconds: float
    dispatches: Dict[str, Dispatch] = field(default_factory=dict)
    #: Per-worker category totals for this batch; kept after dispatches purge.
    worker_totals: Dict[str, Dict[str, int]] = field(default_factory=dict)
    prepared_monotonic: float = field(default_factory=time.monotonic)
    committed: bool = False
    window_open: bool = False
    window_opened_monotonic: Optional[float] = None
    closed_monotonic: Optional[float] = None

    @property
    def deadline_monotonic(self) -> Optional[float]:
        if self.window_opened_monotonic is None:
            return None
        return self.window_opened_monotonic + self.window_seconds

    def remaining_seconds(self, now: Optional[float] = None) -> float:
        deadline = self.deadline_monotonic
        if deadline is None:
            return 0.0
        if now is None:
            now = time.monotonic()
        return max(0.0, deadline - now)

    def window_still_open(self, now: Optional[float] = None) -> bool:
        return (
            self.committed
            and self.window_open
            and self.remaining_seconds(now) > 0.0
        )

    def find_dispatch(
        self, shard_id: str, worker_id: str, attempt: int
    ) -> Optional[Dispatch]:
        return self.dispatches.get(
            dispatch_key(self.batch_id, shard_id, worker_id, attempt)
        )

    def total_dispatch_records(self) -> int:
        return len(self.dispatches)


class UsageLedger:
    """All report-usage accounting for one run."""

    def __init__(self) -> None:
        self.workers: Dict[str, WorkerUsage] = {}
        self.batches: Dict[int, BatchUsage] = {}

    # ----- worker / batch containers --------------------------------------
    def worker(self, worker_id: str) -> WorkerUsage:
        usage = self.workers.get(worker_id)
        if usage is None:
            usage = WorkerUsage(worker_id=worker_id)
            self.workers[worker_id] = usage
        return usage

    def begin_batch(
        self,
        batch_id: int,
        weights_before: List[float],
        window_seconds: float,
    ) -> BatchUsage:
        """Create (or reset) the per-batch record when a batch is prepared."""
        batch = BatchUsage(
            batch_id=batch_id,
            weights_before=list(weights_before),
            window_seconds=float(window_seconds),
        )
        self.batches[batch_id] = batch
        return batch

    def batch(self, batch_id: int) -> Optional[BatchUsage]:
        return self.batches.get(batch_id)

    # ----- dispatch registration ------------------------------------------
    def register_dispatch(
        self,
        batch_id: int,
        shard_id: str,
        worker_id: str,
        attempt: int,
        start: int,
        end: int,
    ) -> Dispatch:
        """Record a fresh lease generation and fence the previous one.

        Any earlier dispatch for the same ``(batch, shard)`` that has not
        committed is marked ``superseded`` -- that is the 改派/作废派工 whose
        late reports may still be accounted as voided.
        """
        batch = self.batches.get(batch_id)
        if batch is None:  # defensive: prepare_batch always begins the batch
            batch = self.begin_batch(batch_id, [], VERIFY_WINDOW_SECONDS)
        key = dispatch_key(batch_id, shard_id, worker_id, attempt)
        for old in batch.dispatches.values():
            if (
                old.shard_id == shard_id
                and old.key != key
                and old.state != DISPATCH_COMMITTED
            ):
                old.state = DISPATCH_SUPERSEDED
        dispatch = Dispatch(
            key=key,
            batch_id=batch_id,
            shard_id=shard_id,
            worker_id=worker_id,
            attempt=attempt,
            start=start,
            end=end,
        )
        batch.dispatches[key] = dispatch
        self.worker(worker_id)  # make the worker visible even before a report
        return dispatch

    def get_dispatch(
        self, batch_id: int, shard_id: str, worker_id: str, attempt: int
    ) -> Optional[Dispatch]:
        batch = self.batches.get(batch_id)
        if batch is None:
            return None
        return batch.find_dispatch(shard_id, worker_id, attempt)

    # ----- report events ---------------------------------------------------
    def note_arrival(self, dispatch: Dispatch, *, valid: bool = False) -> None:
        now = time.monotonic()
        dispatch.report_arrivals += 1
        if dispatch.first_report_monotonic is None:
            dispatch.first_report_monotonic = now
        dispatch.last_report_monotonic = now
        if valid:
            dispatch.valid_report_seen = True

    def _tally(
        self, batch: BatchUsage, worker_id: str, category: str, samples: int
    ) -> None:
        bucket = batch.worker_totals.setdefault(
            worker_id,
            {
                CATEGORY_ADOPTED: 0,
                CATEGORY_PENDING: 0,
                CATEGORY_VOIDED: 0,
            },
        )
        bucket[category] = bucket.get(category, 0) + samples

    def count_pending(self, dispatch: Dispatch) -> bool:
        """Book a verified accepted report as 待提交. Idempotent per dispatch."""
        if dispatch.counted_category is not None:
            return False
        samples = dispatch.sample_count
        usage = self.worker(dispatch.worker_id)
        usage.pending_samples += samples
        usage.pending_dispatches += 1
        dispatch.counted_category = CATEGORY_PENDING
        dispatch.state = DISPATCH_REPORTED
        batch = self.batches[dispatch.batch_id]
        self._tally(batch, dispatch.worker_id, CATEGORY_PENDING, samples)
        return True

    def commit_batch(self, batch_id: int) -> None:
        """Move every pending dispatch of the batch to 已采用 and open window."""
        batch = self.batches.get(batch_id)
        if batch is None:
            return
        for dispatch in list(batch.dispatches.values()):
            if dispatch.counted_category == CATEGORY_PENDING:
                samples = dispatch.sample_count
                usage = self.worker(dispatch.worker_id)
                usage.pending_samples -= samples
                usage.pending_dispatches -= 1
                usage.adopted_samples += samples
                usage.adopted_dispatches += 1
                dispatch.counted_category = CATEGORY_ADOPTED
                dispatch.state = DISPATCH_COMMITTED
                self._tally(batch, dispatch.worker_id, CATEGORY_PENDING, -samples)
                self._tally(batch, dispatch.worker_id, CATEGORY_ADOPTED, samples)
        batch.committed = True
        batch.window_open = True
        batch.window_opened_monotonic = time.monotonic()

    def count_voided(self, dispatch: Dispatch) -> Dict[str, object]:
        """Book a verified report of a superseded dispatch as 作废.

        Returns an accounting descriptor.  A dispatch is counted at most once;
        repeat (retransmitted) reports return ``recorded_now=False``.
        """
        samples = dispatch.sample_count
        descriptor: Dict[str, object] = {
            "dispatch": dispatch.key,
            "batch_id": dispatch.batch_id,
            "shard_id": dispatch.shard_id,
            "worker_id": dispatch.worker_id,
            "attempt": dispatch.attempt,
            "samples": samples,
            "category": CATEGORY_VOIDED,
        }
        if dispatch.counted_category == CATEGORY_VOIDED:
            descriptor.update(recorded_now=False, already_counted=True)
            return descriptor
        if dispatch.counted_category is not None:
            # The dispatch was already booked as pending/adopted (the winner);
            # its samples are never counted again.
            descriptor.update(
                recorded_now=False,
                already_counted=True,
                category=dispatch.counted_category,
            )
            return descriptor
        usage = self.worker(dispatch.worker_id)
        usage.voided_samples += samples
        usage.voided_dispatches += 1
        dispatch.counted_category = CATEGORY_VOIDED
        dispatch.state = DISPATCH_SUPERSEDED
        batch = self.batches[dispatch.batch_id]
        self._tally(batch, dispatch.worker_id, CATEGORY_VOIDED, samples)
        descriptor.update(recorded_now=True, already_counted=False)
        return descriptor

    def close_window(self, batch_id: int) -> Dict[str, object]:
        """Close the verification window and purge that batch's dispatch records.

        Aggregate worker/batch totals are retained.  Safe to call twice.
        """
        batch = self.batches.get(batch_id)
        if batch is None:
            return {"batch_id": batch_id, "window_open": False, "cleared_records": 0}
        cleared = len(batch.dispatches)
        batch.window_open = False
        batch.closed_monotonic = time.monotonic()
        batch.dispatches.clear()
        return {
            "batch_id": batch_id,
            "window_open": False,
            "cleared_records": cleared,
            "retained_batch_totals": {
                worker_id: dict(totals) for worker_id, totals in batch.worker_totals.items()
            },
        }

    # ----- aggregate views -------------------------------------------------
    def totals(self) -> Dict[str, int]:
        return {
            CATEGORY_ADOPTED: sum(w.adopted_samples for w in self.workers.values()),
            CATEGORY_PENDING: sum(w.pending_samples for w in self.workers.values()),
            CATEGORY_VOIDED: sum(w.voided_samples for w in self.workers.values()),
        }

    def _ordered_worker_ids(self, active_workers: List[str]) -> List[str]:
        ids = set(self.workers) | set(active_workers)

        def sort_key(worker_id: str):
            if worker_id.startswith("worker-"):
                suffix = worker_id[len("worker-") :]
                try:
                    return (0, int(suffix), worker_id)
                except ValueError:
                    return (1, 0, worker_id)
            return (2, 0, worker_id)

        return sorted(ids, key=sort_key)

    def snapshot(
        self,
        active_workers: List[str],
        *,
        current_batch: Optional[int] = None,
        finished: bool = False,
        window_seconds: Optional[float] = None,
    ) -> Dict[str, object]:
        now = time.monotonic()
        worker_entries: List[Dict[str, object]] = []
        by_worker: Dict[str, Dict[str, int]] = {}
        for worker_id in self._ordered_worker_ids(active_workers):
            usage = self.workers.get(worker_id)
            entry = {
                "worker_id": worker_id,
                "adopted_samples": usage.adopted_samples if usage else 0,
                "pending_samples": usage.pending_samples if usage else 0,
                "voided_samples": usage.voided_samples if usage else 0,
                "adopted_dispatches": usage.adopted_dispatches if usage else 0,
                "pending_dispatches": usage.pending_dispatches if usage else 0,
                "voided_dispatches": usage.voided_dispatches if usage else 0,
            }
            # Short aliases for operators / tooling that prefer bare names.
            entry["adopted"] = entry["adopted_samples"]
            entry["pending"] = entry["pending_samples"]
            entry["voided"] = entry["voided_samples"]
            worker_entries.append(entry)
            by_worker[worker_id] = {
                "adopted_samples": entry["adopted_samples"],
                "pending_samples": entry["pending_samples"],
                "voided_samples": entry["voided_samples"],
            }

        windows: List[Dict[str, object]] = []
        batches: List[Dict[str, object]] = []
        for batch_id in sorted(self.batches):
            batch = self.batches[batch_id]
            remaining = batch.remaining_seconds(now)
            if not batch.committed:
                state = "open"
            elif batch.window_still_open(now):
                state = "verifying"
            else:
                state = "closed"
            batch_view = {
                "batch_id": batch_id,
                "state": state,
                "committed": batch.committed,
                "window_open": batch.window_open and state == "verifying",
                "window_seconds": batch.window_seconds,
                "remaining_seconds": round(remaining, 3) if state == "verifying" else 0.0,
                "dispatch_records": len(batch.dispatches),
                "by_worker": {
                    worker_id: {
                        "adopted_samples": totals.get(CATEGORY_ADOPTED, 0),
                        "pending_samples": totals.get(CATEGORY_PENDING, 0),
                        "voided_samples": totals.get(CATEGORY_VOIDED, 0),
                    }
                    for worker_id, totals in sorted(batch.worker_totals.items())
                },
            }
            batches.append(batch_view)
            if state == "verifying":
                windows.append(
                    {
                        "batch_id": batch_id,
                        "state": "open",
                        "window_seconds": batch.window_seconds,
                        "remaining_seconds": round(remaining, 3),
                        "dispatch_records": len(batch.dispatches),
                    }
                )

        totals = self.totals()
        return {
            "current_batch": current_batch,
            "finished": finished,
            "window_seconds": window_seconds
            if window_seconds is not None
            else VERIFY_WINDOW_SECONDS,
            "counting_rule": (
                "only claimed dispatches whose samples and gradient pass the "
                "original checks are counted; each dispatch counts at most once; "
                "accepted reports are pending until their batch commits, then "
                "adopted; valid reports of superseded dispatches are voided"
            ),
            "workers": worker_entries,
            "by_worker": by_worker,
            "totals": {
                "adopted_samples": totals[CATEGORY_ADOPTED],
                "pending_samples": totals[CATEGORY_PENDING],
                "voided_samples": totals[CATEGORY_VOIDED],
                "counted_samples": sum(totals.values()),
            },
            "verification_windows": windows,
            "batches": batches,
        }
