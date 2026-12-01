"""API request demo for the report-usage ledger (跨批迟到 + 重传).

Drives a real coordinator over HTTP and prints every request as a curl-style
line together with the response, so the transcript doubles as the API
demonstration required by the task:

  1. create a 3-worker run and capture batch-0 leases;
  2. worker-0 reports its slice (accepted -> 待提交);
  3. shrink 3 -> 1 mid-batch: the two outstanding slices are re-leased to
     worker-0 at a bumped attempt; the old dispatches are 作废派工;
  4. replay worker-1's valid old-dispatch report twice (late + 重传): the
     original ``/report`` keeps returning 409 stale_report, while the usage API
     books worker-1's 2 samples as 作废 exactly once;
  5. worker-0 answers the re-leased slices; batch 0 commits and the accepted
     samples move 待提交 -> 已采用 (worker-0 gets 4);
  6. AFTER the commit, replay worker-2's old batch-0 report: this is the
     cross-batch late report, verified inside the 30s window and booked as
     worker-2's 1 作废 sample; the identical retransmission is deduplicated;
  7. the same run is resized and finished while the window is open, and the
     reference verification still passes;
  8. GET /runs/{id}/report-usage prints the per-worker three-bucket table.

Optional ``--wait-close`` additionally polls until batch 0's verification
window closes and replays the cross-batch report once more to show the
post-window rejection (no further counting).

Usage:
    python -m app.usage_demo --base-url http://localhost:8000
    python -m app.usage_demo --base-url http://127.0.0.1:8001 --wait-close
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from . import dataset
from .model import slice_gradient


def _gradient(lease: Dict[str, Any], weights: List[float]) -> List[float]:
    idx = lease["sample_indices"]
    return [
        float(v)
        for v in slice_gradient(
            np.asarray(weights, dtype=np.float64),
            dataset.FEATURES[idx],
            dataset.LABELS[idx],
        )
    ]


def _payload(lease: Dict[str, Any], weights: List[float], *, worker=None, attempt=None):
    return {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": worker or lease["worker_id"],
        "attempt": lease["attempt"] if attempt is None else attempt,
        "sample_indices": lease["sample_indices"],
        "sample_count": len(lease["sample_indices"]),
        "gradient": _gradient(lease, weights),
    }


class Transcript:
    """Tiny helper that prints curl-style requests and compact responses."""

    def __init__(self, client: httpx.Client, base_url: str) -> None:
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.checks: List[bool] = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        self.checks.append(bool(condition))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))

    def call(
        self,
        method: str,
        path: str,
        payload: Optional[dict] = None,
        *,
        note: str = "",
        expect: Optional[int] = None,
    ) -> httpx.Response:
        if note:
            print(f"\n# {note}")
        curl = f"curl -s -X {method} {self.base_url}{path}"
        if payload is not None:
            curl += (
                " \\\n  -H 'content-type: application/json' \\\n  -d '"
                + json.dumps(payload, ensure_ascii=False)
                + "'"
            )
        print("$ " + curl)
        resp = self.client.request(method, path, json=payload, timeout=30.0)
        body = resp.json() if resp.content else {}
        text = json.dumps(body, ensure_ascii=False, sort_keys=False)
        if len(text) > 1400:
            text = text[:1400] + " …(truncated)"
        print(f"<-- {resp.status_code} {text}")
        if expect is not None:
            self.check(f"{method} {path} -> {expect}", resp.status_code == expect,
                       f"got {resp.status_code}")
        return resp

    def usage_table(self, run_id: str, title: str) -> Dict[str, Any]:
        resp = self.call("GET", f"/runs/{run_id}/report-usage", note=title)
        usage = resp.json()
        print("\n  worker usage (samples):")
        print(f"  {'worker':<12}{'adopted(已采用)':>16}{'pending(待提交)':>16}{'voided(作废)':>14}")
        for w in usage["workers"]:
            print(
                f"  {w['worker_id']:<12}{w['adopted_samples']:>16}"
                f"{w['pending_samples']:>16}{w['voided_samples']:>14}"
            )
        t = usage["totals"]
        print(
            f"  {'TOTAL':<12}{t['adopted_samples']:>16}{t['pending_samples']:>16}"
            f"{t['voided_samples']:>14}   counted={t['counted_samples']}"
        )
        if usage["verification_windows"]:
            print("  open verification windows:")
            for win in usage["verification_windows"]:
                print(
                    f"    batch {win['batch_id']}: {win['remaining_seconds']}s left, "
                    f"{win['dispatch_records']} dispatch records"
                )
        return usage


def run_demo(base_url: str, wait_close: bool = False) -> bool:
    client = httpx.Client(base_url=base_url, timeout=30.0)
    health = client.get("/health")
    health.raise_for_status()
    tr = Transcript(client, base_url)
    print("=" * 78)
    print("Report-usage demo: 缩容改派 -> 已采用 / 待提交 / 作废, 跨批迟到 + 重传")
    print("=" * 78)

    # ---- 1. create run and capture the three batch-0 leases --------------
    created = tr.call(
        "POST", "/runs", {"num_workers": 3, "learning_rate": 0.5},
        note="1. create a 3-worker run (fixed deterministic dataset)",
        expect=201,
    ).json()
    run_id = created["run_id"]
    weights0 = created["weights"]

    leases: Dict[str, Dict[str, Any]] = {}
    for worker in ("worker-0", "worker-1", "worker-2"):
        resp = tr.call(
            "POST", f"/runs/{run_id}/assign", {"worker_id": worker},
            note=f"2. {worker} asks for its current leases",
            expect=200,
        )
        for lease in resp.json().get("assignments", []):
            leases[lease["shard_id"]] = lease
    tr.check("batch-0 has 3 shard leases", set(leases) == {"b0-s0", "b0-s1", "b0-s2"},
             str(sorted(leases)))

    p_s0_w0 = _payload(leases["b0-s0"], weights0)
    p_s1_w1_old = _payload(leases["b0-s1"], weights0)
    p_s2_w2_old = _payload(leases["b0-s2"], weights0)

    # ---- 3. worker-0 reports b0-s0 (1 sample) -> pending -----------------
    resp = tr.call(
        "POST", f"/runs/{run_id}/report", p_s0_w0,
        note="3. worker-0 reports b0-s0 (1 sample): valid accepted -> 待提交",
        expect=200,
    ).json()
    tr.check("b0-s0 accepted as pending",
            resp["usage_event"] and resp["usage_event"]["category"] == "pending"
            and resp["usage_event"]["samples"] == 1)

    usage = tr.usage_table(run_id, "4. usage right after worker-0's report (expect worker-0 pending=1)")
    w0 = next(w for w in usage["workers"] if w["worker_id"] == "worker-0")
    tr.check("worker-0 pending_samples == 1", w0["pending_samples"] == 1, str(w0))

    # ---- 5. shrink 3 -> 1: b0-s1/b0-s2 are re-leased to worker-0 a2 -------
    resized = tr.call(
        "POST", f"/runs/{run_id}/workers", {"num_workers": 1},
        note="5. scale down 3 -> 1 mid-batch: outstanding slices are 改派 "
             "(attempt bumped); old dispatches become 作废派工",
        expect=200,
    ).json()
    for shard in resized["shards"]:
        print(f"     {shard['shard_id']} -> {shard['worker_id']} attempt={shard['attempt']} "
              f"status={shard['status']}")
    tr.check("b0-s1/b0-s2 re-leased to worker-0 at attempt 2",
            all(s["worker_id"] == "worker-0" and s["attempt"] == 2
                for s in resized["shards"] if s["status"] == "assigned"))

    # ---- 6. late + retransmit of worker-1's old b0-s1 report (2 samples) -
    r1 = tr.call(
        "POST", f"/runs/{run_id}/report", p_s1_w1_old,
        note="6a. LATE report from the removed worker-1 answering its old "
             "dispatch b0-s1@a1 (valid samples+gradient): /report still 409, "
             "usage books 作废 samples=2",
        expect=409,
    ).json()["detail"]
    tr.check("old report rejected as stale_report", r1.get("reason") == "stale_report",
             str(r1.get("reason")))
    u1 = r1.get("usage", {})
    tr.check("worker-1 voided recorded now (2 samples)",
             u1.get("recorded_now") is True and u1.get("category") == "voided"
             and u1.get("samples") == 2, str(u1))

    r2 = tr.call(
        "POST", f"/runs/{run_id}/report", p_s1_w1_old,
        note="6b. RETRANSMIT the identical worker-1 report: still 409, but the "
             "dispatch is counted at most once (dedup)",
        expect=409,
    ).json()["detail"]
    u2 = r2.get("usage", {})
    tr.check("retransmission deduplicated",
             u2.get("already_counted") is True and u2.get("recorded_now") is False, str(u2))

    # ---- 7. worker-0 answers the re-leased slices and commits batch 0 ----
    assign = tr.call(
        "POST", f"/runs/{run_id}/assign", {"worker_id": "worker-0"},
        note="7. the remaining worker-0 fetches its new (attempt 2) leases",
        expect=200,
    ).json()
    for lease in assign["assignments"]:
        state = client.get(f"/runs/{run_id}").json()
        resp = tr.call(
            "POST", f"/runs/{run_id}/report", _payload(lease, state["weights"]),
            note=f"7a. worker-0 reports re-leased {lease['shard_id']} "
                 f"(attempt {lease['attempt']})",
            expect=200,
        ).json()
        print(f"     committed={resp['committed']} batch={resp['committed_batch']} "
              f"samples={resp['committed_samples']}")
    state = client.get(f"/runs/{run_id}").json()
    tr.check("batch 0 committed with 4 samples",
             state["committed_samples"] == 4 and state["current_batch"] == 1)

    usage = tr.usage_table(
        run_id,
        "8. usage after batch-0 commit: worker-0 adopted=4 (pending->adopted); "
        "worker-1 voided=2; worker-2 not reported yet",
    )
    by = {w["worker_id"]: w for w in usage["workers"]}
    tr.check("worker-0 adopted_samples == 4", by["worker-0"]["adopted_samples"] == 4,
             str(by["worker-0"]))
    tr.check("worker-0 pending cleared to 0", by["worker-0"]["pending_samples"] == 0)
    tr.check("worker-1 voided_samples == 2", by["worker-1"]["voided_samples"] == 2)
    tr.check("batch-0 verification window is open",
             any(w["batch_id"] == 0 for w in usage["verification_windows"]))

    # ---- 9. CROSS-BATCH late report from worker-2 (batch 0, current is 1) -
    r3 = tr.call(
        "POST", f"/runs/{run_id}/report", p_s2_w2_old,
        note="9a. CROSS-BATCH LATE report: batch_id=0 while the run is on "
             "batch 1. Inside the 30s verification window the retained "
             "dispatch is re-checked against batch-0 weights; valid -> "
             "worker-2 作废 samples=1; /report still returns 409",
        expect=409,
    ).json()["detail"]
    u3 = r3.get("usage", {})
    tr.check("cross-batch report verified and voided (1 sample)",
             r3.get("verification_window_open") is True
             and u3.get("recorded_now") is True and u3.get("samples") == 1,
             str(r3))

    r4 = tr.call(
        "POST", f"/runs/{run_id}/report", p_s2_w2_old,
        note="9b. RETRANSMIT the cross-batch report: deduplicated, worker-2 "
             "voided stays 1",
        expect=409,
    ).json()["detail"]
    tr.check("cross-batch retransmission deduplicated",
             r4.get("usage", {}).get("already_counted") is True)

    usage = tr.usage_table(
        run_id,
        "10. usage after cross-batch late + retransmit: "
        "w0 adopted=4, w1 voided=2, w2 voided=1",
    )
    by = {w["worker_id"]: w for w in usage["workers"]}
    tr.check("worker-2 voided_samples == 1", by["worker-2"]["voided_samples"] == 1,
             str(by["worker-2"]))
    tr.check("voided total == 3", usage["totals"]["voided_samples"] == 3,
            str(usage["totals"]))

    # ---- 11. the same job keeps resizing / training during verification ---
    tr.call(
        "POST", f"/runs/{run_id}/workers", {"num_workers": 2},
        note="11a. while batch-0's voided reports are being verified, the same "
             "job is resized again (3->2) and keeps training",
        expect=200,
    )
    done = tr.call(
        "POST", f"/runs/{run_id}/run_to_completion",
        note="11b. run the remaining batches to completion",
        expect=200,
    ).json()
    verification = done.get("verification") or client.get(
        f"/runs/{run_id}/verify"
    ).json()
    tr.check("run finished with 30 samples", done["finished"] is True
             and done["committed_samples"] == 30)
    tr.check("reference verification passes", verification["ok"] is True,
             f"max_abs_weight_diff={verification['max_abs_weight_diff']:.3e}")

    usage = tr.usage_table(
        run_id,
        "12. final usage after the whole run: every committed sample is adopted "
        "exactly once (adopted total=30); the 3 wasted voided samples remain",
    )
    tr.check("adopted total == 30", usage["totals"]["adopted_samples"] == 30,
             str(usage["totals"]))
    tr.check("pending total == 0 at finish", usage["totals"]["pending_samples"] == 0)
    tr.check("voided total preserved == 3", usage["totals"]["voided_samples"] == 3)

    # ---- 13. optional: wait for the window to close and replay ------------
    if wait_close:
        win_seconds = float(usage["window_seconds"])
        print(f"\n# 13. waiting up to {win_seconds + 5:.0f}s for batch-0 "
              "verification window to close ...")
        deadline = time.monotonic() + win_seconds + 10
        closed = False
        while time.monotonic() < deadline:
            u = client.get(f"/runs/{run_id}/report-usage").json()
            b0 = next(b for b in u["batches"] if b["batch_id"] == 0)
            if b0["state"] == "closed":
                closed = True
                print(f"     batch-0 window closed; dispatch_records="
                      f"{b0['dispatch_records']} (totals retained: {b0['by_worker']})")
                break
            time.sleep(0.25)
        tr.check("batch-0 window closed and dispatch records purged", closed)
        if closed:
            r5 = tr.call(
                "POST", f"/runs/{run_id}/report", p_s2_w2_old,
                note="13a. replay the cross-batch report AFTER the window closed: "
                     "rejected as stale_batch/verification_window=closed and not "
                     "counted",
                expect=409,
            ).json()["detail"]
            tr.check("post-window replay rejected with closed window",
                     r5.get("reason") == "stale_batch"
                     and r5.get("verification_window") == "closed", str(r5))
            u = client.get(f"/runs/{run_id}/report-usage").json()
            tr.check("voided total still == 3 after closed-window replay",
                     u["totals"]["voided_samples"] == 3, str(u["totals"]))

    client.close()
    ok = all(tr.checks)
    print("\n" + "=" * 78)
    print(f"DEMO RESULT: {'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT'} "
          f"({sum(tr.checks)} checks)")
    print("=" * 78)
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--wait-close",
        action="store_true",
        help="wait for the 30s window (or server-configured length) to close "
             "and demonstrate post-window rejection",
    )
    args = parser.parse_args(argv)
    return 0 if run_demo(args.base_url, wait_close=args.wait_close) else 1


if __name__ == "__main__":
    sys.exit(main())
