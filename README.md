# Elastic Batch-Synchronous Linear Classifier (local drill)

A FastAPI + NumPy training drill for a **batch-synchronous elastic** linear
classifier. It reproduces the scenario where a worker node is temporarily
reclaimed: the job keeps going, workers can be resized mid-batch, one result
slice can be withheld, and late/stale worker reports are ignored. Final
weights and per-step sample progress match a single-worker reference run.

On top of the original drill this archive adds the **作业回报用量 API**
(`GET /runs/{id}/report-usage`): after a scale-down the on-call operator can
see, per worker, how many samples were **已采用 (adopted)**, **待提交
(pending commit)**, and **作废 (voided)** — including workers that computed
samples for a dispatch that was reassigned and therefore never used. A runnable
HTTP demo (`app/usage_demo.py`, wired as the Compose `usage-demo` service)
demonstrates **cross-batch lateness and retransmission**.

## How it works

- **Built-in labelled data** – `app/dataset.py` holds 30 hard-coded samples
  (4 features, 2 classes, labels alternating). No randomness at runtime, so
  the global sample order is identical everywhere.
- **Fixed batch plan** – the global order is cut into 6 contiguous batches
  (4/5/4/5/5/7 samples). Each batch is split into 3 contiguous record slices
  (shards). A batch advances only when **all** of its slices have an accepted
  report; weights and sample progress are updated together in one atomic
  commit.
- **Workers** – 1–3 simulated workers, identified as `worker-0..2`. Every
  non-reported slice is leased to one worker with an `attempt` (lease
  generation) number. Gradients are computed per slice with mean
  cross-entropy loss; the coordinator combines slice gradients weighted by
  sample count, which is exactly the full-batch gradient (up to float
  summation order).
- **Resize mid-batch** – `POST /runs/{id}/workers` changes the pool without
  waiting for old workers. Unreported slices are re-leased to the new pool
  and the attempt is bumped, so a late report from an old lease is rejected
  as `stale_report` and never touches training. Already-committed samples are
  never recomputed.
- **Withhold one slice** – `POST /runs/{id}/hold/{shard}` keeps at most one
  slice's result held. The batch cannot commit until it is released with
  `held=false`; then the whole batch commits in one step.
- **Verification** – `app/reference.py` replays the fixed order in a single
  worker with the same shards. `GET /runs/{id}/verify` compares every
  committed step's sample set and progress plus per-step/final weights
  (tolerance `1e-9`).

## Report-usage ledger （作业回报用量）

Every lease generation is recorded as a **dispatch （派工）** in
`app/usage.py` under `(batch_id, shard_id, worker_id, attempt)`, with its
canonical sample range and the weights the batch started with. The accounting
rules, implemented in `app/coordinator.py`, are exactly the task rules:

1. **Only claimed, fully-validated reports count.** A report must match a
   dispatch the worker actually held (exact batch/shard/worker/attempt record)
   and pass the original sample-index/count checks and the gradient check
   (`rtol=atol=1e-12`) against the batch's original weights.
2. **Each dispatch counts at most once.** Retransmissions (identical or not)
   never add a second count; concurrent replays are serialized by the run
   lock and the per-dispatch `counted_category` guard.
3. **Accepted → 待提交 → 已采用.** A report that passes the live lease and
   gradient checks is accepted by `POST /report` as before and its samples
   are booked `pending_samples` for that worker. When the whole batch commits
   atomically, every pending dispatch of the batch moves to
   `adopted_samples`. Reassignment inside the batch follows the same path for
   the winning (current-attempt) leases.
4. **Voided dispatches stay rejected, but their valid work is counted.** A
   report answering a dispatch that was superseded by a mid-batch reassignment
   is still rejected by the original interface (`409`, `detail.reason =
   "stale_report"`); when its samples and gradient verify, its sample count
   is booked `voided_samples` for the reporting worker — once. Invalid old
   reports (bad gradient/samples) are rejected and not counted. The `409`
   detail carries a `usage` descriptor with `recorded_now`, `category`,
   `samples` and dedup state.
5. **30-second post-commit verification window.** After a batch commits, its
   per-dispatch records (and pre-commit weights) are retained for
   `REPORT_VERIFY_WINDOW_SECONDS` (default **30**) so a report for the
   just-committed batch arriving after the run moved to the next batch
   (cross-batch late) can be verified and classified. The window is a
   side-car: while it is open the same run can be resized and can commit
   later batches normally. The closing timer takes the run lock, so a
   verification that has already started completes before the records are
   purged. When the window closes the batch's per-dispatch records are
   cleared and only the aggregate totals remain (per-worker buckets plus the
   batch-level `by_worker` totals). A cross-batch report arriving after
   closure is rejected with `409 {"reason": "stale_batch",
   "verification_window": "closed"}` and is not counted.

> The window length is configurable via the environment variable
> `REPORT_VERIFY_WINDOW_SECONDS` (read at app import / run construction).
> Tests and the close-walkthrough demo use a short value; the Compose
> deployment keeps the 30-second product default.

### `GET /runs/{run_id}/report-usage`

Aliases (same payload): `GET /runs/{run_id}/usage`,
`GET /runs/{run_id}/report_usage`, `GET /runs/{run_id}/worker-usage`,
`GET /runs/{run_id}/usage-report`.

```json
{
  "run_id": "run-0002-00cdc1",
  "current_batch": 5,
  "finished": true,
  "window_seconds": 30.0,
  "workers": [
    {
      "worker_id": "worker-0",
      "adopted_samples": 13, "pending_samples": 0, "voided_samples": 0,
      "adopted_dispatches": 8, "pending_dispatches": 0, "voided_dispatches": 0,
      "adopted": 13, "pending": 0, "voided": 0
    },
    {
      "worker_id": "worker-1",
      "adopted_samples": 10, "pending_samples": 0, "voided_samples": 2,
      "adopted_dispatches": 5, "pending_dispatches": 0, "voided_dispatches": 1,
      "adopted": 10, "pending": 0, "voided": 2
    },
    {
      "worker_id": "worker-2",
      "adopted_samples": 7, "pending_samples": 0, "voided_samples": 1,
      "adopted_dispatches": 5, "pending_dispatches": 0, "voided_dispatches": 1,
      "adopted": 7, "pending": 0, "voided": 1
    }
  ],
  "by_worker": { "worker-1": {"adopted_samples": 10, "pending_samples": 0, "voided_samples": 2} },
  "totals": {"adopted_samples": 30, "pending_samples": 0, "voided_samples": 3, "counted_samples": 33},
  "verification_windows": [
    {"batch_id": 0, "state": "open", "window_seconds": 30.0, "remaining_seconds": 21.4, "dispatch_records": 5}
  ],
  "batches": [
    {"batch_id": 0, "state": "verifying", "committed": true, "window_open": true,
     "window_seconds": 30.0, "remaining_seconds": 21.4, "dispatch_records": 5,
     "by_worker": {
       "worker-0": {"adopted_samples": 4, "pending_samples": 0, "voided_samples": 0},
       "worker-1": {"adopted_samples": 0, "pending_samples": 0, "voided_samples": 2},
       "worker-2": {"adopted_samples": 0, "pending_samples": 0, "voided_samples": 1}
     }}
  ]
}
```

`workers` always lists the active worker pool plus every worker ever seen on a
dispatch, ordered `worker-0..2` first. `batches[].state` is `open` (batch
prepared), `verifying` (committed, window open), or `closed` (records purged).
Note that `counted_samples = adopted + pending + voided` can exceed 30: the
same physical samples may be adopted via the winning re-lease and also
recorded as voided wasted work from the superseded lease — that overlap is the
exact signal the on-call operator wants.

## Run with Docker Compose

```bash
docker compose up --build
# service `coordinator`  listens on http://localhost:8000 (healthcheck)
# service `drill`        runs the original hold/resize/late-replay scenario, exits 0 on verify
# service `usage-demo`   runs the report-usage cross-batch-late + retransmit demo, exits 0 on all checks
```

Both client services wait for the coordinator healthcheck. To follow the
window-close walkthrough with a short window:

```bash
REPORT_VERIFY_WINDOW_SECONDS=2 docker compose up --build coordinator
docker compose run --rm usage-demo python -m app.usage_demo \
  --base-url http://coordinator:8000 --wait-close
```

(The default `usage-demo` command runs without `--wait-close`; its cross-batch
late report is sent immediately after the batch commit, inside the 30s window.)

## Run locally (no Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest
uvicorn app.main:app --port 8000
python -m app.drill_client --base-url http://127.0.0.1:8000
python -m app.usage_demo --base-url http://127.0.0.1:8000
pytest -q
```

For the window-close demonstration locally:

```bash
REPORT_VERIFY_WINDOW_SECONDS=2 uvicorn app.main:app --port 8001 &
python -m app.usage_demo --base-url http://127.0.0.1:8001 --wait-close
```

## API examples

```bash
# 1. create a run with 3 workers
curl -s -X POST localhost:8000/runs \
  -H 'content-type: application/json' \
  -d '{"num_workers": 3, "learning_rate": 0.5}'

# 2. a simulated worker asks for its leases (returns shard id + attempt + weights)
curl -s -X POST localhost:8000/runs/<run_id>/assign \
  -H 'content-type: application/json' -d '{"worker_id": "worker-1"}'

# 3. worker reports its slice gradient back (count-weighted, mean BCE gradient)
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{
    "batch_id": 0, "shard_id": "b0-s1", "worker_id": "worker-1", "attempt": 1,
    "sample_indices": [1, 2], "sample_count": 2,
    "gradient": [0.0, -0.9242, -0.48745, 0.53685, -0.0576]
  }'

# 4. the new usage API: per-worker adopted / pending / voided sample counts
curl -s localhost:8000/runs/<run_id>/report-usage | python -m json.tool

# 5. scale down 3 -> 1 mid-batch: b0-s1/b0-s2 are re-leased to worker-0 at attempt 2
curl -s -X POST localhost:8000/runs/<run_id>/workers \
  -H 'content-type: application/json' -d '{"num_workers": 1}'

# 6. LATE + RETRANSMIT from removed worker-1 answering its old b0-s1@a1
#    (valid gradient): HTTP 409 stale_report, detail.usage books worker-1 voided=2
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{ ...same old lease payload as step 3... }'
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{ ...identical retransmission... }'

# 7. worker-0 reports the re-leased slices; batch 0 commits -> worker-0 adopted=4
#    (then the run advances to batch 1)

# 8. CROSS-BATCH LATE report from worker-2 for batch 0 (current batch is 1),
#    sent inside the 30s window -> 409 stale_report with usage.voided samples=1
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{
    "batch_id": 0, "shard_id": "b0-s2", "worker_id": "worker-2", "attempt": 1,
    "sample_indices": [3], "sample_count": 1,
    "gradient": [-0.5, -0.434, -0.399, 0.69545, -0.75885]
  }'

# 9. finish, inspect, and verify against the single-worker reference
curl -s -X POST localhost:8000/runs/<run_id>/run_to_completion
curl -s localhost:8000/runs/<run_id>/verify
```

`python -m app.usage_demo` prints the full curl-style request/response
transcript for exactly steps 1–9 plus the optional window-close replay and
asserts every invariant (36 checks on the default window; 40 with
`--wait-close`).

Other endpoints: `GET /health`, `GET /dataset`, `GET /reference?learning_rate=0.5`,
`POST /runs/{id}/step` (one worker round-trip), `POST /runs/{id}/hold/{shard}`.

## Verified behaviour

- `pytest -q` → **42 passed** (the original 28 plus 14 new usage-ledger
  tests): pending→adopted transition, per-worker voided accounting after
  resize, invalid-old-report rejection without counting, retransmit and
  8-thread concurrent replay counted once per dispatch, cross-batch late
  inside the window, window-close purge retaining totals and rejecting later
  reports, lock-drain semantics for in-flight verification, aliases/404, and
  end-to-end reference equality with voided reports present.
- Live drill against uvicorn (default 30s window): the original
  hold `b0-s1` → resize 3→1 → two stale 409s → release → finish scenario still
  passes with `committed_samples=30`, `max_abs_weight_diff=0.0`; its usage
  ledger reports `worker-0 adopted=13`, `worker-1 adopted=10 / voided=2`,
  `worker-2 adopted=7 / voided=1` (totals adopted=30, voided=3) — precisely the
  workers whose pre-reassignment computation was wasted.
- Live `app.usage_demo` against uvicorn (30s window): **36/36 checks passed**,
  covering pending=1, commit moves worker-0 to adopted=4, in-batch late +
  retransmit dedup (worker-1 voided=2), cross-batch late + retransmit
  (worker-2 voided=1), resize/progress during the open window, final
  adopted total 30 / voided total 3, and reference `ok=true`,
  `max_abs_weight_diff=0.0`.
- Live `REPORT_VERIFY_WINDOW_SECONDS=2` + `usage_demo --wait-close`:
  **40/40 checks passed**; the batch-0 window closed, `dispatch_records`
  went 5 → 0 while batch/worker totals were retained, and a replay after
  closure returned `409 stale_batch / verification_window=closed` with the
  voided total unchanged at 3.

## Known gaps / notes

- Simulated workers are in-process/HTTP clients (`app/drill_client.py`,
  `app/usage_demo.py`, `app/main.py::_roundtrip`); there is no separate worker
  service or queue. The lease/attempt protocol plus the usage ledger model
  reclamation and wasted work.
- Run state is in memory: a coordinator restart drops runs and ledger state;
  no persistence, no authentication, no rate limiting (local drill only).
  The verification-window timers are daemon threads and die with the process.
- `num_workers` is capped at 3 (`MAX_WORKERS`); the API returns 422 beyond it.
- This sandbox has **no Docker daemon and no `docker`/`compose` binary**
  (and no root to install one), so `docker compose up --build` was not
  executed here. The Compose YAML parses and its service/command/healthcheck
  structure was validated; the exact coordinator command (`uvicorn
  app.main:app …`) and both client module commands were run locally under
  uvicorn with the results above. The image build itself (Python 3.11-slim +
  `requirements.txt`, `COPY app ./app`) was not executed.
- Verification uses strict `1e-9` on weights; the theoretical float difference
  from summation order is far below that.
