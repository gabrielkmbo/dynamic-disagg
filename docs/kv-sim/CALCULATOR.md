# kv-sim calculator: composing separately measured prefill and decode

Status: design agreed on 2026-11-22. Not yet implemented.
Owner: Andrew (`kv-sim` branch). Sibling of `DESIGN.md` (the live simulator).
Update this file whenever a decision changes.

## 1. Why

The live simulator (`DESIGN.md`) runs prefill and decode workers together and
replaces only the KV transfer. It still carries a control plane: sockets, a
controller sharing a process with a worker, 1 ms idle polls, and, across
hosts, clock sync, a dispatch lead and a decode lag.

The calculator removes the control plane altogether. Prefill and decode
compute are each run for real, alone, on the workload. The calculator then
merges the two measurement logs in virtual time, adding the KV transfer and
backpressure. The result is the baseline a perfect control plane would give:
real compute, the simplest link model, zero synchronisation cost.

Because the two measurements never run together, they need not be on
connected hardware. A prefill log from the TPU host and a decode log from an
A100 are merged the same way as two logs from one machine.

The calculator is a separate mode with its own entry point. It does not
replace the simulator and shares no run-time path with it. The simulator
remains the closest thing to a real mixed GPU and TPU deployment, since the
workers there actually run together; the calculator strips the last
implementation detail of their communication and leaves only latency and
bandwidth. Each is the check on the other (section 9).

The three modes take the same workload and produce the same results file:

| Mode | Compute | KV transfer | Control plane |
|---|---|---|---|
| Live | real, together | real NCCL | real |
| Simulated (`DESIGN.md`) | real, together | computed | real, corrected by lead and lag |
| Calculator (this file) | real, measured separately | computed | none |

## 2. Principles

1. **Measure compute, never model it.** Every compute duration the calculator
   uses was measured on the target hardware running this workload. There is
   no formula for compute and no extrapolation: a state that was not measured
   is an error, not an interpolation.
2. **Model only what sits between the workers.** The link (latency plus
   bytes over bandwidth) and the flow-control rules, both taken unchanged
   from `DESIGN.md` (D2, D3, D4).
3. **Next to the existing code, not inside it.** Measurement drives the
   engine directly; the calculator is pure Python over two logs. Workers,
   engine and transport are untouched, and the controller changes by one
   extracted function (section 8).
4. **Same output.** The calculator fills the same `RequestRecord`s and writes
   through `system/metrics.py`, so every downstream metric and script works
   unchanged.
5. **Deterministic.** The same logs and parameters give the same output.

## 3. Decisions

| # | Decision | Reason |
|---|---|---|
| C1 | Prefill is measured per request: each trace request is prefilled and packed once, back to back, and its own duration is what the calculator uses for it. | Prefill serves one request at a time, so its cost depends only on the request. One log covers every rate and placement. |
| C2 | Decode is measured per batch size: the trace's requests are decoded with exactly `b` rows active, for every `b` from 1 to the slot limit. The calculator looks up the measured duration for the batch size it is in. | A decode step's cost depends on who shares the batch, which only the merge decides, so decode cannot be measured per request. Measuring every batch size on the real workload covers whatever the merge produces. |
| C3 | Measurement drives the engine directly, with no worker loop, controller or transport. | Keeps the control plane out of the measurement itself, needs one device and one process, and gives the TPU the same simple job: produce a log in this format. |
| C4 | The merge is a standalone event loop that restates the worker rules of section 5. It does not run `worker.py` on a virtual clock. | The baseline should leave out the polling and process effects of the real loops. The rules are few; validation (section 9) guards against drift. |
| C5 | Link model and flow control are those of `DESIGN.md`: `latency + bytes / bandwidth`, no contention, rendezvous, `MAX_PENDING_SENDS`. `sim/link.py` is reused as is. | The three modes then differ only in the control plane, so differences between them are interpretable. |
| C6 | Scope is static disaggregated placements with one prefill at a time. Colocated workers, prefill batching and dynamic role changes are out. | Each of those makes compute depend on scheduling state in a new way; add them when needed, by measurement. |
| C7 | The calculator has its own command and module; `run_experiment.py` gains no calculator flag, and the simulator's code is not edited for it. | Two modes that must both keep working should not share switches. What they share is data: the workload, `sim/link.py`, and the results format. |

## 4. Measurement

One script, two roles, one JSONL log per (hardware, engine, trace). The header
records hardware, engine, model revision, trace hash and slot limit; the
calculator refuses a log whose trace hash does not match the workload.

**Prefill.** For each trace request, in order, with no gaps: build the prompt,
run `prefill_batch`, wait for the device, pack the cache. One record per
request: `rid`, `prompt_len`, `prefill_s`, `pack_s`. These are the calls the
prefill worker makes, minus the send.

**Decode.** `b` is the number of requests a decode worker is generating for
at once (rows active in its batch during a step). The slot limit is the most
it may hold, the run's `--max-slots`. A log measured up to a limit serves any
run whose limit is no higher.

For each batch size `b` from 1 to the slot limit: keep `b` rows
active, taking requests from the trace in order with synthetic caches of the
right length and admitting the next as each finishes, until enough steps and
admissions have been timed. One record per timed operation: `b`, kind
(`step`, `admit`, `evict`), duration. The calculator uses the median per
`(kind, b)`.

Running back to back keeps the device busy, so the measurements are of a warm
device. That is the intended baseline (see section 7).

## 5. Merge rules

Arrival times and round-robin assignment are produced exactly as the
controller produces them (same seed, same order). Each worker names the log
that describes its hardware and the host it is on.

Prefill worker, requests in arrival order:

    start        = max(arrival, previous send_posted,
                       time at which pending sends < MAX_PENDING_SENDS)
    prefill_end  = start + prefill_s[rid]        first token exists here
    send_posted  = prefill_end + pack_s[rid]

A send is pending from `send_posted` until its transfer's `done`.

Decode worker, one iteration at time `t`, in the worker's order:

1. Admit every receive whose `done <= t`; `t` advances by the admit cost.
2. While a slot is free (limit minus active minus receiving), post a receive
   for the oldest handoff already sent to this worker:
   `start = max(send_posted, t)`, `done = start + link.transfer_s(bytes)`.
3. If the batch is empty, jump to the next handoff or `done`. Otherwise step:
   `t` advances by the step cost at the current batch size, every active row
   gets a token stamped `t`, finished rows are evicted at the evict cost.

Admission therefore happens only between steps, and a slot is held for the
whole transfer, as in the engine today.

## 6. Output

A results file in the existing format: header, one `RequestRecord` per
request with every timestamp filled (times are seconds from the start of the
run), and the usual summary. The header config gains a `calc` entry: the
measurement logs used (path and hash), the link parameters, and the host map.

## 7. What the baseline leaves out, deliberately

- Control-plane delay of every kind, including the 1 ms idle polls.
- The slow prefill mode of an idle A100 (about 64 ms against 50 ms for chat,
  `DESIGN.md` section 9). Measurements are of a busy device.
- Device-side cost of sending or receiving KV, as in `DESIGN.md` section 4.
- Dependence of a decode step on the context lengths in the batch, beyond
  what the workload's own mix averages to. For today's traces every request
  has the same lengths, so nothing is lost; for a mixed workload this is an
  approximation (section 10).

## 8. Files

New: the measurement script, the calculator module, its unit tests. Reused
unchanged: `sim/link.py`, `system/metrics.py`, `system/engine.py`.

Existing files changed: one, behaviour-preserving. In `system/controller.py`
the body of `Controller._arrival_times` (recorded offsets, else seeded
Poisson) moves to a module-level function that the method calls, so the
calculator draws arrivals from the same code as the controller instead of a
copy.

## 9. Validation

The simulator is the reference. In order:

1. **Merge rules, on hand-built logs.** Unit tests with made-up durations
   where the answer can be worked out by hand: one request end to end, FIFO
   queueing at prefill, the stall at `MAX_PENDING_SENDS`, rendezvous with a
   full decoder, admission only between steps, round-robin assignment, and
   the two link classes.
2. **Against the simulator on the A100s.** The twelve configurations of
   `DESIGN.md` section 9, same seed, same link parameters, compared with the
   simulated results (and the real ones) on every reported metric.
   Expectation: agreement within the run-to-run noise recorded there wherever
   the control plane and the items of section 7 are negligible, and a
   calculator that is faster elsewhere by an amount those items account for.
   Any difference they do not account for is a bug in the merge rules.
3. **TPU measurements.** The TPU prefill and decode logs against
   `backends/tpu/replay.py` on single-chip prefill and step times.
4. **Against the simulator across GPU and TPU.** Mixed placements (prefill on
   one kind, decode on the other, both directions) compared with the
   simulator run across the two hosts. This needs the simulator's TPU adapter
   and cross-host launch (`DESIGN.md` section 6), which are not built. Until
   they are, mixed-placement calculator results rest on steps 2 and 3 and are
   labelled as not yet cross-checked.

## 10. Open points

- Mixed workloads: keying decode cost by batch size alone averages over
  context length. A second key (a context-length bucket) is the measured
  refinement if Jan's workloads need it.
- Whether a decode step's cost depends on the configured slot limit as well
  as on the rows active. To be measured first; if it does, a decode log is
  valid only for its own limit and the calculator enforces that.
- Colocated placements are out of scope (C6) until asked for.
