# kv-sim calculator: composing separately measured prefill and decode

Status: design agreed on 2026-11-22. Implemented and validated against the
simulator on the A100s (section 9). Not yet done: TPU measurement, and the
cross-check on mixed GPU and TPU placements.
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
it may hold, the run's `--max-slots`. The engine sizes its storage and its
batch buckets from that limit, so a decode log is valid only for the limit it
was measured with, and the calculator refuses any other.

For each batch size `b` from 1 to the slot limit: keep `b` rows
active, taking requests from the trace in order with synthetic caches of the
right length, for two generations' worth of steps. Rows are admitted evenly
spaced, as steady arrivals would be, so the batch holds rows at mixed points
of their generation. One record per timed operation: `b`, kind
(`step`, `admit`, `evict`), duration. The calculator uses the median per
`(kind, b)`.

**TPU.** The same script, with the TPU adapter of `DESIGN.md` (D9) in place
of the GPU engine. The TPU batch always runs at the slot limit, so its step
cost is measured at every `b` like the GPU's but is expected to be flat.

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

## 6. Use

    python -m sim.measure prefill --trace chat --n-requests 128 --engine flash2 \
        --hardware a100 --device 0
    python -m sim.measure decode  --trace chat --n-requests 128 --engine flash2 \
        --hardware a100 --device 1 --max-slots 16
    python -m sim.calc --trace chat --n-requests 128 --rate 16 --max-slots 16 \
        --prefill P.jsonl P.jsonl --decode D.jsonl D.jsonl@other-host \
        --intra 674 0.145 --inter 100 0.05

Each `--prefill` and `--decode` argument is one worker: its measurement log
and, after `@`, its host. Workers with the same host use the `--intra` link,
others the `--inter` link. Measuring takes about 20 s for prefill and one to
two minutes for decode per workload on an A100; the calculator itself runs in
well under a second.

### Output

A results file in the existing format: header, one `RequestRecord` per
request with every timestamp filled (times are seconds from the start of the
run), and the usual summary. The header config gains a `calc` entry: the
measurement logs used (path and hash), the link parameters, and the host map.

## 7. What the baseline leaves out, deliberately

- Control-plane delay of every kind, including the 1 ms idle polls.
- The slow prefill mode of an idle A100 (about 64 ms against 50 ms for chat,
  `DESIGN.md` section 9). Measurements are of a busy device.
- The prefill worker's own per-request overhead: building the prompt,
  messages, bookkeeping. Section 9 puts it at about 0.7 ms for chat.
- Device-side cost of sending or receiving KV, as in `DESIGN.md` section 4.
- Dependence of a decode step on the context lengths in the batch, beyond
  what the workload's own mix averages to. For today's traces every request
  has the same lengths, so nothing is lost; for a mixed workload this is an
  approximation (section 10).

## 8. Files

- `sim/measure.py`: the measurement script (section 4).
- `sim/calc.py`: log loading, the merge (`merge`, a pure function over cost
  tables, about 100 lines), and the command.
- `sim/test_calc.py`: the merge rules on hand-built costs.
- Reused unchanged: `sim/link.py`, `system/metrics.py`, `system/engine.py`,
  and the driver's trace, SLO and slot-limit helpers.

Existing files changed: one, behaviour-preserving. In `system/controller.py`
the body of `Controller._arrival_times` (recorded offsets, else seeded
Poisson) moved to the module-level `arrival_times`, which the method calls,
so the calculator draws arrivals from the same code as the controller.

## 9. Validation

The simulator is the reference. Four steps; the first two are done.

1. **Merge rules, on hand-built costs.** `python -m unittest sim.test_calc`:
   one request end to end, FIFO queueing at prefill, the stall at
   `MAX_PENDING_SENDS`, receives posted only into free slots, admission only
   between steps, step cost by batch size, round-robin assignment, the link
   per worker pair, and the error on an unmeasured batch size.
2. **Against the simulator on the A100s.** Below.
3. **TPU measurements.** The TPU prefill and decode logs against
   `backends/tpu/replay.py` on single-chip prefill and step times. Not done.
4. **Against the simulator across GPU and TPU.** Mixed placements (prefill on
   one kind, decode on the other, both directions) compared with the
   simulator run across the two hosts. This needs the simulator's TPU adapter
   and cross-host launch (`DESIGN.md` section 6), which are not built. Until
   they are, mixed-placement calculator results rest on steps 2 and 3 and are
   labelled as not yet cross-checked.

### Result on the A100s (2026-11-22)

The twelve configurations of `DESIGN.md` section 9: `flash2`, 16 slots, seed
1234, link 674 Gbit/s plus 0.145 ms. Measurement logs taken once per workload
(prefill and decode each alone on one A100), then one calculator run per
configuration. Each cell is simulator / calculator; times in ms.

| Workload | Placement | TTFT p50 | TTFT p90 | TPOT p50 | TPOT p90 | tok/s | SLO % |
|---|---|---|---|---|---|---|---|
| chat 8/s | 1P/3D | 52.6 / 52.4 | 145.2 / 142.8 | 14.07 / 14.05 | 14.38 / 14.35 | 1457 / 1457 | 100 / 100 |
| chat 8/s | 2P/2D | 51.4 / 51.7 | 64.3 / **58.2** | 14.67 / 14.60 | 14.88 / 14.79 | 1452 / 1453 | 100 / 100 |
| chat 8/s | 3P/1D | 55.6 / **51.7** | 64.7 / **52.1** | 38.13 / 37.77 | 54.19 / 53.64 | 1000 / 1005 | 100 / 100 |
| chat 16/s | 1P/3D | 281.5 / **219.1** | 450.9 / **411.0** | 15.61 / 15.73 | 16.03 / 16.29 | 2379 / 2392 | 24.2 / **43.8** |
| chat 16/s | 2P/2D | 56.2 / **58.8** | 605.1 / **504.0** | 25.24 / 25.00 | 29.09 / 29.32 | 1894 / 1902 | 75.0 / 75.0 |
| chat 16/s | 3P/1D | 51.9 / 52.1 | 5198 / 5049 | 56.48 / 56.08 | 59.20 / 59.15 | 1036 / 1042 | 62.5 / 62.5 |
| summarize 8/s | 1P/3D | 602.1 / **572.6** | 961.5 / **904.9** | 14.03 / 13.98 | 14.11 / 14.06 | 688 / 694 | 31.2 / 34.4 |
| summarize 8/s | 2P/2D | 103.0 / 104.5 | 168.5 / 170.4 | 14.89 / 14.79 | 15.08 / 14.98 | 756 / 755 | 100 / 100 |
| summarize 8/s | 3P/1D | 102.0 / 104.3 | 118.8 / **109.5** | 16.79 / 16.63 | 19.73 / 19.34 | 750 / 750 | 100 / 100 |
| extract 6/s | 1P/3D | 4603 / 4532 | 8186 / 8094 | 13.72 / 13.71 | 13.76 / 13.71 | 91 / 91 | 14.1 / 15.6 |
| extract 6/s | 2P/2D | 692.9 / 719.2 | 1052 / 1057 | 14.40 / 14.43 | 14.66 / 14.64 | 169 / 168 | 92.2 / 92.2 |
| extract 6/s | 3P/1D | 265.0 / 268.5 | 450.8 / 461.2 | 15.71 / 15.63 | 16.18 / 16.26 | 178 / 178 | 100 / 100 |

Decode is reproduced everywhere: TPOT within 1.0% at p50 and 2.0% at p90,
throughput within 0.9%. That includes the overloaded 3P/1D chat run, where
prefill stalls at `MAX_PENDING_SENDS` and waiting for a decode slot dominates
TPOT, so backpressure and rendezvous are merged correctly. TTFT agrees within
4% except the bold cells.

### Where TTFT differs, and why

Every TTFT difference comes from prefill-side time the baseline leaves out
(section 7), not from the merge. The check: give the calculator the
simulator's own per-request prefill-side times (prefill duration, and the gap
from prefill end to the next start when requests were queued) in place of the
measured ones, keeping the measured decode costs. It then reproduces the
simulator's TTFT:

| Configuration | Simulator p50 / p90 | Calculator | Calculator with the simulator's prefill-side times |
|---|---|---|---|
| chat 16/s 1P/3D | 281.5 / 450.9 | 219.1 / 411.0 | 281.0 / 450.5 |
| chat 8/s 3P/1D | 55.6 / 64.7 | 51.7 / 52.1 | 55.1 / 63.7 |
| chat 8/s 2P/2D | 51.4 / 64.3 | 51.7 / 58.2 | 50.5 / 63.6 |
| summarize 8/s 1P/3D | 602.1 / 961.5 | 572.6 / 904.9 | 601.1 / 960.4 |
| extract 6/s 1P/3D | 4603 / 8186 | 4532 / 8094 | 4602 / 8185 |
| extract 6/s 2P/2D | 692.9 / 1052 | 719.2 / 1057 | 692.1 / 1052 |

Across all twelve, TTFT p50 is then within 1.1 ms or 2.2% of the simulator,
and TTFT p90 within 2.5% except chat 16/s 2P/2D (504 against 605), the steep
overloaded tail that `DESIGN.md` already records as differing by 11% between
real and simulated runs (544 against 605). Three things make up the
prefill-side difference:

1. **Per-request worker overhead.** In the simulator a busy chat prefill
   worker starts the next request about 1.7 ms after the previous prefill
   ends; the measured pack is 1.0 ms. The remaining 0.7 ms or so is the
   worker loop (building the prompt, messages, bookkeeping). On a prefill GPU
   that is 83% busy (chat 16/s, one prefill worker) queueing amplifies that
   1.4% of service time into most of the 62 ms of median TTFT. This is the
   largest effect and is exactly the kind of cost the baseline exists to
   remove.
2. **The slow prefill mode.** 20 to 48 of 128 chat prefills ran in the slow
   mode in the lightly loaded simulator runs (2P/2D and 3P/1D at 8/s, 3P/1D
   at 16/s); the measurement saw 3 of 128. This is the TTFT p90 of 52 to 58 ms
   against 64 ms.
3. **Prefill speed varies with load by a few percent.** A back-to-back
   summarize prefill measures 104 ms on each of two GPUs; in the simulator
   the same prefill takes 104.8 ms on a saturated GPU and 101 to 102.6 ms on
   lightly loaded ones. The measurement is of a busy device, so the
   calculator is 1 to 3% slow on prefill for lightly loaded placements (the
   TTFT p50 of 104 against 102 for summarize, 268 against 265 for extract).
   This one is the calculator being pessimistic, not optimistic.

Items 2 and 3 are compute depending on its own recent load. Principle 1 rules
out modelling that; it is a stated limit of measuring each side alone.

## 10. Open points

- Mixed workloads: keying decode cost by batch size alone averages over
  context length. A second key (a context-length bucket) is the measured
  refinement if Jan's workloads need it.
- Colocated placements are out of scope (C6) until asked for.
