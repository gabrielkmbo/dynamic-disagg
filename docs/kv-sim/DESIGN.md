# kv-sim: simulated KV handoff for cross-node prefill/decode

Status: design agreed on 2026-11-22. Implemented: link model, simulated client
and transport, driver flags, TPU adapter, cross-host launch. Validated against
real NCCL on the A100s (section 9) and run across the GPU and TPU hosts
(section 9, "Across hosts"). The calculator (`CALCULATOR.md`) is a separate
mode that merges separately measured prefill and decode; the two modes check
each other.
Owner: Andrew (`kv-sim` branch). Update this file whenever a decision changes.

## 1. Why

The A100 host and the TPU host share one weak link: SSH only, about 33 ms round
trip, about 0.24 Gbit/s per tunnel. A 722-token Qwen3-8B cache is 106 MB
(147,456 bytes per token), so moving real KV across it takes seconds and says
nothing about a datacenter link.

We do not need the KV bytes. Request lengths are fixed up front, outputs are
not inspected, and the quantities we report (TTFT, TPOT, SLO attainment) depend
only on *when* things happen. So the handoff is simulated: prefill and decode
run for real on their devices, and the transfer between them is replaced by a
computed delay. Varying that delay lets us study end-to-end TTFT/TPOT as a
function of link bandwidth and latency, for any placement of prefill and decode
workers across the four A100s and the four v6e chips.

## 2. Principles

1. **Minimally intrusive.** The simulator attaches at seams the serving code
   already has. Worker loops, engines, controller policy, and metrics keep their
   meaning. Every edit to existing files is listed in section 8.
2. **One mechanism, not special cases.** GPU or TPU, prefill or decode, same
   node or cross node: the same transport, the same clock rule, the same worker
   loop.
3. **Transparent.** A worker does not know whether its KV transfer is real. In
   simulation mode it is handed a different transport and control client; its
   code path is otherwise identical.
4. **Timestamps, not sleeps.** Simulated time is carried as timestamps on
   messages. Nothing adds delay on top of the real link; the real delay is
   hidden inside the simulated one (section 5).
5. **Self-reporting fidelity.** Whenever the real link was too slow to honour a
   simulated time, the run counts it and records by how much.
6. **Default to the original engine's semantics.** Where the simulator must
   choose a behaviour (flow control, backpressure), it copies what the NCCL
   path does today. Alternatives are separate, named experiments (section 10).

## 3. Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | Interpose at the `transfer.py` boundary (`send_kv_async`, `recv_kv_async`, `finish_recv_kv`, handles with `is_completed()`). | It is the only place KV moves; workers already treat it as opaque. |
| D2 | Transfer time is `latency + bytes / bandwidth`. Both are run parameters. `latency` is the fixed per-transfer overhead (the TCP vs RDMA knob). | Two parameters cover the experiments we want. |
| D3 | The link between two hosts is shared: one pipe per direction, which transfers hold one at a time, first come first served, each for `bytes / bandwidth`. `latency` delays delivery and does not hold the pipe. Transfers within a host do not share: each gets the full intra-node bandwidth. | A link between sites is one resource, and whether it is shared decides the result: on workload C a prefill/decode split needs 30 Gbit/s with a shared link and under 4 Gbit/s if every transfer had the link to itself (`experiments/06-link-threshold`). Real transfers over the one link we have do contend: the same cache took 44% longer when another crossed at the same time. Within a host each GPU pair has its own path, and independent transfers reproduce the real NCCL runs (section 9). |
| D4 | Flow control is the original rendezvous: a transfer starts when both the send and the matching receive are posted; decode posts a receive only when it has a free slot; prefill stalls at `MAX_PENDING_SENDS`. No receive buffer. | Matches the existing engine. A receive buffer is an engine feature, tracked as a separate exploration. |
| D5 | In simulation mode *every* handoff is simulated, including same-node ones. Two link classes: intra-node and inter-node, each with its own bandwidth and latency. | One mechanism for all placements, no NCCL dependency, and it makes the simulator checkable against real NCCL runs. |
| D6 | The TPU gets a thin adapter that gives the JAX engine the interface the shared worker loop expects. | The TPU backend has no worker today; `replay.py` schedules differently and cannot take part in a mixed placement. |
| D7 | Requests are dispatched ahead of their arrival time and released by the worker at that time. | Needed only when prefill is sharded across the GPU and TPU hosts at once; no effect when the controller shares a host with every prefill worker. See section 5. |
| D8 | Decode workers run a fixed lag Δ behind prefill workers. | Removes real link latency from the handoff at any simulated bandwidth. This is a deliberate trade-off, stated in section 5. |
| D9 | TPU decode is continuous batching, as on the GPU: requests are admitted and evicted one row at a time between steps. The batch has a fixed size (the slot limit) and a fixed capacity; admission overwrites a free row in place, every row carries its own length, and empty rows are computed and ignored. | One worker loop and one set of calculator rules for both kinds of device, and a GPU-against-TPU difference then reflects the hardware, not the scheduling. The fixed size is forced by JAX compiling per shape; its consequence is that a part-empty TPU batch costs as much per step as a full one. Gabe's `replay.py` decodes fixed cohorts instead, so its results are not directly comparable. |
| D10 | What is device-specific about a handoff (packing a cache, the synthetic cache a receiver admits, unpacking) is supplied by the backend: `transfer.py` and a torch buffer on the GPU, the adapter on the TPU. `SimClient` is given that object and stays device-neutral. | The timing logic is identical on both; only these three operations differ. |
| D11 | A cross-host run has one controller, on the GPU host. TPU workers are threads of one process on the TPU host (one process owns all four chips), each with its own control connection through an SSH forward of the control port. The driver is told which ranks are remote. | Reuses the controller, worker loops and `SimClient` unchanged; sections 5 and 7 already cover the timing. |

## 4. Transfer model

For a request with prompt length `n`:

    bytes     = 147,456 * n                      (36 layers x 2 x 8 heads x 128 x 2 bytes)
    ready_t   = max(send_posted_t, recv_posted_t)
    start_t   = ready_t                          within a host
              = max(ready_t, pipe_free_t)        between hosts (D3)
    sent_t    = start_t + bytes * 8 / link.bandwidth
    done_t    = sent_t + link.latency
    link      = intra-node if source and destination share a host, else inter-node

Between hosts, `pipe_free_t` is the `sent_t` of the previous transfer in the
same direction. Every receiver of a direction runs on the destination host,
so that host keeps `pipe_free_t`, in a locked file that its decode workers
share; no message is added.

`done_t` is when the decode worker may admit the request and when the prefill
worker's send handle completes (releasing its packed payload and its place
under `MAX_PENDING_SENDS`).

What stays real: prefill compute, packing the cache on the prefill device
(a real system pays it, and the payload occupies memory until the send
completes), admission, and decode compute. What is synthetic: the cache the
decode worker admits has the right shape and dtype but arbitrary contents.
Decode cost does not depend on the values, and output length is fixed.

Not modelled: sharing disciplines other than first come, first served (fair
share, the two directions of one stream contending), a separate latency for
control messages (folded into `latency`), the work a device does
to send or receive the bytes (for NCCL, kernels that share the GPU with
prefill and decode), packet loss, and layer-by-layer pipelined transfer.

## 5. Keeping the real 33 ms out of the results

Workers on the two hosts talk to one controller over an SSH port forward, so
every control message that crosses hosts takes about 17 ms one way. Left alone,
that would add to TTFT and to the handoff. Three rules remove it.

**Synchronised clocks.** Both hosts follow Google's time server to within tens
of microseconds (checked with `chronyc tracking`), so a timestamp taken on one
host is meaningful on the other. The launcher verifies this before a run.

**Timestamped delivery.** Every control message that drives scheduling carries
the time at which it takes effect. The receiving client holds it until its own
clock reaches that time. A message that arrives early is invisible to the
worker until due; one that arrives late is delivered immediately and counted
as late, with its lateness.

- Dispatch (D7): arrivals and round-robin assignment are fixed before the run
  starts, so the controller sends each request a little ahead of time and the
  worker releases it at its arrival time. Scope of this rule:
  1. It exists for placements that shard prefill across both hosts at the same
     time (prefill workers, or colocated workers, on GPUs *and* TPUs). There
     the controller cannot sit next to all of them, and without dispatch-ahead
     the remote ones would see about 17 ms added to TTFT.
  2. When the controller is on the same host as every prefill worker it has no
     actual impact: a request is released at exactly its arrival time, which is
     when a local controller would have delivered it anyway. Results with and
     without it must agree in that case, and section 9 checks that they do.
- Handoff: the prefill side reports when it posted the send; the decode side
  computes `done_t` from section 4 and admits at that time.

**Decode lag (D8).** Timestamped delivery only hides the real delay when the
message has at least 17 ms to spare. A handoff does when the simulated transfer
takes longer than 17 ms, which fails above roughly 50 Gbit/s for a 722-token
prompt. So decode workers read a clock that runs Δ behind (default 40 ms, more
than the worst-case real path through the controller). Every prefill-to-decode
message then arrives before it is due, at any simulated bandwidth and in
either direction between hosts. All timestamps a decode worker reports are in
this lagged time, so TTFT and TPOT come out as if the control plane were
instantaneous.

This is "run prefill first, then decode" reduced from a whole run to 40 ms,
which keeps backpressure live.

### The trade-off made by the decode lag (D8)

The lag buys exactness in the forward direction (prefill to decode) by giving
it up in the backward direction (decode to prefill). This is a choice, not a
free win.

| | Without lag | With lag Δ = 40 ms |
|---|---|---|
| Handoff timing, prefill to decode | Exact only when the simulated transfer takes longer than the real one-way delay (about 17 ms). Faster links are silently stretched to 17 ms. | Exact at every simulated bandwidth and latency. |
| Backpressure, decode to prefill | Late by up to about 17 ms. | Late by up to about Δ + 17 ms = 57 ms. |

Why we accept it:

- The forward path is on every request's critical path and sets TTFT-to-second
  -token and TPOT directly. The fast-link regime it protects (RDMA-class
  bandwidth, short prompts) is one we explicitly want to sweep.
- The backward path carries one signal: "this transfer completed, release the
  payload". It changes behaviour only while a prefill worker is stalled at
  `MAX_PENDING_SENDS`, which happens under sustained overload, where latencies
  are already far past the SLO and 57 ms is small against them.

What it costs, concretely: under overload a prefill worker resumes up to 57 ms
later than it would with instant feedback, so prefill queueing delay (and TTFT)
in that regime is slightly overstated. Runs that never reach the cap are
unaffected.

How it stays visible: every late delivery is counted, with its lateness, and
written with the run's results, together with Δ. A run whose late count is
zero has no artifact from this trade-off. Δ is a parameter; setting it to zero
gives the "without lag" column.

## 6. Components

New code lives in a `sim/` package and one TPU adapter file.

- **Link model.** Bandwidth and latency per link class, the rank-to-host map,
  and the transfer-time formula of section 4.
- **`sim/link.py`: link model.** Bandwidth and latency per link class, the
  rank-to-host map, the lag and lead, and the transfer-time formula of
  section 4.
- **`sim/client.py`: `SimClient`.** One object that a worker receives in place
  of both `ControlClient` and the `transfer` module.
  - As control client it stamps every outgoing message with `deliver_t` (the
    sender's clock), holds inbound messages until due, and reports each late
    arrival to the controller as `SIM_LATE`.
  - As transport it has the interface of `transfer.py`. The time `HANDOFF`
    left the prefill worker is the send-posted time, so no extra message is
    needed in that direction. `recv_kv_async` computes `done_t`, returns a view
    of a pre-generated synthetic cache and a handle that completes at
    `done_t`, and sends `KV_DONE` to the source so its send handle completes
    too.
  - Its clock is wall time minus the worker's lag (Δ for decode workers, zero
    for prefill and colocated workers).
- **TPU engine adapter (`sim/tpu.py`).** Presents `prefill_batch`, `admit`,
  `decode_step`, the slot-batch queries and the handoff operations of D10 on
  top of `backends/tpu/engine.py`, with continuous batching (D9). Every call
  returns when the chip has finished, so timing needs no separate wait. The
  same adapter serves the calculator's measurement script. Its module is also
  the TPU-side entry point: it starts one worker thread per TPU rank.
- **Driver.** The existing `scripts/run_experiment.py`, with flags
  `--sim-intra GBPS MS`, `--sim-inter GBPS MS`, `--sim-lag-ms`, `--sim-lead-ms`.
  Giving `--sim-intra` turns simulation on. Output is the usual results file;
  its header config gains a `sim` entry with the parameters and the late
  counts per message type. No new output format.
- **Cross-host launch (`scripts/run_cross_host.sh`).** A script on the GPU host copies the code to the TPU
  host, checks clock sync on both, forwards the control port over SSH, starts
  the TPU-side workers, then runs the driver with the remote ranks named.
  The TPU host needs PyTorch importable (CPU only) because the shared worker
  and prompt code import it; it is installed under `~/andrew`, not system-wide.

## 7. Message flow for one request (prefill on host A, decode on host B)

1. Controller sends `REQ_META` early; the prefill worker releases it at
   `arrival_t`.
2. Prefill runs, packs the cache, sends `HANDOFF` (existing message), then
   posts the send; the transport announces `send_posted_t`.
3. The decode client releases `HANDOFF` when the decode clock reaches the time
   it was sent. When a slot is free the worker posts the receive.
4. The transport computes `done_t`, reports it back to the prefill worker, and
   completes the receive handle when the decode clock reaches `done_t`.
5. Decode admits and generates; `ADMITTED` and `DONE` carry decode-clock
   timestamps to the controller, where latency does not matter.

## 8. Changes to existing files

Kept to these, each behaviour-preserving when simulation is off:

Done:

- `system/worker.py`: the three loops take the transport and a clock as
  arguments (defaults: the `transfer` module and `time.time`) and read time
  through the clock; `run_worker` accepts `sim` and, when given, substitutes
  `SimClient`. No logic changed.
- `system/controller.py`: relays any message carrying `to` (before, only
  `HANDOFF` was relayed); can dispatch `dispatch_lead_s` ahead of arrival
  (default zero) and sets `deliver_t` on `REQ_META`; tallies `SIM_LATE`.
- `scripts/run_experiment.py`: the simulation flags, the `sim` config entry,
  and passing `sim` to the workers and the lead to the controller.

Done with the TPU adapter:

- `system/engine.py`: `Engine.synchronize()`, the wait for the device that the
  prefill loop does today with a direct torch call.
- `system/worker.py`: the prefill loop calls `engine.synchronize()` instead;
  `run_worker` passes the engine's handoff backend (D10) to `SimClient`.
- `scripts/run_experiment.py`: `--sim-remote`, naming the remote ranks, which fills the
  host map; the NCCL warm-up between prefill and decode ranks is skipped when
  the handoff is simulated, since no NCCL transfer happens.
- `backends/tpu/engine.py`: no change.

`transfer.py`, `system/comms.py`, `system/metrics.py`, and the GPU kernels are
not modified.

## 9. Validation

Because same-node handoffs are simulated too (D5), the simulator can be checked
against the real thing on the four A100s. The TPU adapter will be checked
separately against `replay.py` on single-chip prefill and decode step times.

### Result (2026-11-22, commit `20b5fc1`)

The simulator reproduces real NCCL runs on 1P/3D, 2P/2D and 3P/1D. TPOT,
throughput and SLO attainment agree within run-to-run noise everywhere except
the two cases explained below. Both come from one thing the simulator leaves
out by design: the work NCCL does on the prefill GPU.

Setup: `flash2` engine, 16 slots per decoder, seed 1234, four NCCL channels,
existing `chat`, `summarize` and `extract` traces, output read from the
standard results files. Real NCCL was timed with receives preposted (30
transfers each of 106, 243 and 590 MB: 1.41, 3.03, 7.14 ms), which fits
674 Gbit/s plus 0.145 ms, so simulated runs used `--sim-intra 674 0.145`.

    torchrun --standalone --nproc_per_node=4 -m scripts.run_experiment \
      --engine flash2 --max-slots 16 --seed 1234 --prefill 0,1 --decode 2,3 \
      --trace chat --rates 8 16 --n-requests 128 [--sim-intra 674 0.145]

Each cell is real / simulated. Times in ms. "Real repeat" is the spread between
two identical real runs, the yardstick for noise.

| Workload | Placement | TTFT p50 | TTFT p90 | TPOT p50 | TPOT p90 | tok/s | SLO % |
|---|---|---|---|---|---|---|---|
| chat 8/s | 1P/3D | 53.7 / 52.6 | 146.0 / 145.2 | 14.09 / 14.07 | 14.42 / 14.38 | 1457 / 1457 | 100 / 100 |
| chat 8/s | 2P/2D | 51.4 / 51.4 | 64.3 / 64.3 | 14.68 / 14.67 | 14.90 / 14.88 | 1453 / 1452 | 100 / 100 |
| chat 8/s | 3P/1D | 51.3 / **55.6** | 64.3 / 64.7 | 38.42 / 38.13 | 54.36 / 54.19 | 999 / 1000 | 100 / 100 |
| chat 16/s | 1P/3D | 398.0 / **281.5** | 518.2 / **450.9** | 15.03 / 15.61 | 15.37 / 16.03 | 2378 / 2379 | 13.3 / **24.2** |
| chat 16/s | 2P/2D | 56.4 / 56.2 | 543.6 / 605.1 | 25.28 / 25.24 | 29.51 / 29.09 | 1893 / 1894 | 75.0 / 75.0 |
| chat 16/s | 3P/1D | 52.0 / 51.9 | 5154 / 5198 | 56.68 / 56.48 | 59.54 / 59.20 | 1035 / 1036 | 62.5 / 62.5 |
| summarize 8/s | 1P/3D | 640.1 / 602.1 | 1029 / 962 | 14.05 / 14.03 | 14.13 / 14.11 | 681 / 688 | 28.1 / 31.2 |
| summarize 8/s | 2P/2D | 103.0 / 103.0 | 171.0 / 168.5 | 14.92 / 14.89 | 15.08 / 15.08 | 755 / 756 | 100 / 100 |
| summarize 8/s | 3P/1D | 102.4 / 102.0 | 123.0 / 118.8 | 16.97 / 16.79 | 19.82 / 19.73 | 750 / 750 | 100 / 100 |
| extract 6/s | 1P/3D | 4632 / 4603 | 8231 / 8186 | 13.73 / 13.72 | 13.75 / 13.76 | 90 / 91 | 14.1 / 14.1 |
| extract 6/s | 2P/2D | 709.1 / 692.9 | 1067 / 1052 | 14.52 / 14.40 | 14.83 / 14.66 | 168 / 169 | 90.6 / 92.2 |
| extract 6/s | 3P/1D | 265.1 / 265.0 | 454.0 / 450.8 | 15.92 / 15.71 | 16.56 / 16.18 | 178 / 178 | 100 / 100 |

Real repeat (chat only, six pairs): TTFT p50 within 3.3%, TTFT p90 within
3.7%, TPOT within 0.4%, throughput within 0.3%, SLO within 0.8 points.

Simulated against real, leaving out the bold cells and summarize 1P/3D (a
milder instance of deviation 1 below: TTFT p50 5.9% low, SLO 3.1 points high):
TTFT p50 within 2.3%, TPOT within 2.3%, throughput within 0.5%, SLO within 1.6
points. TTFT p90 is within 3.5% except chat 16/s 2P/2D (11%), an overloaded
case with a steep tail. The overloaded 3P/1D chat runs, where prefill stalls at
`MAX_PENDING_SENDS` and the decode-lag trade-off applies, match within 1%.

### The two deviations, and why

Both are the device-side work of NCCL on the prefill GPU, which section 4
lists as not modelled. They have opposite signs.

1. **A saturated single prefill GPU (bold, 1P/3D at chat 16/s; milder in
   summarize 1P/3D).** In the real run a prefill that overlaps an NCCL send
   runs slower: median 52.0 ms with one send in flight, 55.1 ms with two. In
   the simulated run it is 52.0 ms regardless. One GPU at 16 req/s is 83% busy
   at 52 ms and about 87% at the real mean, and queueing near saturation
   amplifies that: median wait for the prefill GPU is 345 ms real against
   229 ms simulated. Requests then reach the decoders sooner and wait longer
   there (141 against 78 ms), so throughput and TPOT barely move. The simulator
   is optimistic about TTFT here.
2. **An idle prefill GPU (bold, 3P/1D at chat 8/s).** A 722-token prefill on
   an A100 takes about 50 ms or about 64 ms; on a GPU that sits idle between
   prefills roughly a third to a half land in the slow mode (12 to 17 of 40 in
   a standalone test with no transfer at all). In the real 3P/1D run, unsent
   NCCL payloads waiting for a decode slot keep the prefill GPUs at 100%
   utilisation, and after the first few seconds 0 of 98 prefills were slow. In
   the simulated run those GPUs sit at 18% utilisation and 50 of 98 were slow.
   The simulator is pessimistic by up to 13 ms on TTFT p50 here; p90 is
   unchanged because the real run also has slow prefills at its start.

Neither is a timing error in the interposition: with the prefill GPU neither
saturated nor idled by the difference, every metric matches. For a cross-node
link they are also not something to reproduce, since NVLink-specific kernel
behaviour would not carry over to a network transfer.

### Checks on the mechanisms

- **Dispatch lead and decode lag (D7, D8).** Chat runs repeated with
  `--sim-lag-ms 0 --sim-lead-ms 0` agree with the default (40 ms lag, 100 ms
  lead) within the noise above in all six cases, apart from the idle-GPU mode
  mix in 3P/1D at 8/s (TTFT p50 64.0 against 55.6 ms).
- **Late deliveries.** With the defaults, no `REQ_META` or `HANDOFF` was ever
  late. `KV_DONE` was late on every transfer, by up to 80 to 120 ms, as
  expected when the simulated transfer (1.5 ms) is shorter than the lag; it
  changed no metric, including in the stalled 3P/1D runs. With lag and lead at
  zero, `REQ_META` and `HANDOFF` arrived up to 40 ms and 25 ms late even on one
  host, because the controller shares a Python process with rank 0's worker.
  The lag and lead remove that too.
- **Unit tests.** `python -m unittest sim.test_sim` covers the link formula,
  hold-until-due, ordering, late reporting, the lag, and the rendezvous start
  rule.

### Across hosts (2026-11-22)

    source ~/andrew/gpu_env.sh
    scripts/run_cross_host.sh 2 "2:prefill:0 3:prefill:1" --prefill 2,3 --decode 0,1 \
        --trace chat --rate 16 --n-requests 128 --max-slots 16 --engine flash2 \
        --sim-intra 674 0.145 --sim-inter 100 0.05

Twelve runs with workers on both hosts: TPU prefill into GPU decode, GPU
prefill into TPU decode, prefill split across both hosts, two cross-host
links (100 Gbit/s plus 0.05 ms, 10 Gbit/s plus 1 ms), all three workloads.
Results and the comparison with the calculator are in `CALCULATOR.md`,
section 9. What they show about the mechanisms of section 5:

- **Forward path.** Across about 1,300 requests no `REQ_META` was late, and
  one `HANDOFF` was late (by 22 ms), although every one of them crossed the
  real 17 ms link. The dispatch lead and decode lag hide the real link as
  designed, including when prefill is split across the two hosts.
- **Backward path.** `KV_DONE` was late on nearly every transfer, by up to
  127 ms, as the decode-lag trade-off predicts. Its effect is visible only in
  the overloaded GPU-prefill, two-TPU-decoder run, where prefill stalls at the
  cap: TTFT p90 is 1278 ms against the calculator's 1076 ms.
- **Clocks.** The launcher checks each host's offset from its time source and
  refuses to run above 0.5 ms; every run passed.

The TPU decodes at a fixed batch of the slot limit (D9): a chat step takes
29.8 ms whether 1 or 16 rows are active, against 12.9 to 14.7 ms on an A100.
Extract at 16 slots does not fit in a v6e chip's memory; 8 slots does.

## 10. Potential explorations (not in the default design)

- **Receive buffer.** Let KV stream to the decode host before a slot is free
  and admit from the buffer. With rendezvous (D4) a decode slot sits reserved
  for the whole transfer, which is costly on slow links. Design questions:
  buffer capacity and where it lives (host or device memory), what backpressure
  becomes when the buffer is full, and admission order.
- **Other sharing disciplines.** A fair-share link, or one pipe for both
  directions, as the single SSH stream between our hosts behaves.
- **Pipelined transfer.** Per-layer chunks so decode could begin before the
  whole cache lands.
- **Device-side transfer cost.** A sender-side or receiver-side slowdown while
  a transfer is in flight, if a target transport is known to share the
  accelerator with compute the way NCCL does (section 9).

## 11. Open items

- Default values for the two link classes in the first experiment sweep.
