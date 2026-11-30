# Workload experiments: plan

Three follow-up experiments on the workloads in `workloads.md`. They will run one after another in a single agent
session on the 4×A100 host. This document is the plan; a handoff will be written from it.

| # | Experiment | Folder | Status | GPU estimate |
|---|---|---|---|---|
| 5 | Burstiness (CV sweep), p90 TTFT vs p90 TPOT | `experiments/05-burstiness/` | planned (below) | 4–5 h |
| 6 | Multi-turn conversations: 3 KV policies × 4 layouts, goodput and KV memory | `experiments/06-multiturn/` | planned (below) | ~1 h gates + 4–5 h runs; ~10 agent-h code (CPU, in parallel with exp. 5) |
| 7 | Azure 2024 trace: cost of a slow (3 min) layout readjustment vs a per-window upper bound | `experiments/07-readjust/` | planned (below) | ~5 h runs + ~20 min gates; data prep on CPU in parallel with exp. 5 |
| 6b | Multi-turn with conversation shapes matched to workloads A/B/C, finer goodput | `experiments/06b-multiturn-shapes/` | planned (below; handoff `HANDOFF-6b.md`) | ~10 h runs + ~0.5 h gates (+~2 h optional) |
| 5b | Workload B goodput vs CV: does the optimal layout switch from 2P2D to coloc? | `experiments/05b-goodput-cv/` | planned (below; handoff `HANDOFF-5b.md`) | ~2.5 h (cap 3.5 h) |

Shared setup, as in experiment 4 (`experiments/04-workload-split-flash2/HANDOFF.md` §1–2):
- Qwen3-8B in bf16 on 4 GPUs, `flash2` engine, `NCCL_MAX_P2P_NCHANNELS=4`.
- 64 decode slots, max sequence length 2048, prefill batch 1, no chunked prefill.
- TTFT SLO from `slo.py`; TPOT SLO 26 ms.
- Same host, venv and Transformers 4.51.3 overlay, and the same rules for sharing the GPUs.
- Never modify `system/`, `scripts/`, `transfer.py` or `constants.py`.

---

## Experiment 5: burstiness

**Question.** How does each layout's tail latency change with burstiness, at a fixed mean rate, for the three
workload regimes?

**Deliverable.** One figure per workload. Each figure plots p90 TTFT (y, log scale) against p90 TPOT (x):
- one color per layout;
- one point per CV, joined in CV order and labelled with the CV;
- dashed lines at the TTFT and TPOT SLOs;
- unstable cells drawn as a hollow marker at the plot edge with the label "unstable".

There is also a companion panel per workload: attainment vs CV for each layout.

### Grid

- 3 workloads × 4 layouts (1P3D, 2P2D, 3P1D, coloc) × 5 CVs {0.5, 1, 2, 4, 8}.
- One seed (1234).
- Unstable cells run at CV 1 only (see "Unstable cells").

| | ISL | OSL | Rate (req/s) | Duration | n = ⌈rate·duration⌉ | TTFT SLO |
|---|---|---|---|---|---|---|
| A | 576 | 1472 | 5.0 | 400 s | 2000 | 171 ms |
| B | 1728 | 320 | 8.5 | 240 s | 2040 | 443 ms |
| C | 1984 | 64 | 11.5 | 180 s | 2070 | 509 ms |

The durations are longer than in `workloads.md` (180/60/60 s) so that each run has about 2,000 requests. With bursty
arrivals, the relative noise in load over a window is about CV/√n. At the old lengths that was 13–18% at CV 4 and
27–35% at CV 8, so a single seed would mostly measure where the bursts happened to land.

### Arrivals

- Gaps between arrivals are gamma distributed with mean 1/rate, shape k = 1/CV² and scale = CV²/rate.
  Use `numpy.random.default_rng(1234).gamma(k, scale, n)`, then take the cumulative sum.
- At CV = 1, use exactly the `random.Random(1234)` / `expovariate` code from `workloads.md` instead.
- Normalize every schedule so the last arrival is at exactly n/rate:
  - multiply all arrival times by (n/rate) / t_last;
  - this keeps the CV of the gaps and removes run-to-run noise in the mean rate, so every CV sees the same realized
    offered rate;
  - at CV = 1, this changes `workloads.md`'s arrival times only by a constant factor close to 1 (record the factor).
- Write the schedule into the trace file as `arrival_s` per row, which the controller replays
  (`system/controller.py:30`). Use one trace file per (workload, CV):
  `experiments/05-burstiness/traces/{A,B,C}_cv{cv}.jsonl`, with fields `rid, prompt_len, output_len, arrival_s`.
- Record each run's realized gap CV in its header, as a check.

### Run rules

- **No early stop and no ladder stop.** Every request is dispatched and every run drains to completion. Keep the
  180 s no-progress drain timeout, as a detector for hangs only.
- **Arrival time is the scheduled time**, `t0 + arrival_s`, not the moment the dispatcher wakes. At CV 8, many
  requests arrive at nearly the same instant. Any dispatch lag is then counted in TTFT rather than hidden.
- **Metrics** are computed over all n requests with no warmup excluded. They match experiment 4's definitions:
  - TPOT excludes the first token;
  - on disaggregated layouts, waiting for a decode slot counts toward TPOT.

  Record per run:
  - p50, p90 and p99 of TTFT and TPOT;
  - joint attainment at (TTFT SLO, 26 ms);
  - realized offered rate and gap CV;
  - time from the last arrival to the last completion (drain time);
  - mean decode batch;
  - the utilization meters from experiment 4's `run.py`.

### Unstable cells

At these rates, some layouts can't keep up with the mean rate. Their queue then grows for the whole run, so p90 TTFT
reflects the run length rather than steady-state latency. This is a property of the mean rate, so it holds at every
CV.

Predicted from experiment 4's goodput at 26 ms (`tpot26/goodput.csv`), with the rate where attainment collapses:

| Cell | Offered | Exp. 4 goodput / collapse | Prediction |
|---|---|---|---|
| A 2P2D | 5.0 | 3.8 / 4.1 (TPOT) | unstable |
| A 3P1D | 5.0 | 1.7 / 1.9 (TPOT) | unstable |
| B 1P3D | 8.5 | 5.9 / 6.6 (TTFT, 5.6% at 6.6) | unstable |
| B 3P1D | 8.5 | 5.8 / 6.0 (TPOT); 1 decode GPU ≈ 8 req/s | borderline |
| C 1P3D | 11.5 | 5.1 / 5.8 (TTFT) | unstable |
| others (7 cells) | | goodput ≥ offered, or failing on SLOs while stable (C coloc) | stable |

Rule, applied at run time:
- Within each (layout, workload), run CV = 1 first.
- Classify the cell as unstable if both of these hold:
  - median TTFT of the last quarter of arrivals > 3× median TTFT of the second quarter;
  - drain time > 0.25 × duration.
- If it is unstable, skip the other CVs. This works like the ladder stop in `run.py`.
- Log the decision in `PROGRESS.md`. If it disagrees with the prediction table, say so.
- The CV 1 run of an unstable cell is still kept and reported (attainment, utilization). It appears on the figure only
  as an "unstable" marker.

A cell that is stable at CV 1 runs all CVs, even if a CV 8 burst makes one run look overloaded. Those runs drain and
are plotted normally.

### Code (`experiments/05-burstiness/`)

- `make_traces.py`: writes the 15 trace files, plus `arrivals.json` with the normalization factor and realized CV for
  each.
- `run.py`: copied from `04/run.py`. Changes:
  - accept traces with `arrival_s` (keep the constant ISL and ISL + OSL = 2048 assertions);
  - add `cv` and a hash of the arrival schedule to the config and to `MATCH_KEYS`;
  - early stop off (`fail_frac` None disables it);
  - replace the ladder stop with the instability rule above;
  - set arrival time to `t0 + arrival_s` in `EarlyStopController._dispatch_loop`;
  - run tag `{layout}_{A|B|C}_cv{cv}`, with results in `raw/cv/`;
  - CV order within an entry: 1, 0.5, 2, 4, 8.

  Keep `find_result`'s rule that a new run never overwrites an existing result file; a different config gets the next
  `_vN` tag.
- `stage.py`: only `cv` and `analyze`. There is one torchrun launch per layout, covering all three workloads. Launch
  order: 1P3D, 2P2D, coloc, 3P1D. Keep 04's detached launcher, resume behavior and `PROGRESS.md` logging.
- `analyze.py`: writes `cv.csv` (one row per run) and the figures `p90_{A,B,C}.{png,pdf}`, `p90_all.{png,pdf}` (three
  panels) and `attainment_cv.{png,pdf}`.

### Steps

1. **Port (no GPU).** Write the code above. `make_traces.py` must report a realized gap CV within 10% of target for
   CV ≤ 4. For CV 8 with n ≈ 2000, the realized value can be noticeably below 8; record it, and don't regenerate to
   force it. Then run `stage.py cv --dry`, which should list 60 runs.
2. **Gates (about 20 min).**
   - `check_engine --engine flash2` passes.
   - Smoke test: 2P2D on B at CV 4, cut to 60 s with suffix `_smoke`. The header must show `engine=flash2`,
     `nccl_max_p2p_nchannels=4` and `cv=4`, and the run must complete with no early stop.
   - Dispatch lag: p99 of (actual dispatch − scheduled arrival) under 5 ms. Report the maximum.
3. **Runs (about 3.7 h).** `stage.py cv`.
4. **Analyze and write up.** `results.md` should include:
   - the figures;
   - a table of p90 TTFT and p90 TPOT and attainment per (workload, layout, CV);
   - the instability decisions compared with the prediction table;
   - one paragraph per workload on how the layout ranking changes with CV.

### Estimate

Per run: duration + output tail (OSL × about 25 ms) + about 30 s between runs. Unstable cells add drain time:
backlog ≈ (offered − capacity) × duration, then cleared at capacity.

| | Stable cells × 5 CVs | Unstable cells, CV 1 only | Total |
|---|---|---|---|
| A | 2 × 5 × ~7.8 min = 78 min | 2P2D ~10 min, 3P1D ~19 min | ~107 min |
| B | 2 × 5 × ~4.6 min = 46 min | 1P3D ~6 min, 3P1D ~5 min | ~57 min |
| C | 3 × 5 × ~3.5 min = 53 min | 1P3D ~7 min | ~60 min |

- Runs: about 3.7 h.
- Launch overhead: 4 launches × about 3 min.
- Gates: about 20 min.
- **Total: about 4.3 h; budget 5 h.**

If B 3P1D turns out stable, it adds about 20 min.

### Done when

- 7 stable cells × 5 CVs and 5 unstable cells × CV 1 are complete, with every request finished and no drain timeouts.
- Every header shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, the frozen `model_revision`, one `source_sha256`, and
  the `cv` and arrival hash.
- `cv.csv`, the figures, `results.md` and `PROGRESS.md` are committed. `raw/` is not committed.

### Risks

- **Dispatch lag at CV 8.** Single bursts can bring hundreds of requests within a few ms. The arrival-time fix makes
  any lag count in TTFT. If the dispatch-lag gate fails, stop and report rather than tuning the dispatcher.
- **A 1P3D is at about 0.9 of its goodput** (5.0 vs 5.6). At CV 4–8 it may take long to drain. That is expected, not
  unstable.
- **CV 8 with about 2,000 requests is still only a few large bursts.** Read its points as indicative.

---

## Experiment 6: multi-turn conversations

**Question.** In a multi-turn chat, each turn's prompt is the whole history so far. Where should the history's KV live
between turns, and what does each choice cost?
- in goodput;
- in KV memory, both on each GPU and on the transfer link.

The experiment compares three KV policies on each of the four layouts.

### Policies

Prefill and decode are "P" and "D" below.

| Policy | Disaggregated (1P3D, 2P2D, 3P1D) | Colocated |
|---|---|---|
| **R**: recompute | No KV kept. Every turn prefills the whole history on any P (round robin), then sends it to D. | Every turn prefills the whole history. |
| **BF**: back and forth | When a turn ends, D sends the conversation's KV back to its home P, which stores it. Next turn, the home P prefills only the new tokens on top of it, then sends the full KV to D. | The KV stays in a store on the same GPU. Next turn prefills only the new tokens and re-admits. |
| **PK**: P keeps a copy | The home P keeps its own copy after sending. D's copy is dropped when the turn ends. Next turn, P prefills the previous output plus the new message on top of its copy. | Same as BF: there is no remote side, so both policies reduce to "keep it local". |

Colocated has two distinct series, R and local cache. In the comparison grids, its local-cache result is shown in both
the BF and PK columns and marked as identical.

What each policy stores and moves, per turn after the first:

| | Prefilled tokens | KV moved | Where the KV is stored, and when |
|---|---|---|---|
| R | whole history | P→D: history | nowhere between turns |
| BF | 129 (last output token + user message) | P→D: history; D→P: history + output | home P, during think time only |
| PK | 320 (output + user message) | P→D: history | home P, during decode **and** think time, so P and D hold the KV at the same time while D decodes |

Why BF prefills 129 tokens and not 128: the last generated token's KV is never written by decode, so it is prefilled
along with the new message.

The expected trade-off:
- BF saves the most prefill, but doubles traffic on the link and adds a return step before the next turn.
- PK prefills more but sends nothing back, and it holds more memory on P.
- R uses no memory between turns and prefills the most.

### Workload

Everything is fixed and deterministic, in the style of `workloads.md`, so the results are easy to read.

**Conversation shape.**
- First prompt 640 tokens.
- 4 turns, each with 192 output tokens. Turns 2–4 add a 128-token user message.
- Prompt lengths per turn: 640, 960, 1280 and 1600.
- The final context is 1792 tokens, which is at most 2048.

**Arrivals.**
- New conversations arrive as a Poisson process at rate λ (the swept variable), seed 1234, generated with the
  `workloads.md` code.
- Conversations arrive for 240 s; n_conv = ⌈240·λ⌉.
- A turn arrives a think time after the previous turn finishes. Think time is exponential with a 3 s mean, from a
  separate RNG seeded 1235, drawn in (conversation, turn) order.
- A conversation lasts about 30 s.

**Content.** Prompts are random token ids, as before. Generated tokens are not fed back as next-turn content. Only
lengths and KV shapes matter for timing.

**Routing.**
- Each conversation gets a home P at its first turn (round robin over P ranks).
- Its decode GPU is chosen round robin per turn.
- Colocated: the conversation sticks to one GPU (round robin at its first turn).
- R uses round robin per turn on both sides.

### KV store and memory budget

- One store per GPU that stores KV: P ranks for BF and PK, every rank for colocated local cache.
- It is an LRU keyed by conversation, with a byte budget. Budget = free memory after engine setup and warmup, minus
  2 GiB headroom. Record the budget in the header. Rough sizes:
  - KV is 144 KiB per token, so a 1600-token conversation is about 0.23 GB;
  - P ranks: about 20 GB, roughly 85 conversations;
  - colocated GPUs: about 4 GB, roughly 17 conversations, because the 64 slots already take 18 GiB.
- A conversation's KV is dropped after its last turn.
- If the store is full, evict the least recently used conversation. A turn whose KV was evicted, or hasn't arrived
  yet, falls back to a full prefill. Record it as a miss. A turn never waits for a return transfer: if the KV isn't
  stored at prefill time, it's a miss.

  On colocated, store pressure is part of the result: it is a real disadvantage of colocation.

### Metrics and scoring

**Per turn.**
- TTFT is measured from the turn's arrival. Its SLO is `slo.slos(prompt_len)` for the whole history, the same for
  every policy and layout, so caching shows up as easier SLOs to meet.
- TPOT SLO is 26 ms, with experiment 4's definition: waiting for a decode slot counts.
- Record per turn: conversation id, turn index, prompt length, tokens actually prefilled, store hit or miss, and
  forward and return transfer times.

**Goodput.** The highest λ at which at least 90% of scored turns meet both SLOs. Also report:
- turns per second;
- output tokens per second;
- the share of conversations whose 4 turns all pass.

**Warmup.** Score only conversations whose first turn arrives in [30 s, 240 s].

This is a deliberate difference from experiment 4. Conversations take about 30 s to fill up, so the first 30 s carry
only first turns. Record unscored turns too, so they can be checked.

**KV memory.** On each rank, sample every 100 ms (it's just bookkeeping, no GPU sync):
- decode-active KV: the sum over active rows of their length × 144 KiB;
- stored KV: store bytes;
- in-flight KV: payloads waiting to be sent or being received, in both directions.

Also record:
- peak and mean of each, per rank;
- store hits, misses and evictions;
- bytes moved P→D and D→P.

### Figures (`analyze.py`)

1. `goodput_grid`: goodput as a 4 × 3 grid (layout × policy). It is a heatmap with the numbers written in. The
   colocated row is labelled R, then local, then local.
2. `attainment_vs_rate`: one panel per layout, with one curve per policy.
3. `kv_memory`: at each series' highest passing rate, peak KV memory as stacked bars (decode-active, stored,
   in-flight), split into P ranks and D ranks.
4. `kv_traffic`: GB per turn moved P→D and D→P, per (layout, policy).

Plus `mt.csv`, one row per run.

### Code (`experiments/06-multiturn/`): minimal and readable

Each file should make sense on its own. Policy is the only switch. Copy from `system/` and trim instead of importing
and patching, and leave `system/`, `transfer.py` and `constants.py` untouched.

| File | Contents | Target size |
|---|---|---|
| `conversations.py` | Conversation shape, arrival and think-time generation, tokens to prefill per policy. Pure Python. | ~80 lines |
| `kvstore.py` | LRU store with a byte budget, hit/miss/evict counters, and memory sampling. | ~80 lines |
| `controller_mt.py` | Subclass of `system.controller.Controller`: next turn on DONE plus think time, routing, per-turn records. Control port as a parameter. | ~150 lines |
| `worker_mt.py` | P, D and mixed loops copied from `system/worker.py` with the policy steps added (store, delta prefill, extract from decode batch, return send and receive). | ~300 lines |
| `run.py` | Copied and trimmed from `04/run.py`: one launch per (layout, policy) runs a rate ladder. | ~200 lines |
| `stage.py`, `analyze.py` | Launches, ladders, the figures above. | |
| `test_cpu.py` | CPU tests: conversations, kvstore, controller with fake workers, and a 4-process gloo run of the full protocol with a fake engine. | |
| `test_gpu.py` | GPU gates (see Steps). | |

**Mechanisms. These are the only real engine-level additions.**
- **Delta prefill.** `engine.prefill(new_tokens, cache=stored)` already exists for chunked prefill. It appends to the
  stored `DynamicCache` in place, and that cache is then packed and sent as usual.
- **Extract from the decode batch.** Copy `kv[layer, :, slot, :, :length]` out of the decode storage before the slot is
  freed, the reverse of `DecodeBatch.admit` in `system/fast.py`. Colocated local cache uses the same function.
- **Return transfer (BF).**
  - D packs the extracted KV and sends it to the home P on a **second process group**,
    `RET = dist.new_group([0, 1, 2, 3])`, created on every rank right after `init_transfer_group`.
  - Metadata goes first over the control plane (`KV_RETURN`: conversation id, length, source rank), as in the
    existing handoff.
  - P posts the receive between prefills and moves the KV into its store when the receive completes.
  - Why a second group: all P→D sends share one NCCL communicator, which runs operations in order on one stream per
    GPU. With returns on the same communicator, D's "send X back" and P's "send Y" each wait on the other's
    second-queued operation, which is a deadlock. Prefill sends also routinely sit unmatched while D has no free slot.
    A separate group has its own communicator and stream.
- Transfer helpers are passed into the worker loops, rather than calling `transfer.py` directly. The CPU tests can
  then swap in gloo with CPU tensors.

### Developing while other experiments are running

The implementation is done by a separate subagent while experiment 5 (and later 7) runs. Rules:

- **Work in a git worktree** on branch `jan/06-multiturn` (`git worktree add ../dynamic-disagg-mt jan/06-multiturn`).
  Never touch the experiment's working tree or commit to its branch. Merge into `jan/workload-experiments` after the
  GPU gates pass.
- **No GPU use at all** while a run is live. Even small tests take memory and SMs, and running experiments hold about
  34 of the 39.5 GiB per GPU. Never set `CUDA_VISIBLE_DEVICES`, and never import code that initializes CUDA. All
  development uses CPU tests.
- **No port collisions.** The live run uses controller port 29610 and torchrun master port 29620. Tests use port 29710
  for the controller and 29720 for gloo/torchrun, read from `MT_CONTROL_PORT` and `MT_MASTER_PORT`.
- **Keep CPU use low.** The experiments' Python controllers and dispatchers are timing-sensitive. Run tests with
  `nice -n 19` and `OMP_NUM_THREADS=1`, at most 4 processes, no parallel test runners, and no builds.
- **Never kill or signal a process you didn't start.**
- **Limits of the CPU tests.** They can't show the NCCL single-stream deadlock, because gloo doesn't serialize the same
  way, or real timing. Those are covered only by the GPU gates.

### Steps

1. **Code and CPU tests (no GPU, about 10 agent-hours, in the worktree).** `test_cpu.py` must pass:
   - conversation lengths and per-policy prefill counts match the tables above;
   - the store enforces its budget and evicts LRU first;
   - a 4-process gloo run with a fake engine, of every (layout, policy) for 20 conversations, completes with KV
     contents round-tripping exactly;
   - forced store misses fall back to full prefill.
2. **GPU gates (about 1 h, in the first gap between experiments).**
   - `check_engine --engine flash2` passes.
   - Bitwise round trip: prefill → P→D → decode 192 steps → extract → D→P → compare with a reference prefill of the
     same tokens, using the last-output-token detail above. KV must match bit for bit for the transferred part.
   - Delta prefill timing on one GPU: 129 and 320 new tokens on caches of 831/1151/1471 tokens, compared with full
     prefill at 960/1280/1600. Report these. Delta prefill uses the masked SDPA path, not the causal fast path, so
     check that it's actually faster.
   - Deadlock stress: BF on 2P2D at about 1.5× its expected goodput for 120 s, with no hang and all conversations
     finished.
   - Smoke test: one run of each of the 11 series at a low rate for 60 s. Headers must be correct, memory samples must
     be present, and there must be no store misses at the low rate.
3. **Runs (4–5 h).** 11 series (colocated R and local; 1P3D, 2P2D and 3P1D × R, BF and PK), each a ladder with the
   stop rule from experiment 4.
   - Round 1 uses {0.6, 0.8, 1.0, 1.2, 1.4} × predicted λ. The prediction comes from experiment 4's calibration
     (`calibration*.json`, `model.py`): prefill time for the per-policy prefill lengths and decode step at the
     expected batch. Write it to `plans/predicted.json` before launching.
   - Round 2 adds two rates for any series not yet bracketed.
4. **Analyze and write up.** `results.md`: the four figures, a goodput table, the memory and traffic table, store
   statistics, the gate numbers, and one paragraph per layout on which policy wins and why.

### Estimate

- Per run: 240 s of arrivals + about 30 s to finish conversations + about 30 s between runs ≈ 5 min.
- Runs: 11 series × about 6 rates (5 in round 1, ladder stops, plus round 2) ≈ 55–65 runs ≈ **4.5–5.5 h**.
- Launch overhead: 11 launches × about 3 min ≈ 0.5 h.
- Gates: about 1 h.
- **GPU total: about 6–7 h.** Code: about 10 agent-hours, overlapped with experiment 5.

### Risks

- **Delta prefill may not be faster than expected**, because of the masked SDPA path. The gate measures it. If a
  129-token delta takes more than half the time of the full prefill, stop and report before the runs.
- **Store budget on colocated GPUs** is small (about 17 conversations each). At high λ, colocated local cache may miss
  heavily. That is a result, not a bug, but report the miss rate next to goodput.
- **Sticky home P can unbalance load** (BF and PK), because conversations end at different times. Report per-rank
  prefill busy time from the meters. Don't add load balancing.
- **The NCCL deadlock risk is handled by the second process group but only proven by the stress gate.** If the gate
  hangs, stop and ask.

## Experiment 7: real trace and readjustment interval

**Question.** On a real production trace, how much attainment does a layout controller lose by readjusting the P:D
ratio only every 3 min (as NVIDIA Dynamo's SLA planner does by default), compared with an upper bound that switches to
the best layout in every shorter window? The upper bound ignores KV migration, reconfiguration cost and the queue each
window inherits.

**Expectation, decided on purpose.** The Azure 2024 mix shifts mostly over hours:
- the code share per hour ranges from 11% to 63%;
- within 30 min it barely moves beyond sampling noise.

So the gap between 3 min and finer windows is expected to be small. That is an acceptable, honest result. The trace
was chosen for being understandable and real, not for producing a large gap. (The 2023 code trace was rejected because
its arrival gaps, with 73% empty seconds, can't be explained.)

### Trace

**Source: Azure LLM Inference 2024** (DynamoLLM, HPCA'25; CC-BY). The two services are combined:
- code: `https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv`,
  about 690 MB, May 10–16;
- conversation: `…/AzureLLMInferenceTrace_conv_1week.csv`, about 1.1 GB, May 12–18.

Columns: `TIMESTAMP` (µs resolution, UTC), `ContextTokens`, `GeneratedTokens`.

**Merge.** Use only the overlap, 2024-05-12 00:00 to 2024-05-17 00:00 UTC (120 h). Tag each request with its service.
Over the overlap the combined rate is about 79 req/s on average, and 28–147 req/s per hour.

**Data handling.**
- Save the overlap as `experiments/07-readjust/data/azure24_overlap.parquet`, gitignored.
- Record the sha256 of both CSVs in `data/README.md`.
- Never commit the raw data.

**Length scaling by f = 1/4.** The setup stays 2048 × 64 slots, as in experiments 4–6.
- `ISL' = max(1, round(ISL/4))`.
- `OSL' = 1` if `OSL == 1`. These are prefill-only requests (16% of code). They finish on P.
- Otherwise `OSL' = max(2, round(OSL/4))`, so that every other request still decodes.
- If `ISL' + OSL' > 2048`, set `ISL' = 2048 − OSL'`. This affects 0.04% of requests.

Why it's valid: on `flash2`, prefill time is nearly linear in length (35.8 ms at 512 tokens, 69.3 ms at 1024, 133.2 ms
at 2000), and decode work scales with the number of output tokens. So each request's P:D work ratio is roughly kept.

Distortions to report in `results.md`:
- the floor of 2 adds 10% to code's output tokens and 1% to conversation's;
- shorter contexts make decode steps up to about 1.5× cheaper per token (batch 64: 18.3 ms at 512 tokens of context,
  28.4 ms at 1984), so the scaled workload leans somewhat more toward prefill;
- requests under 512 tokens are below the calibrated range (gate 2 measures them).

**SLOs.** TTFT SLO per request = `slo.slos(ISL')`. TPOT SLO = 26 ms.

### Segments and thinning (offline, no GPU)

**Two 30-min segments**, each replayed with a 60 s lead-in: the 60 s of the trace before the segment. Lead-in requests
are served but not scored, so scoring doesn't start on an empty system.

**Thinning.** Keep each request independently with probability p, using a fixed seed (1234). This keeps real time: no
time scaling, no duplication. p is the same for all 4 layouts in a segment, so every layout sees exactly the same
requests.
- With scaled requests, capacity is roughly 50–90 req/s, so p will be fairly large (about 0.5–1).
- A segment that would need p > 1 is not a candidate.

**Predicted best layout per window.** This uses a simple utilization model, used only for ranking, not as a result.
- Inputs: experiment 4's `calibration.json` (prefill p50 by length, interpolated; decode step by (context, batch)).
- For each layout and window, compute prefill utilization ρ_P = Σ prefill time / (number of P GPUs × window).
- Compute decode utilization ρ_D from the output tokens and the decode step at the expected batch.
- For colocated, sum both over 4 GPUs.
- The predicted best layout is the one with the lowest max(ρ_P, ρ_D).

**Segment selection.**
- Candidates: every 30-min window in the overlap, starting on 5-min boundaries, with the required p ≤ 1.
- **Segment 1, "picked":** the candidate with the most changes of predicted best layout between consecutive 60 s
  windows. Ties go to the higher variance of code share at 60 s.
- **Segment 2, "random":** a uniformly random candidate (seed 1234) that doesn't overlap segment 1.
- **p per segment:** chosen so the predicted best fixed layout has peak ρ ≈ 0.85 over the segment. Gate 4 then checks
  it on the GPU.
- Write `segments.json` (start, end, p, predicted per-window best layout, rate and code share per 60 s) and a
  `predicted_timeline.png` per segment. **Commit both before any GPU run**, so the selection is fixed in advance.

**Trace files.** `traces/seg{1,2}.jsonl`, one row per kept request: `rid, prompt_len, output_len, arrival_s, service,
scored`. `arrival_s` is measured from the start of the lead-in, and `scored` is false during the lead-in.

### Runs

- 2 segments × 4 layouts (1P3D, 2P2D, 3P1D, coloc) = 8 runs.
- Each run replays the whole trace file: 31 min of arrivals.
- No early stop, no ladder; every request drains.
- `flash2`, 64 slots, `max_seq` 2048, prefill batch 1, no chunked prefill, 4 NCCL channels.
- Arrival time = `t0 + arrival_s`, as in experiment 5.

**Order.** Within a segment, run the predicted best fixed layout first. It checks the thinning (gate 4). Then run the
other three.

### Analysis

Each scored request belongs to the window containing its arrival time. Window lengths are
W ∈ {15, 30, 60, 120, 180, 300, 600, 1800} s. For each layout ℓ and window w, count pass_w(ℓ) out of n_w requests. N
is the number of scored requests in the segment. All results are joint attainment, the share of N meeting both SLOs.

- **Fixed layout:** static(ℓ) = Σ_w pass_w(ℓ) / N. The best fixed layout is the maximum over ℓ.
- **Upper bound, U(W):** Σ_w max_ℓ pass_w(ℓ) / N.
- **Split-half upper bound, U½(W):** in each window, split the requests randomly into halves A and B (seed 1234).
  Choose ℓ by A and score it on B, then the reverse. This removes the bias of taking the best of 4 noisy estimates,
  which would show a gain even for identical layouts. **Headline numbers use U½.** U is reported alongside it.
- **Lagged controller, L(T)** (Dynamo-like): each window of length T uses the layout that did best in the previous
  window. The first window uses the best fixed layout. T = 180 s is the headline; the other T are reported too.

Reported per segment:
- what fast readjustment adds: U½(15 s) − U½(180 s);
- what lagging costs at 3 min: U½(180 s) − L(180 s);
- total: U½(15 s) − L(180 s);
- the gain of L(180 s) over the best fixed layout.

**Figures** (per segment):
1. `readjust_vs_window`: attainment against W (log x) for U, U½ and L(T = W), with each fixed layout as a horizontal
   line.
2. `timeline`: 60 s windows. The top panel shows rate and code share. The bottom panel shows per-layout attainment and
   the chosen layout, with the predicted best layout drawn on top.
3. A table of p50/p90 TTFT and TPOT and attainment per layout.

Plus `readjust.csv`.

**Caveats to state.** The stitched windows come from separate runs. They ignore:
- the queue and KV state a window inherits from a different layout;
- reconfiguration time;
- KV migration.

So U is an optimistic bound and L is optimistic too. Only differences between them are meaningful.

### Code (`experiments/07-readjust/`)

- `prepare.py` (CPU): download check, merge, length scaling, thinning and the utilization model. It writes `data/`,
  `segments.json`, `traces/` and the predicted timelines.
- `run.py`: copied from experiment 5's `run.py`. Changes:
  - allow different lengths per request (assert ISL + OSL ≤ 2048 instead of = 2048, and drop the constant-ISL
    assertion);
  - per-request TTFT SLO stored in each record;
  - `scored` flag carried into the records;
  - tag `{layout}_seg{k}`.
- `stage.py`: `seg1` and `seg2`. One launch per (segment, layout), in the order above.
- `analyze.py`: the analysis and figures above.

### Steps

1. **Data prep (CPU, while experiment 5 runs).** Follow the "Developing while other experiments are running" rules
   from experiment 6: `nice -n 19`, `OMP_NUM_THREADS=1`, no GPU, low memory.
   - Read the CSVs in chunks; check the host's free RAM first.
   - Run `prepare.py` and commit `segments.json` and the predicted timelines.
2. **Gates (about 20 min, in the GPU gap after experiment 5).**
   - Short-prompt prefill calibration on one GPU: p50 at 64, 128 and 256 tokens. Report it with the 512+ points.
   - Smoke test: 2P2D on the first 3 min of segment 1. Records must carry per-request SLOs and the `scored` flag, and
     there must be no assertion on lengths.
3. **Runs (about 4.5 h).** `stage.py seg1`, then `stage.py seg2`.
4. **Thinning check (gate 4).** It runs as part of step 3: after each segment's first run, the predicted best layout
   should reach 80–95% attainment.
   - If it doesn't, adjust p with the model and rerun that layout, once.
   - If it still misses, keep the result and report it. Don't keep tuning.
5. **Analyze and write up.** `results.md`: figures, the four reported differences per segment, the distortions from
   scaling, and the caveats.

### Estimate

- Per run: 31 min of arrivals + drain + about 1 min ≈ 33 min.
- 8 runs ≈ 4.4 h.
- Possible thinning rerun: up to 2 × 33 min.
- Launch overhead: 8 launches × about 3 min.
- Gates: about 20 min.
- **Total: about 5 h; budget 6 h.**

### Risks

- **The gap may be at the noise level.** That is the expected result and should be reported as it is, with U½ making
  that clear.
- **Predicted and measured best layouts may disagree.** The model ignores interference and queueing. The timeline
  figure shows both. Report it, don't refit.
- **Prefill-only requests (OSL 1) never reach decode.** They load only P. This is real behavior in the trace, so keep
  it.

---

## Experiment 5b: workload B goodput vs CV (2P2D vs coloc)

**Question.** Does the optimal layout for workload B switch from 2P2D to colocated as burstiness rises? Here "optimal"
means the highest sustainable rate at ≥ 90% attainment, not the layout that fails least at a fixed rate.

**Evidence so far:**
- At CV 1, experiment 4 found 2P2D sustains 12.2 req/s against coloc's 9.5.
- In experiment 5, at 8.5 req/s, coloc leads at CV 4 (52 vs 34%; paired bootstrap 95% CI +9 to +27 points).
- But experiment 5 is a fixed-rate comparison, and experiment 4 used 60 s runs. Neither is goodput against CV under
  one method.

**Switch criterion, fixed before any run.** Brackets are a series' (last pass, first fail).
- **Confirmed:** at CV 1, 2P2D's last pass exceeds coloc's first fail, **and** at CV 4 coloc's last pass exceeds 2P2D's
  first fail.
- **Partial:** at one CV the two brackets overlap. Report the interpolated crossings, but don't call it a switch.
- **Refuted:** 2P2D's last pass ≥ coloc's first fail at CV 4, or coloc's last pass ≥ 2P2D's first fail at CV 1.

### Grid

- Workload B: ISL 1728, OSL 320, TTFT SLO 443 ms (`slo.py`), TPOT 26 ms.
- Layouts: coloc and 2P2D.
- CVs: 1, 2, 4. CV 8 is dropped because goodput there is very low and noisy.
- 6 series.
- Setup as in experiment 5: `flash2`, 64 slots, `max_seq` 2048, prefill batch 1, no chunked prefill, 4 NCCL channels.

### Each rate: 2 seeds, 1,000 requests each, pooled

- Every rate is tested on two arrival schedules, seeds 1234 and 2345. Each has n = 1000 requests, and the arrival span
  is 1000/rate seconds.
- Gamma gaps are generated exactly as in experiment 5's `make_traces.py`, scaled so the last arrival is at n/rate. At
  CV 1, use `random.Random(seed).expovariate`.
- The same seeds are used for both layouts and every rate, so comparisons are paired.
- **A rate passes if the pooled attainment of the 2,000 requests is ≥ 90%.** Two independent schedules average out where
  bursts happen to fall better than one schedule twice as long, at the same cost. A fixed n gives every rate the same
  precision.
- **Early exit.** Seed 1234 runs with early stop at more than 20% known failures (`fail_frac` 0.2). If its attainment is
  below 80%, the pool can't reach 90%: the rate fails and seed 2345 is skipped.
- No warmup is excluded, as in experiments 4 and 5.

### Ladder per series

- Start at the center. Step by ±0.15 × center, going up while rates pass and down while they fail, between 0.4× and
  1.6× center.
- Once bracketed, bisect **once**, giving a resolution of 0.075 × center.
- Round rates to 2 significant figures; skip a rate that rounding makes repeat.
- An unbracketed series is reported as a bound.

Centers, from the evidence above:

| | CV 1 | CV 2 | CV 4 |
|---|---:|---:|---:|
| coloc | 9.5 (exp. 4) | 7.5 | 5.0 |
| 2P2D | 12.0 (exp. 4) | 7.5 | 4.0 |

CV 2 and CV 4 are estimated from experiment 5's attainment at 8.5 req/s (CV 2: both 84%; CV 4: 52% / 34%).

### Order, budget and controls

- **Launches, in this order:**
  1. coloc at CV 1 and 4;
  2. 2P2D at CV 1 and 4;
  3. coloc at CV 2;
  4. 2P2D at CV 2.

  The two ends of the switch come first. If time runs out, CV 2 is what's lost.
- **Co-tenancy check.** During every run, sample `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` every
  30 s into the run's log. A run with a foreign process at any sample is rerun once. If that rerun also had one, keep it
  and flag it.
- **Estimate.**
  - Per rate: about 2000/rate seconds of arrivals + 2 × (drain + about 30 s), so about 4–5 min at CV 1 and about
    8–9 min at CV 4. Failing rates take about half.
  - About 4 rates per series ≈ 15 / 19 / 29 min at CV 1 / 2 / 4.
  - 6 series ≈ 2.1 h, plus 4 launches and gates ≈ 0.3 h.
  - **Total: about 2.5 h. Stop starting new rates at 3.5 h.**

### Deliverables

`experiments/05b-goodput-cv/`:
- `results.md` with:
  - the verdict under the switch criterion, stated first;
  - per series, the bracket, the interpolated 90% crossing and the per-seed attainments;
  - the coloc/2P2D goodput ratio per CV;
  - failure causes at the bracketing rates (TTFT only / TPOT only / both);
  - comparison with experiment 4's CV 1 goodput;
  - the co-tenancy log summary;
  - decisions made autonomously.
- Figures:
  - `goodput_cv.png`: goodput against CV for both layouts, with bracket bars and crossings;
  - `attainment_rate.png`: one panel per CV, attainment against rate for both layouts.
- `goodput_cv.csv`: one row per run.

---

## Experiment 6b: multi-turn shapes matched to workloads A, B and C

**Why.** Experiment 6 used one conversation shape (640 / 128 / 192). With 192-token outputs, BF and PK prefill almost the
same amount per turn (129 vs 320 tokens, 26 vs 29–30 ms). The ladder was also coarse: goodput is the last passing rung of
steps 0.2× apart. Together these left 2P2D BF = PK and 1P3D PK > BF unresolved.

6b repeats experiment 6 with three shapes, each matched to one single-turn workload. It also uses a finer ladder.

### Shapes

Each 4-turn conversation contains exactly the unique tokens of one request of its workload:
- first prompt + 3 user messages = ISL;
- the 4 outputs = OSL;
- the final context is exactly 2048.

| Shape | First prompt | User message (turns 2–4) | Output per turn | Prompt lengths per turn | Input / output | BF prefill (turns 2–4) | PK prefill (turns 2–4) |
|---|---:|---:|---:|---|---|---:|---:|
| `mtA` | 384 | 64 | 368 | 384, 816, 1248, 1680 | 576 / 1472 (= A) | 65 | 432 |
| `mtB` | 1536 | 64 | 80 | 1536, 1680, 1824, 1968 | 1728 / 320 (= B) | 65 | 144 |
| `mtC` | 1792 | 64 | 16 | 1792, 1872, 1952, 2032 | 1984 / 64 (= C) | 65 | 80 |

**Expected outcomes:**
- `mtA`: PK recomputes 432 tokens per turn, so it should lose to BF wherever prefill is the bottleneck.
- `mtB`: a modest gap.
- `mtC`: BF ≈ PK, and R pays about 4× the prefill.

**Single-turn comparison.** Under BF and PK, a conversation does about the work of one single-turn request. Comparing
BF/PK goodput (conv/s) with experiment 4's goodput (req/s) at the same ISL and layout shows the cost of multi-turn
structure once KV is kept. Experiment 4's goodput at 26 ms (`tpot26/goodput.csv`):

| | coloc | 1P3D | 2P2D | 3P1D |
|---|---:|---:|---:|---:|
| ISL 576 (A) | 6.64 | 5.59 | 3.84 | 1.74 |
| ISL 1728 (B) | 9.50 | 5.91 | 12.23 | 5.76 |
| ISL 1984 (C) | 10.68 | 5.12 | 12.11 | 18.32 |

### Same as experiment 6

Everything not listed here is unchanged:
- policies, routing and the 11 series per shape (coloc R and coloc local; 1P3D, 2P2D and 3P1D × R, BF and PK);
- KV store and budget rule (including the user decisions in experiment 6's results);
- second process group for returns;
- arrivals for 240 s, Poisson seed 1234, think time 3 s mean (seed 1235);
- scoring window [30 s, 240 s]; per-turn TTFT SLO `slo.slos(prompt_len)`, TPOT 26 ms;
- metrics, memory sampling and the four figures, now per shape.

### Changes

- **Code location.** New folder `experiments/06b-multiturn-shapes/`, copied from `experiments/06-multiturn/`. Experiment
  6's folder and results stay untouched.
  - The shape is a parameter: (FIRST, USER, OUT) by shape name in `conversations.py`, also `orig` = 640/128/192.
  - It is recorded in headers and run tags: `{shape}_{layout}_{policy}_r{rate}`.
  - Remove every hardcoded assumption of 192 / 640 / 128, including the "129 / 320" docstrings and any test constants.
- **Ladder centers.** Per series, center = experiment 6's throughput model at this shape × that series' measured/predicted
  ratio in experiment 6. The ratios are: coloc R 0.61, coloc local 0.60, 1P3D R 0.59, BF 0.59, PK 0.81, 2P2D R 0.79,
  BF 0.79, PK 0.79, 3P1D 0.81 for all three policies. Write `plans/predicted.json`, with experiment 4's goodput alongside
  for reference.
- **Ladder (one launch per series).** It replaces round 1 and round 2.
  1. Start at 1.0 × center and step by 0.2 × center. Go up while runs pass. If 1.0 fails, go down instead, to as low as
     0.4 × center.
  2. Once bracketed (last pass P, first fail F), bisect twice: test (P + F)/2, then the midpoint of whichever half holds
     the crossing. Resolution is 0.05 × center.
  3. Rates are rounded to 2 significant figures. If rounding makes a rate repeat, skip it.
  4. Early stop (more than 10% known failures) is unchanged.

  **Goodput** = the highest passing rate. Also report the linearly interpolated 90% crossing between the bracketing
  rates.

### Order and budget

1. `mtA`, `mtB`, `mtC`: all 11 series each, in the order coloc R, coloc local, then 1P3D, 2P2D and 3P1D, each × R/BF/PK.
2. **Optional, only if GPU time remains within budget:** shape `orig`, bisection only. Start from experiment 6's
   bracket (its last pass and first fail) for each of the 11 series. This sharpens experiment 6's goodputs, at about 2 h.

**Estimate.** About 4 runs per series (about 2 to bracket and 2 bisection steps).
- A passing run takes about 5 min (240 s + tail + overhead).
- An early-stopped failing run takes about 2 min.
- Plus about 2 min per launch.
- Per series: about 17 min. 33 series ≈ **9.5–10 h**.
- Gates: about 0.5 h. Optional `orig` refinement: about 2 h.

### Gates

- CPU: `test_cpu.py` (copied) passes for all four shapes, with the per-policy prefill counts matching the table above.
- GPU:
  - `check_engine`;
  - one 60 s smoke run per shape on 1P3D BF and 1P3D PK (6 runs). Checks: headers show the shape; per-turn prefill
    lengths in the records match the table; final context 2048 is admitted without assertion; no store misses at low
    rate;
  - one BF round trip at 2048 final context (the bitwise gate from `test_gpu.py`, at `mtA`'s lengths).

### Deliverables

- `results.md` with:
  - per shape: the goodput grid (highest pass and interpolated crossing), the attainment-vs-rate, KV memory and KV
    traffic figures, and the store statistics;
  - a **cross-shape figure**: goodput per (layout, policy) against shape;
  - a **single-turn comparison table**: BF and PK goodput against experiment 4's goodput at the same ISL;
  - a section listing the decisions the agent made on its own.
- `mt6b.csv` with one row per run.

---

## Session schedule (all three experiments, one host session)

| Order | GPU | In parallel (CPU only, follows experiment 6's rules) | GPU time |
|---|---|---|---|
| 1 | Experiment 5: gates and runs | subagent: experiment 6 code in its worktree; main agent: experiment 7 data prep | ~4.5 h |
| 2 | Experiment 6 GPU gates, then experiment 7 gates | — | ~1.3 h |
| 3 | Experiment 7 runs | experiment 6 fixes from its gates (CPU tests only); experiment 5 analysis | ~5 h |
| 4 | Experiment 6 runs | experiment 7 analysis | ~5.5–6 h |
| 5 | — | experiment 6 analysis; all write-ups | — |

**GPU total: about 16–17 h**, plus waits if the shared GPUs are busy.
