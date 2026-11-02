# Handoff: workload phase split vs. fixed P/D split

You are running this experiment unattended. Build what is described here,
run it, correct the sweep ranges if results look off, and leave finished plots
and a short write-up. The user will come back only to look at the results.
**Wall-clock budget: 10 h total, hard stop for new GPU work at 9 h.**

Read first, in this order:
1. `README.md` (repo root): how the runner is launched, SLO/goodput definitions.
2. `experiments/01-decode/results.md`: the measured system. Note especially
   "Longer confirmations" (short runs overstate capacity) and "What changes
   the bottleneck" (backpressure, prefill limits).
3. `scripts/run_experiment.py`, `system/controller.py`, `system/worker.py`
   (`run_prefill_worker`, `run_decode_worker`, `run_mixed_worker`, `_warmup`),
   `system/engine.py` (`Engine`, `make_prompt`, `synthetic_cache`).

## 1. Question and hypothesis

Fix the four-GPU split (1P3D, 2P2D, 3P1D). Keep FLOPs per request constant
and vary the prefill/decode split of the workload. Does SLO goodput peak when
the workload's phase demand matches the hardware split?

- Constant FLOPs ⇔ constant `ISL + OSL = S = 2048`. Linear-layer FLOPs scale
  with total tokens, and causal attention over a length-S sequence is ~S²/2
  however it is split. The extra lm_head per output token adds about 7% and is ignored.
  As a consequence, rps is proportional to FLOP/s across workloads.
- Phase demand ratio: `ρ = T_p / T_d`. Here `T_p` = prefill GPU-seconds per request
  (SLO-effective), and `T_d` = decode GPU-seconds per request at the operating batch
  (definitions in §4). Split `nP/nD` is *matched* at `ρ* = nP/nD`.
- Simple model: split capacity `min(nP/T_p, nD/T_d)`. Fungible-GPU bound
  `4/(T_p + T_d)`. Their ratio η is a tent in log ρ that peaks at 1 at ρ*.
- Claims to test:
  - **H1:** each split's measured η peaks near its ρ*.
  - **H2:** the peak moves 1P3D → 2P2D → 3P1D as ρ increases.
    This is the main claim.
  - **H3:** the peak is sharper or rounder than the tent model predicts.
  - **H4 (optional):** where colocated serving wins, and where it loses.

The goal is a rough answer: one seed, short runs, seven workloads. Do not expand
scope beyond §7 corrections.

## 2. Ground rules

- **All new work lives in `experiments/02-workload-split/`:** code, traces,
  calibration data, results, figures, and notes.
- **Do not modify** `system/`, `scripts/`, `constants.py`, `transfer.py`, or
  `autograder/`. Experiment 1 must stay reproducible. Import from them instead.
  Hooks that seem to need shared-code edits can be done from your own runner
  (see §3). If something truly cannot be done without a shared edit, stop and
  write the reason in `PROGRESS.md` rather than editing.
- **Raw outputs** go to `experiments/02-workload-split/raw/`. Add a
  `.gitignore` in the folder containing `raw/`. Commit-worthy compact outputs
  (CSV, JSON, PNG/PDF, MD) go next to it.
- **Do not git commit or push.** The user will review.
- **Fixed across every cell (no per-cell tuning):** engine `gqa`; whole-prompt
  prefill, prefill batch 1; `NCCL_MAX_P2P_NCHANNELS=1`; round-robin routing;
  `MAX_PENDING_SENDS` unchanged; decode slots 64 per GPU (§5 fallback only);
  seed 1234 except in confirmation runs.
- **Never delete or overwrite measured data.** A rerun gets a new tag suffix,
  such as `_v2`. Failed and early-stopped runs stay in the CSV.
- **Long commands:** any launch that exceeds a few minutes must run in the
  background (`nohup … > log 2>&1 &` or the harness's background mode).
  Wait on it without tight polling. Every stage must be resumable: rerunning a
  stage skips result files whose recorded config already matches.
- **Progress log:** keep `PROGRESS.md` updated. Append a timestamped line at each
  stage start/end, every correction you make and why, and anything skipped. The
  user reads this to trust the result.

Environment:

```bash
cd /home/jstrz/project/dynamic-disagg && source .venv/bin/activate
export OMP_NUM_THREADS=1 NCCL_NET=Socket PYTHONPATH=$PWD
nvidia-smi   # confirm 4× A100-SXM4-40GB and no other GPU processes
```

The folder name contains a hyphen, so run scripts by path, for example
`torchrun --nproc_per_node=4 experiments/02-workload-split/run.py …`, with
`PYTHONPATH` set to the repo root.

## 3. What to build (target ~1.5 h)

Suggested files. Match the repo's code style: compact, few comments, argparse CLIs.

### `make_traces.py`
Writes `traces/s2048_i{ISL}.jsonl` inside this folder: 400 identical lines
`{"rid": i, "prompt_len": ISL, "output_len": 2048-ISL}`.

### `slo.py`
- TTFT SLO keeps the course rule (3 × zero-load HF prefill). Use the exact
  quadratic through the three staff measurements in `constants.TRACES` instead
  of re-measuring HF:
  `p50_hf(L) = 1.61038190e-02 + 6.83145436e-05·L + 4.55237540e-09·L²` (seconds).
  Then `ttft_slo = 3·p50_hf(ISL)`.
  - This gives 272.5 ms @1024, 395.3 @1536, 459.4 @1792, and 512.8 @2000.
  - Recompute the coefficients in code from `constants.TRACES` and assert they
    match.
- TPOT SLO is fixed at 0.0972 s, the staff value, which is nearly constant across traces.

### `calibrate.py` (1 GPU, ~30 min)
Set `DISAGG_ENGINE=gqa` and `DISAGG_MAX_SEQ=2048` before constructing `Engine`.

Measure:
- **Prefill:** p50 over ~10 runs, after warmup, of `engine.prefill(make_prompt(L))` with
  `torch.cuda.synchronize()`. Use L ∈ {512, 768, 1024, 1152, 1280, 1408, 1536,
  1664, 1792, 1856, 1920, 1984, 2000}.
- **Decode step:** fill a `DECODE_ONLY` (or `MIXED`) engine's batch with B
  requests via `engine.admit(rid, synthetic_cache(ctx, device), 0, max_new)`.
  Then take the median over ~20 synchronized `engine.decode_step()` calls, for
  B ∈ {16, 32, 48, 64} and ctx ∈ {512, 1024, 1536, 1984}. Use enough `max_new` that
  nobody finishes mid-measurement, and keep ctx+max_new ≤ 2048. Mirror how
  `scripts/bench_decode.py` times steps.
- **Memory:** a 64-slot engine at max_seq 2048, warmed (graphs captured), plus one
  ISL-2000 prefill on the same GPU. Record `torch.cuda.max_memory_allocated()`.
  For reference, experiment 1 ran 128 slots × 1024 max_seq, the same KV token
  count, so this should fit.

Write `calibration.json`.

### `model.py` (CPU)
Reads `calibration.json` and produces `workloads.json` plus a rate plan.

- `T_p(ISL) = prefill_p50(ISL) / U_P` with `U_P = 0.85`. This is headroom for TTFT
  queueing. The 3× SLO multiple on a slower reference leaves budget of about 3.7 × T_p.
- `T_d(ISL) = (OSL − 1) · t_step(B=64, ctx = ISL + OSL/2) / 64`, interpolating the
  calibration grid bilinearly.
- `ρ = T_p/T_d`.
- Predicted capacity for layout `(nP, nD)` is `min(nP/T_p, nD/T_d)`.
  Colocated is `4/(T_p + T_d)`, which is also the fungible bound.
- **Workload grid:** for target ρ ∈ {1/6, 1/3, 0.6, 1, 1.7, 3, 6}, invert to ISL. Round to
  a multiple of 16 and clamp to [512, 2000], so OSL ≥ 48. If two targets collapse
  to the same ISL, or ρ = 6 is unreachable, keep distinct ISLs and note it.
  Expectation from experiment 1's numbers: ρ* for 1P3D at ISL ≈ 1300, 2P2D ≈ 1700, and
  3P1D ≈ 1930. Most of the grid is prefill-heavy, which is correct.
- **Rate ladder per (workload, layout):** `{0.7, 0.85, 1.0, 1.15, 1.3} × predicted`,
  rounded to 2 significant figures.

### `run.py` (the runner)
Copy `scripts/run_experiment.py` and adapt it. The engine, KV pool, and CUDA
graphs are identical for every workload because S and the slot count are fixed.
**One launch per layout therefore covers all traces and rates.**

- **Plan input:** read a plan JSON listing `[(trace_path, [rates…]), …]`.
  Assert that every trace has the same `prompt_len + output_len` (2048).
- **Warmup:** warm prefill once per distinct ISL before that trace's first
  run (non-decode ranks), as `run_experiment` does for its single trace.
- **SLOs:** pass the per-trace SLOs from `workloads.json` to `controller.run`.
- **Run length:** `n = max(150, ceil(rate × 60))` per run (≈60 s of arrivals).
  The trace is repeated cyclically as in `run_experiment`.
- **Ladder stop:** within a trace, run rates ascending. After a run with joint
  attainment < 90%, skip that trace's remaining rates. Rank 0 decides, then
  broadcasts the decision with `torch.distributed.broadcast_object_list` so all
  ranks agree. Keep the existing barrier between runs.
- **Early stop:** subclass `Controller` in this folder. Once failed requests
  exceed 10% of n, stop dispatching new arrivals and record
  `early_stopped: true`. A request counts as failed when its TTFT is already
  known to exceed the SLO (from HANDOFF/ADMITTED `prefill_end_t − arrival`) or
  its TPOT fails at DONE.
  - Do **not** broadcast SHUTDOWN with work in flight. Let dispatched requests
    drain (the existing drain loop) so NCCL sends and receives stay matched for
    the next run in the same launch.
  - Requests never dispatched are absent. Report attainment over the full
    planned n, counting undispatched requests as failures, and also over
    dispatched requests only.
- **Utilization:** wrap `engine.decode_step`, `engine.prefill`, and
  `engine.prefill_batch` on the engine *instance* (no shared-code edit). Record
  per run:
  - prefill busy time
  - decode busy time
  - time-weighted mean decode batch size (`len(engine.batch)` before each step)
  - step count
  Reset the counters at each run start. After each run, gather them to rank 0
  with `torch.distributed.gather_object` and store them in the run header.
- **Header contents:** record everything `run_experiment` records, plus ISL, OSL,
  SLOs, the planned and dispatched n, `early_stopped`, and the utilization
  numbers. Hash this folder's `.py` files together with the shared sources.
- **Raw output:** write to `raw/<stage>/<layout>_i<ISL>_r<rate>.jsonl`.

### `stage.py` or a `Makefile`-style driver
Subcommands `calibrate | predict | smoke | core | refine | confirm | coloc |
analyze`. Each writes its plan JSON, launches `run.py` per layout in the
background, and is resumable.

### `analyze.py`
Writes:
- `serving.csv`: one row per run, with the same columns as experiment 1's
  `serving.csv` where applicable, plus ISL, OSL, ρ, layout, stage,
  `early_stopped`, and utilization.
- `goodput.csv`: per (layout, workload). Goodput is the 90% crossing by linear
  interpolation between the last passing and first failing rate. Mark
  "≥ x" if never bracketed above, and "< x" if the first rate failed. Also
  include predicted capacity, η = goodput / fungible bound, and the
  measured/predicted ratio.
- The figures in §6.

## 4. Definitions (use exactly these)

- **Joint attainment:** fraction of planned requests with TTFT ≤ SLO and mean TPOT
  ≤ SLO, using `system/metrics.py` semantics. A cell passes at ≥ 90%.
- **Goodput:** interpolated offered rate at 90% joint attainment, in rps. Also report
  goodput × 2048 tokens/s, which is proportional to FLOP/s.
- **Fungible bound:** `4/(T_p + T_d)` from `model.py`.
  η = goodput / fungible bound. Also report η_best = goodput / max over layouts
  measured at that workload, which is model-free.
- **Measured ρ, for the x-axis of the final figures:** recompute it from the
  core-sweep results if §7 recalibration happened, otherwise use the calibration ρ.
  Always state which in `results.md`.

## 5. Run order and budget

| Stage | Contents | Budget | Gate to continue |
|---|---|---|---|
| build | §3 | 1.5 h | `calibrate.py` and a 2-GPU dry import work |
| calibrate | 1 GPU | 0.5 h | memory OK at 64 slots. On OOM, rerun with 48 slots, note it, and use 48 everywhere |
| predict | CPU | 5 min | 7 distinct ISLs; each split's ρ* lies inside the grid's ρ range |
| smoke | 2P2D, ISL nearest ρ=1, rates {0.5×, 2×} predicted, 30 s runs | 10 min | 0.5× passes ≥ 95%, all requests complete; 2× fails *and* early-stops; ladder skip works; utilization fields present; next run in the same launch succeeds after the early-stopped one |
| core | 1P3D, 2P2D, 3P1D × 7 workloads × ladder | 2 h | §7 checks |
| refine | cells not bracketed, ≤ 3 rates each, one launch per layout | 0.5 h | crossings bracketed |
| confirm | 2P2D at its measured-η peak workload + both neighbours; seeds 2345, 3456; rates = last pass and first fail; 120 s runs | 0.5 h | none |
| coloc (optional) | colocated, whole prompt, 7 workloads × ladder | 0.7 h | skip if past 7.5 h elapsed |
| analyze | §6 | 0.3 h | none |
| buffer | crashes, §7 corrections | 1.5–2 h | none |

If a stage would push you past 9 h elapsed, skip it, record that in
`PROGRESS.md`, and go to analyze. Plots from partial data beat no plots.

## 6. Deliverables (what the user will open)

All of these go in `experiments/02-workload-split/`. Save each figure as PNG and PDF.
Style them like `scripts/plot.py`.

1. **`phase_balance.png`**: the headline figure.
   - x: ρ on a log axis. y: η.
   - One line with markers per split, plus colocated if run.
   - Dashed vertical line at each split's ρ* = nP/nD, in that split's color.
   - The tent model `min(nP/T_p, nD/T_d)·(T_p+T_d)/4` as a thin line per split.
   - Seed range as error bars on the confirmed points.
   - Hollow markers for cells whose goodput is a bound ("≥"/"<") rather than a bracketed crossing.
2. **`goodput_abs.png`**: x: ISL (top axis labelled with OSL). y: goodput in rps
   (secondary axis: tokens/s). Includes all layouts.
3. **`utilization.png`**: per split, prefill busy fraction and decode mean batch / 64
   at the highest passing rate, plotted against ρ. This should show both phases
   near-saturated at the peak.
4. **`model_check.png`**: measured vs predicted capacity for every cell, with a
   y = x line.
5. **`results.md`**, at most about a page and a half:
   - Setup in five lines.
   - A table per split: predicted ρ*, measured peak ρ, peak η, and approximate
     half-width in log₁₀ρ.
   - A verdict for each of H1–H4: supported / not supported / inconclusive,
     each with one sentence of evidence.
   - Caveats: one seed, 60 s runs, extrapolated SLO, untuned colocated baseline.
   - Every §7 correction you made.
   - Do not overclaim. With 7 points, peak location is ±1 grid step.
6. **`README.md`**: design summary and the exact commands to reproduce each stage.
7. `calibration.json`, `workloads.json`, `serving.csv`, `goodput.csv`, `PROGRESS.md`.

## 7. Sanity checks and allowed corrections

Run these checks after core, and again after refine. Fix what they flag. Log
every correction in `PROGRESS.md` with a one-line justification.

**Allowed corrections (each at most once unless noted):**
- **Crossing not bracketed:**
  - First rate fails → refine at {0.4, 0.55}× predicted.
  - All rates pass → {1.5, 1.75, 2.0}×.
  - If still unbracketed, one more step in the same direction. After that, report a bound.
- **Model systematically off:** if the median measured/predicted ratio for a
  layout is outside [0.75, 1.3], refit.
  - Fit `U_P` from cells where prefill is the bottleneck, and a decode efficiency
    factor from cells where decode is.
  - Recompute ρ for every workload and ρ* positions.
  - If any split's ρ* now falls outside the grid, or the gap to the nearest
    grid point is more than about half the log spacing, add up to 2 workloads
    per affected split. Run them through the ladder with the refit predictions.
- **Peak at the grid edge** for some split: add one workload beyond that edge,
  respecting the ISL clamp.
- **Peak ambiguous** (two adjacent cells within 5% η): fine as is. Report it as
  ambiguous; do not add seeds beyond the confirm stage.

**Investigate, don't paper over:**
- **TPOT failures:** TPOT pass rate below 99% in a passing-TTFT cell. Decode
  shouldn't be TPOT-bound with 15–25 ms steps against a 97 ms SLO. Check handoff
  times and the max-gap columns, then explain in `results.md`.
- **Incomplete requests** in a non-early-stopped run, crashes, NCCL hangs, or OOM:
  fix the runner bug in this folder, rerun the affected launch with a `_v2` tag,
  and keep the bad run's files.
- **Bad calibration:** the 0.7× rung failing in most cells means the calibration
  is wrong (for example, measured without CUDA graph warmup). Recalibrate once,
  re-predict, and rerun core with a `_v2` tag if time allows.
- **Utilization doesn't match the bottleneck:** for example, prefill busy fraction
  is under 50% in a cell the model calls prefill-bound. Explain this in the
  write-up; it is a finding, not something to tune away.

**Not allowed, even if it would make the plot prettier:**
- Changing the SLO rule or the TPOT SLO.
- Changing slots except for the OOM fallback.
- Changing prefill batching, chunking, or NCCL channels.
- Dropping cells or seeds.
- Moving S away from 2048.
- Editing shared code.

If the hypothesis is simply not supported, for example a flat η or a peak that
doesn't move with the split, that is a valid result. Report it plainly.
