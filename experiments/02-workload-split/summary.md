# Experiment 2 summary: workload phase split vs. fixed P/D split

## Question

On four GPUs split into prefill (P) and decode (D) roles (1P3D, 2P2D or 3P1D), we held the
work per request constant and varied how it divides between prefill and decode. Does SLO
goodput peak when the workload's phase demand matches the hardware split?

## System

- **Model and hardware:** Qwen3-8B in BF16 on 4× A100-SXM4-40GB. The serving system is
  experiment 1's, unchanged: `gqa` decode engine, CUDA graphs, and 64 decode slots per GPU
  with a maximum sequence length of 2048.
- **Disaggregated layouts (nP/nD):** prefill GPUs run whole-prompt prefill, one request at a
  time. Each finished KV cache is sent over NCCL (one P2P channel) to a decode GPU, chosen
  round-robin, which generates the output tokens.
- **Colocated layout:** all four GPUs run both phases, with no KV transfer. Requests are routed
  round-robin. Each GPU interleaves whole-prompt prefills (when it has a slot free) with
  decode steps for its running batch, so a prefill stalls that GPU's decode batch for its
  duration. This is the conventional baseline, and it was not tuned: no chunked prefill.
- **SLOs:** TTFT ≤ 3 × the staff HF prefill latency at that ISL, from the quadratic fit to the
  staff numbers, 115–517 ms. Mean TPOT ≤ 97.2 ms. A rate passes when at least 90% of requests
  meet both. **Goodput** is the arrival rate at which attainment crosses 90%, interpolated.

## Workload design

- **Constant FLOPs per request:** every workload has ISL + OSL = 2048 tokens, so the work per
  request is roughly constant, and only its split between prefill and decode changes.
- **Phase demand ratio ρ = T_p / T_d:**
  - T_p is the prefill GPU-time per request, including a headroom factor U_P for TTFT queueing.
  - T_d is the decode GPU-time per request when running at batch 64.
  - A split is "matched" at ρ* = nP/nD: 1/3, 1 and 3.
- **Tent model:** the predicted capacity is min(nP/T_p, nD/T_d). We compare it with the
  fungible bound 4/(T_p+T_d), the rate if any GPU could do any work. Their ratio η is
  a "tent" in log ρ that peaks at 1 when ρ = ρ*. The measured η is goodput divided by the
  fungible bound.
- **Workloads:** 13 in total, from ISL 320 / OSL 1728 (ρ ≈ 0.09, decode-heavy) to ISL 2016 /
  OSL 32 (ρ ≈ 16, prefill-heavy):
  - 7 chosen to span ρ ≈ 1/6 to 6;
  - one extra at ISL 576, because 1P3D peaked at the edge of the original range;
  - 5 added later: the three tent peaks (ISL 1136, 1648, 1888) and one point beyond each end.
- **Traces:** each workload's trace is 400 identical requests. Arrivals are Poisson.

## Calibration and model

- **Calibration (1 GPU, a few minutes):**
  - Prefill latency, median of 10 timed runs after warmup, at 13 prompt lengths from 512 to 2000:
    39.5 ms at 512 up to 142 ms at 2000.
  - Decode step time over a grid of batch {16, 32, 48, 64} × context {512, 1024, 1536, 1984}:
    22–28 ms at batch 64.
  - Peak memory check: 64 slots plus one 2000-token prefill fits, at 33.7 of 39.5 GiB.
  - A later prefill-only run added lengths 256–448 and 2016–2032. Prefill is flat at about
    37 ms below 512 tokens.
- **Initial model:** T_p = prefill / 0.85 and T_d = (OSL−1) · step(64, mid-context) / 64.
  The rate ladder for each (workload, layout) was {0.7, 0.85, 1, 1.15, 1.3} × the predicted
  capacity. A ladder stopped at its first failing rate, and a run stopped dispatching early
  once more than 10% of its requests had already failed.
- **Refit:** after the main sweep, 1P3D reached only about 0.71× its prediction, so the model was
  refit from the measured cells:
  - Decode runs about 17% faster in serving than calibrated, consistently across splits.
  - U_P depends on the layout: 0.61 for 1P3D, 0.74 for 2P2D, 0.85 for 3P1D. A pool of
    prefill GPUs absorbs bursts of arrivals within the TTFT budget much better than a single
    GPU does.
  - The refit uses U_P = 0.744 and a decode factor of 1.167. All figures use the refit ρ, and
    a calibration-ρ version is provided too.

## What was run

- **Volume:** 214 runs, each with about 60 s of arrivals. The headline cells use one Poisson
  seed (1234).
- **Coverage:** 3 splits plus colocated × 13 workloads, every cell bracketed. Cells that passed
  every rate on the ladder were extended to higher rates.
- **Confirmation:** the 2P2D cells around its peak were rerun at two more seeds with 120 s runs.
- **Health:** no crashes and no lost requests.

## Results

| split | ρ* | peak (ISL, ρ) | peak η | η at its ρ* workload |
|---|---|---|---|---|
| 1P3D | 0.33 | 896, 0.22 | 0.91 | 0.85 |
| 2P2D | 1.00 | 1648, 1.01 | 0.86 | 0.86 |
| 3P1D | 3.00 | 1920, 3.79 | 1.04 | 0.87 |
| colocated | none | flat | 0.93–1.17 | none |

- **The peak tracks the split.** 1P3D is best for decode-heavy work (ρ below about 0.5),
  2P2D in the middle (about 0.5–2.3), and 3P1D for prefill-heavy work. Each split peaks
  within one grid point of its ρ*. The remaining offsets of 1P3D (below ρ*) and 3P1D (above)
  come from the layout-dependent efficiencies: with its own factors, 3P1D's prefill and decode
  capacities balance at ISL ≈ 1920.
- **The peaks are rounder than the tent.** At ρ* the splits reach η 0.85–0.9, not 1. For 2P2D
  and 1P3D, η falls off about 2× more slowly than the tent away from the peak. 3P1D's
  decode-bound side does follow the tent. In practice a split is never perfectly
  utilized: one phase queues before the other saturates.
- **How cells fail:**
  - Prefill-bound cells fail on TTFT once prefill GPUs are only 60–85% busy (lower with fewer
    prefill GPUs).
  - Decode-bound cells also fail on TTFT, not TPOT. When all 64 slots are full, finished
    prefills cannot hand off, so they back up into prefill and delay first tokens.
  - That failure develops over tens of seconds, so the 60 s runs overstate decode-bound
    capacity somewhat: one cell that passed at 60 s failed at 120 s with another seed.
- **Colocated beats every split at every workload:**
  - It is 1.1–1.45× better than the best split across most of the range, most of all between
    two split peaks, where no split is matched.
  - The advantage shrinks only at the prefill-heavy end: 1.06× at OSL 64, and 1.01× at OSL 32. There
    each ~140 ms prefill stall on the decode batch pushes short requests' TPOT toward the SLO.
  - With 25–30 ms decode steps against a 97 ms TPOT SLO, this interference is cheap, so
    disaggregation's benefit doesn't show up under these SLOs.

## Caveats

- **Decode-heavy goodput is overstated.** With long outputs, a request lives 30–50 s, nearly the
  whole ~60 s run, so overload never builds up enough to fail. Decode-bound cells pass at rates
  up to ~1.6× what a full decode batch can sustain. The refit's "decode is 17% faster than
  calibrated" is mostly this artifact. See the correction at the end of `results.md`.

- Most cells have one seed and 60 s runs. Peak locations are reliable to about ±1 workload,
  and the 2P2D peak is a near-tie between ISL 1648 and 1728.
- The TTFT SLO extrapolates the staff measurements to lengths they don't cover. ISL 320 and
  2016 lie outside the originally planned [512, 2000] range.
- The colocated baseline is untuned. A tighter TPOT SLO would likely favour disaggregation.

Details: `results.md` (verdicts and numbers), `PROGRESS.md` (timeline and every correction),
`README.md` (how to reproduce). Figures: `phase_balance.png`, `goodput_abs.png`, `goodput_isl_osl.png`, `goodput_abs_causes.png`, `phase_balance_vs_coloc.png`,
`utilization.png`, `model_check.png`.
