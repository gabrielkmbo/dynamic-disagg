# Results: workload phase split vs. fixed P/D split

## Setup

- Qwen3-8B (BF16) on 4× A100-SXM4-40GB, experiment 1's `gqa` engine, with every serving setting fixed in every cell: whole-prompt prefill at batch 1, 64 decode slots, `NCCL_MAX_P2P_NCHANNELS=1`, round-robin routing.
- Constant FLOPs per request: ISL + OSL = 2048. There are 13 workloads, ISL 320–2016, ρ 0.087–16:
  - the 7-point grid;
  - one §7 edge workload (ISL 576);
  - 5 extension workloads added at the user's request: the refit tent peaks (ISL 1136, 1648, 1888) and one point beyond each end (ISL 320, 2016). The two end points lie outside the handoff's [512, 2000] clamp.
- SLOs: TTFT = 3 × the staff HF quadratic(ISL), 115–517 ms. TPOT = 97.2 ms.
- **Run length.** Poisson arrivals at seed 1234, with ladder stop and early stop. Goodput is the rate at 90% joint attainment, interpolated linearly.
  - Most cells use ~60 s of arrivals.
  - 27 cells were rerun with longer runs (stage `long`; see "Run length" below): every cell with OSL ≥ 450 (at least 120 s), plus decode-bound 3P1D cells at ISL 1648–1840. Their 60 s runs never reached steady state.
  - A cell's goodput uses its longest runs.
- The x-axis is the **refit ρ**: §7 recalibration was triggered, and ρ was recomputed from the core sweep with U_P = 0.744 and decode efficiency 1.167. `phase_balance_calibration.png` shows the same data against the calibration ρ. η is goodput divided by the refit fungible bound 4/(T_p+T_d).
- In total: 364 runs, 0 crashes, 0 incomplete runs among those not early-stopped. All 52 cells are bracketed.

## Peak per split (`peaks.csv`, `phase_balance.png`)

| split | ρ* (ISL) | measured peak: ISL, ρ (refit / calib.) | peak η | η at the tent-peak ISL | runner-up η | 80% half-width, log₁₀ρ, steep side: measured vs tent |
|---|---|---|---|---|---|---|
| 1P3D | 0.33 (1136) | **1136**, 0.33 / 0.25 | 0.78 | 0.78 | 0.76 (ISL 896; within 5%) | right: 0.21 vs 0.14 |
| 2P2D | 1.00 (1648) | **1648**, 1.01 / 0.76 | 0.86 | 0.86 | 0.85 (ISL 1728; bracketed seeds 0.85) | left 0.29 / right 0.44 vs 0.22 / 0.22 |
| 3P1D | 3.00 (1888) | 1920, 3.79 / 2.84 | 1.04 | 0.87 | 0.96 (ISL 1984) | left: 0.13 vs 0.14 |

How to read the half-width: it is the distance in log₁₀ρ from the peak to where η falls to 80% of the peak value. "Steep side" means the side where the split runs out of its scarcer phase. The other side of each peak never falls below 80% inside the range.

Grid spacing is about 0.05–0.3 decades, so peak locations are ±1 point.

Colocated serving: η is 0.84–1.17, and it beats the best split at every workload, by 1.01× to 1.44×.

## Verdicts

- **H1 (each split's η peaks near its ρ*): supported.**
  - 1P3D and 2P2D peak exactly at their tent-peak workloads (ISL 1136, ρ 0.33; ISL 1648, ρ 1.01). Both are within 5% of a neighbour (1P3D: ISL 896 at 0.76; 2P2D: ISL 1728 at 0.85), so each is ambiguous by one point.
  - 3P1D peaks one point (0.10 decades) above ρ*, at ISL 1920. Its tent-peak point, ISL 1888, reaches 0.87.
  - The 3P1D offset is a layout-specific efficiency: its prefill pool runs at U_P 0.85, above the shared 0.744. With that U_P, its prefill and decode capacities balance near ISL 1920 rather than 1888.
- **H2 (the peak moves 1P3D → 2P2D → 3P1D as ρ rises): supported.**
  - The peaks are at ISL 1136 → 1648 → 1920 (ρ 0.33 → 1.01 → 3.79).
  - 1P3D is the best split up to ρ ≈ 0.5, 2P2D from there to ρ ≈ 2.3, and 3P1D above that.
- **H3 (peak sharper or rounder than the tent): somewhat rounder for 2P2D and 1P3D.**
  - At ρ*, 1P3D reaches η 0.78 and 2P2D 0.86, not the tent's cusp of 1.
  - On the steep side, 1P3D falls 1.5× more slowly than the tent (0.21 vs 0.14 decades). 2P2D falls 1.3–2× more slowly (0.29 / 0.44 vs 0.22).
  - 3P1D follows the tent on its steep, decode-bound side (0.13 vs 0.14). Its peak is slightly above 1 because the shared U_P under-credits its prefill pool.
- **H4 (where colocated wins and where it loses): it wins everywhere at the 97.2 ms TPOT SLO.**
  - The margin is largest between two split peaks (1.44× at ISL 1840, 1.33× at 1888, 1.30× at 1280) and at the decode-heavy end (1.20× at ISL 320).
  - It shrinks to 1.06× at ISL 1984 and 1.01× at ISL 2016 (OSL 32). There colocated starts failing on TPOT: each ~140 ms prefill stalls the co-resident decode batch, and a short-OSL request has few tokens to average it over.
  - With a 97 ms TPOT SLO against 25–30 ms steps, this interference is cheap. Under the 26 ms SLO the rule gives for this engine, the picture flips (section below).

## Run length: decode-bound cells needed longer runs

- **The problem.** In decode-bound cells, a request with a long output lives 30–50 s, almost the whole ~60 s arrival window.
  - Overload first fills the free decode slots, then the 16 KV caches each prefill GPU may hold. Arrivals stop before that backlog is exhausted, so TTFT never fails.
  - As a result, 60 s runs passed at rates up to ~1.6× what a full decode batch can sustain.
  - It was found by comparing against a single-GPU roofline (`roofline.py`).
- **The fix.** The `long` stage reran 27 cells:
  - every cell with OSL ≥ 450 (ISL ≤ 1568), in all four layouts, at least 120 s;
  - plus splits whose decode runs full above its sustainable rate (3P1D at ISL 1648–1840).
  - Run lengths are ≥ 5 × request lifetime, and long enough that buffered backlog inflates goodput by ≤ ~10%: 120–300 s for OSL ≥ 450, 60–90 s for the 3P1D cells beyond.
  - Rates were placed around each cell's sustainable estimate, over up to two rounds.
  - Decode fullness is judged on the second half of each 60 s run, where decode is actually full.
    A first selection averaged from 10 s on, which is mostly fill-up for long outputs, and missed
    1P3D at ISL 576 and 2P2D at ISL 320; both were added later. Their 26 ms markers had shown
    TTFT-first failures that turned out to be the same artifact.
  - Long-run goodput / 60 s goodput:

    | layout | cells | long / 60 s |
    |---|---|---|
    | 3P1D | ISL 320–896 | 0.69–0.75 |
    | 3P1D | ISL 1136–1728 | 0.90–0.95 |
    | 1P3D | ISL 320–1568 | 0.83–0.95 |
    | 2P2D | ISL 320–1568 | 0.84–0.98 |
    | colocated | ISL 320–1568 | 0.82–0.98 |

  - Rate resolution matters too: 1P3D at ISL 1568 first jumped from 5.6 rps (94% passing) to 6.8 rps (32%), and interpolating across that cliff gave 5.68. Its 120 s runs give 5.76.

  - `goodput.csv` keeps the 60 s value as `goodput_60s_rps`.
- **What moved.**
  - 1P3D's peak moved from ISL 896 (an inflated 60 s value) to ISL 1136, its ρ*, and its peak η fell from 0.91 to 0.78.
  - The decode-heavy η values dropped. Colocated's decode-heavy η fell from ~1.02 to ~0.84.
  - Prefill-bound cells were not affected.

## What the model got wrong (`model_check.png`, `refit.json`)

- The core sweep's median measured/predicted was 0.71 for 1P3D, 0.89 for 2P2D and 1.09 for 3P1D, so the §7 refit was triggered by 1P3D.
- **Decode efficiency.** The refit's decode factor of 1.17 ("decode 17% faster than calibrated") was mostly the short-run artifact above. Recomputed from the long runs, it is 1.04: serving decode matches calibration within a few percent.
  - The refit was not redone, because it defines every workload's ladder.
  - Using 1.04 instead would multiply every workload's ρ by 1.12 (0.05 decades). That moves the matched ISLs by 16–64 tokens (1136→1200, 1648→1680, 1888→1904), which does not change any verdict.
- **Prefill utilization depends on the layout:** U_P = 0.61 for 1P3D, 0.74 for 2P2D, 0.85 for 3P1D. These come from prefill-bound cells, which the run-length issue does not affect.
  - A pool of prefill GPUs absorbs Poisson bursts inside the TTFT budget; a single prefill GPU cannot.
  - Prefill busy fraction at the top passing rate is at most 0.69, 0.75 and 0.84 respectively.
- After the long reruns, the median measured/predicted (refit model) is 0.83 (1P3D), 0.93 (2P2D), 0.96 (3P1D) and 0.97 (colocated).
- **Roofline** (`roofline.py`): measured prefill takes 1.5–1.7× its roofline time, and decode steps take 1.2–1.6×.
- **Decode-bound cells fail through TTFT, not TPOT.** Within cells whose TTFT passes, TPOT attainment is 100% for every split. When decode slots saturate, KV-slot backpressure stalls the prefill-to-decode handoff, and new arrivals queue for prefill.
- **ρ has a floor near 0.08** with S = 2048. Prefill costs a flat ~37 ms below 512 tokens (`calibration_extra.json`), so the left extension point (ISL 320, ρ 0.087) is only 0.14 decades past ISL 576.

## Post-hoc: TPOT SLO from this engine (26 ms)

- **Where 26 ms comes from.** The course rule is TPOT SLO = 2 × the single-request decode step. Applied to our engine, that gives 2 × 13.0 ms ≈ 26 ms, instead of the staff HF value of 97.2 ms.
- **What was done.** Every run was re-scored at 26 ms (`tpot_rescore/tpot26/`). The `bracket` stage added 30 lower-rate runs, at each cell's own run length, to bracket every crossing. These runs leave every 97.2 ms result unchanged.
- **Colocated loses its lead for ρ ≳ 1.** Each 37–143 ms prefill stalls the co-resident decode batch, which a 26 ms budget cannot absorb. Colocated's goodput levels off at 9–10 rps for ISL ≥ 1648.
- **The best split wins from ρ ≈ 1 up:**
  - 1.07–1.26× colocated at ρ 1–4;
  - 1.80–1.94× at the prefill-heavy end, where 3P1D holds about 18 rps.
- **On the decode-heavy side colocated keeps a small lead:** best split / colocated is 0.82 at ISL 320 and 0.92–0.97 at ISL 576–1280. The splits pull ahead from ISL 1568 (1.02×).
- **Splits lose goodput only where decode runs full.** A 64-request decode step takes 22–28 ms, so the decode GPUs must run below 64 requests. Prefill-bound cells are unchanged.
- **Limits:**
  - These are re-scored runs whose ladders were chosen for 97.2 ms, not runs tuned for 26 ms.
  - A real 26 ms target would also call for fewer decode slots and chunked prefill for colocated. Both are fixed in this experiment.

## Hardware utilization: analytic MFU / MBU (`mfu_mbu.png`, `mfu_mbu_busy.png`, `busy.png`, `mfu_mbu.csv`)

- **Method.** No hardware counters were recorded, so utilization is computed from the runs: each prefill
  call and decode step is charged its model FLOPs and minimum HBM bytes (`mfu_mbu.py`; weights read once
  per call, KV read once per decode token over its real context, KV written once per prefill), divided by
  A100 peak × GPUs × the steady-state window. Shown at each cell's highest passing rate. Time-averaged
  values count idle time as 0; in-call (`*_busy`) values divide by busy time only.
- **Prefill GPUs: 62–68% MFU while running** a prompt of ISL ≥ 1136 (36–38% at ISL 320, where weight reads
  nearly match the math). Time-averaged, the pool peaks at 42% (1P3D), 48% (2P2D) and 53% (3P1D), i.e.
  busy × in-call MFU; the pool never runs much above 85% busy before TTFT fails.
- **Decode GPUs: 68–76% MBU while stepping**, in every cell; MFU 0–13%, tracking the batch. Decode MBU
  stays high even at batch 1–4 (1P3D at ISL ≥ 1840) because every step re-reads 16.4 GB of weights:
  high decode MBU means HBM is the bottleneck, not that the bandwidth produces tokens.
- **Whole cluster:** time-averaged MFU never exceeds 41% for a split (3P1D at ISL 1984) or 46% for
  colocated (ISL 1920). Colocated moves from bandwidth-heavy (MFU 13%, MBU 67% at ISL 320) to
  compute-heavy (MFU 46%, MBU 29%). Under the 26 ms re-scoring, colocated's top passing rate drops
  and its MFU peaks at 23%; the splits' numbers barely change.
- **Limits.** Model work, not measured work: activations (several GB per long prefill), GEMM operand
  re-reads, KV admission copies and NCCL transfers are not counted, so prefill MBU is a lower bound;
  decode bytes are close to exact (the GQA kernel reads each KV head once and skips positions past
  each request's length). Busy time is host wall time around synchronizing calls, so it includes host
  overhead and launch gaps. Peaks are nominal (no clock or power data). 1 s bins.
- **Local `raw/` gap.** The columns were added on a machine whose `raw/` lacks 24 `pareto` runs and the
  `fixed_rate` runs; their `serving.csv` MFU/MBU cells are blank until `analyze.py` is rerun on the full
  data. No goodput cell's highest passing run is among them, so `mfu_mbu.csv` is complete.

## Caveats

- **One seed for most cells.** Only the 2P2D ISL 1568/1728/1840 cells have 3 seeds, from 120 s runs.
  - Two of those six confirm crossings (ISL 1568 at seed 2345, ISL 1728 at seed 3456) are upper bounds, so they are excluded from the error bars.
  - The confirm runs were not lengthened. The decode-bound ISL 1568 confirm runs are likely somewhat optimistic.
- **The TTFT SLO is extrapolated** from the three staff HF points, beyond the lengths they cover. ISL 320 has the tightest TTFT/prefill ratio (115 ms vs 37 ms, 3.1×).
- **ISL 2016 (OSL 32) averages TPOT over only 31 tokens**, which makes it especially sensitive to single stalls.
- **The colocated baseline is untuned** (whole-prompt prefill, no chunking). Its win under 97.2 ms is specific to that loose TPOT SLO.
- **η depends on the model.** The refit fungible bound is used throughout. Colocated η above 1 at the prefill-heavy end means the bound is conservative there.
- **The run was interrupted once.** The host was killed for idleness at 05:04 during core 3P1D, and resumed at 15:36 from complete result files.
- **Two 60 s bracketing runs were overwritten** by 180 s runs with the same tag (3P1D ISL 1136 at 1.2 and 1.8 rps; a runner bug, since fixed). Neither was used in any goodput; see `PROGRESS.md`.

## Corrections and additions

1. **§7 refit, once:** U_P 0.85 → 0.744, the median of the per-split medians. The pooled median, 0.61, would just have been 1P3D's value, since 1P3D has 5 of the 9 prefill-bound cells. Decode efficiency 1.0 → 1.167, later found to be inflated (see above).
2. **§7 peak at the grid edge** (1P3D at ISL 896, on 60 s data): added ISL 576 at all three splits and colocated, using refit rate ladders.
3. **§7 refine, all rates passing:** 3P1D at ISL 896, 576 and 320. All are now bracketed.
4. **Analysis fixes:**
   - Smoke runs are excluded from goodput cells.
   - Seed error bars use only bracketed seed crossings.
   - A cell's longest runs supersede its shorter ones.
5. **Extension, at the user's request:** ISL 1136/1648/1888 (refit ρ* of each split) and ISL 320/2016 (beyond both ends), on all three splits and colocated.
   - Prefill outside [512, 2000] was measured in `calibration_extra.json`. Re-measured values at 512 and 2000 match the original within 1.1%.
6. **Long reruns** of 27 cells (stage `long`; 120 result files). Then 26 ms bracketing (stage `bracket`).
