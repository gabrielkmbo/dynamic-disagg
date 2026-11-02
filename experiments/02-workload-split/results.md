# Results: workload phase split vs. fixed P/D split

## Setup

- Qwen3-8B (BF16) on 4× A100-SXM4-40GB, experiment 1's `gqa` engine, with every serving setting fixed in every cell: whole-prompt prefill at batch 1, 64 decode slots, `NCCL_MAX_P2P_NCHANNELS=1`, round-robin routing.
- Constant FLOPs per request: ISL + OSL = 2048. There are 13 workloads, ISL 320–2016, ρ 0.087–16:
  - the 7-point grid;
  - one §7 edge workload (ISL 576);
  - 5 extension workloads added at the user's request: the refit tent peaks (ISL 1136, 1648, 1888) and one point beyond each end (ISL 320, 2016). The two end points lie outside the handoff's [512, 2000] clamp.
- SLOs: TTFT = 3 × the staff HF quadratic(ISL), 115–517 ms. TPOT = 97.2 ms.
- Ladder runs used Poisson arrivals at seed 1234, about 60 s of arrivals each, with ladder stop and early stop. Goodput is the rate at 90% joint attainment, interpolated linearly.
- The x-axis is the **refit ρ**: §7 recalibration was triggered, and ρ was recomputed from the core sweep with U_P = 0.744 and decode efficiency 1.167. `phase_balance_calibration.png` shows the same data against the calibration ρ, and the conclusions don't change. η is goodput divided by the refit fungible bound 4/(T_p+T_d).
- In total: 214 runs, 0 crashes, 0 incomplete runs among those not early-stopped. All 52 cells are bracketed.

## Peak per split (`peaks.csv`, `phase_balance.png`)

| split | ρ* (ISL) | measured peak: ISL, ρ (refit / calib.) | peak η | η at the tent-peak ISL | runner-up η | 80% half-width, log₁₀ρ, steep side: measured vs tent |
|---|---|---|---|---|---|---|
| 1P3D | 0.33 (1136) | 896, 0.22 / 0.17 | 0.91 | 0.85 | 0.85 (ISL 1136) | right: 0.34 vs 0.14 |
| 2P2D | 1.00 (1648) | 1648, 1.01 / 0.76 | 0.86 | 0.86 | 0.85 (ISL 1728; bracketed seeds 0.85, third seed < 0.84) | left 0.47 / right 0.44 vs 0.22 / 0.22 |
| 3P1D | 3.00 (1888) | 1920, 3.79 / 2.84 | 1.04 | 0.87 | 0.96 (ISL 1984) | left: 0.13 vs 0.14 |

How to read the half-width: it is the distance in log₁₀ρ from the peak to where η falls to 80% of the peak value. "Steep side" means the side where the split runs out of its scarcer phase. The other side of each peak never falls below 80% inside the range.

Grid spacing is now about 0.05–0.3 decades. Peak locations are still ±1 point, and the left end is single-seed noisy: 1P3D's η is 0.84, 0.78, 0.91 at ISL 320, 576, 896.

Colocated serving: η is 0.93–1.17 at every workload, and it beats the best split by 1.01× to 1.45×.

## Verdicts

- **H1 (each split's η peaks near its ρ*): supported.**
  - The 2P2D peak sits exactly on ρ* (ISL 1648, ρ 1.01). It is within 5% of ISL 1728, so it is ambiguous by one point. ISL 1728 is ahead of 1568 at the two seeds where both are bracketed (0.85 vs 0.79–0.81); ISL 1648 has one seed.
  - 1P3D peaks 0.18 decades below ρ*, and 3P1D 0.10 decades above. At their own tent-peak ISLs they reach 0.85 and 0.87, below the off-ρ* peaks (0.91 and 1.04).
  - The offsets come from layout-specific efficiencies (see the next section). With its own U_P (0.85) and its measured decode efficiency (about 0.87 of the refit value), 3P1D's prefill and decode capacities balance at ISL ≈ 1920 (18.8 vs 18.1 rps), not at 1888. 1P3D's lower U_P (0.61) moves its balance point the other way.
- **H2 (the peak moves 1P3D → 2P2D → 3P1D as ρ rises): supported.** The peaks are at ISL 896 → 1648 → 1920 (ρ 0.22 → 1.01 → 3.79). 1P3D is the best split up to ρ ≈ 0.5, 2P2D from there to ρ ≈ 2.3, and 3P1D above that.
- **H3 (peak sharper or rounder than the tent): rounder for 2P2D and 1P3D.**
  - Measured directly at ρ* = 1, 2P2D reaches η 0.86, not the tent's cusp of 1. It stays within 80% of the peak about twice as far as the tent predicts on both sides (0.44–0.47 vs 0.22 decades).
  - 1P3D peaks at 0.91 and falls off 2.4× more slowly on its steep side (0.34 vs 0.14 decades).
  - 3P1D follows the tent on its steep (decode-bound) side, 0.13 vs 0.14. Its peak is slightly above 1 because the shared U_P under-credits 3P1D's prefill pool.
  - The flat side of every split tracks the tent closely.
- **H4 (where colocated wins and where it loses): it wins everywhere; it ties at the prefill-heavy extreme.**
  - The margin is largest between two split peaks (1.45× at ISL 1840, 1.33× at 1888) and at the decode-heavy end (1.24–1.32× at ISL 320–576).
  - It shrinks to 1.06× at ISL 1984 and 1.01× at ISL 2016 (OSL 32). There colocated starts failing on TPOT: each ~140 ms prefill stalls the co-resident decode batch (p90 max gap about 170 ms), and a short-OSL request has few tokens to average it over.
  - With a 97 ms TPOT SLO against 25–30 ms steps, this interference is cheap. That is why the untuned colocated baseline wins.

## What the model got wrong (`model_check.png`, `refit.json`)

- The core sweep's median measured/predicted was 0.71 for 1P3D, 0.89 for 2P2D and 1.09 for 3P1D, so the §7 refit was triggered by 1P3D.
  - The decode efficiency factor is 1.16–1.18 at all three splits on decode-bound cells with OSL ≥ 480. In serving, decode runs about 17% faster than the calibrated `t_step(64, ctx_mid)`. The 3P1D cells near its peak (OSL 160–208) reach only about 0.87 of that. One decode GPU fed by three prefill GPUs falls short of it.
  - The effective prefill utilization depends on the layout: U_P = 0.61 for 1P3D, 0.74 for 2P2D, 0.85 for 3P1D. A pool of prefill GPUs absorbs Poisson bursts inside the TTFT budget, and a single prefill GPU cannot. The top passing rates agree: prefill busy fraction is at most 0.69, 0.75 and 0.84 respectively. That is above 50% in every prefill-bound cell, but far from 1.
- After the refit, the median measured/predicted over all 13 workloads is 0.85 (1P3D), 1.01 (2P2D), 1.08 (3P1D) and 1.02 (colocated).
- Decode-bound cells fail through TTFT, never through TPOT. Within cells whose TTFT passes, TPOT attainment is 100% for every split. When decode slots saturate (mean batch 60–64 of 64), KV-slot backpressure stalls the prefill-to-decode handoff.
  - In the 120 s confirm runs at 2P2D ISL 1568, the seed-1234 passing rate failed at seed 2345 (55%). Failures began about 50 s in. This is experiment 1's "short runs overstate capacity" effect, here for decode-bound cells.
- **ρ has a floor near 0.08** with S = 2048. Prefill costs a flat ~37 ms below 512 tokens (`calibration_extra.json`), so the left extension point (ISL 320, ρ 0.087) is only 0.14 decades past ISL 576. Going lower buys almost nothing.

## Caveats

- **One seed for most cells**, and ~60 s runs. Only the 2P2D ISL 1568/1728/1840 cells have 3 seeds with 120 s runs. Those shift η by up to 0.04, and the decode-bound neighbour (ISL 1568) loses the most. Two of the six confirm crossings (ISL 1568 at seed 2345, ISL 1728 at seed 3456) fail at both tested rates, so they are upper bounds and are excluded from the error bars. The tent-peak and end-point workloads have one seed each.
- **The TTFT SLO is extrapolated** from the three staff HF points, beyond the lengths they cover. ISL 320 has the tightest TTFT/prefill ratio (115 ms vs 37 ms, 3.1×).
- **ISL 2016 (OSL 32) averages TPOT over only 31 tokens**, which makes it especially sensitive to single stalls.
- **The colocated baseline is untuned** (whole-prompt prefill, no chunking). It still wins, so this is not an argument for tuning it. The result is specific to a loose TPOT SLO.
- **η depends on the model.** The refit fungible bound is used throughout. Colocated η exceeding 1 means the bound itself is still about 5% conservative.
- **The run was interrupted once.** The host was killed for idleness at 05:04 during core 3P1D, and resumed at 15:36 from complete result files (see `PROGRESS.md`).

## Corrections and additions

1. **§7 refit, once:** U_P 0.85 → 0.744, the median of the per-split medians. The pooled median, 0.61, would just have been 1P3D's value, since 1P3D has 5 of the 9 prefill-bound cells. Decode efficiency 1.0 → 1.167. After the refit every ρ* gap to the grid was ≤ 0.12 decades, so no workloads were added for ρ*.
2. **§7 peak at the grid edge** (1P3D at ISL 896): added ISL 576 at all three splits and colocated, using refit rate ladders. 1P3D's η there is 0.78, below 0.91, so the peak is interior.
3. **§7 refine, all rates passing:** 3P1D at ISL 896 (calibration ×1.5/1.75/2) and at ISL 576 (refit ×1.5). Later, 3P1D at ISL 320 (extension) as well. All are now bracketed.
4. **Analysis fix:** smoke runs were being merged into goodput cells, which added a spurious error bar at 2P2D ISL 1728. They are now excluded, and no crossing changed.
5. **Extension, at the user's request:** ISL 1136/1648/1888 (refit ρ* of each split) and ISL 320/2016 (beyond both ends). They are run with refit ladders on all three splits and colocated, through `stage.py all`, which ran only the new points.
   - Prefill outside [512, 2000] was measured in `calibration_extra.json`. Re-measured values at 512 and 2000 match the original within 1.1%. `calibration.json` and every existing prediction are unchanged.

## Post-hoc: TPOT SLO from this engine (26 ms)

The course rule (TPOT SLO = 2 × the single-request decode step) applied to our engine gives
2 × 13.0 ms ≈ 26 ms, instead of the staff HF value of 97.2 ms. Re-scoring every run at 26 ms
(`tpot_rescore/tpot26/`) needed 20 extra lower-rate runs (stage `bracket`) to bracket 10 cells. With those runs, every crossing is
bracketed. The new runs leave every 97.2 ms result unchanged.

- **Colocated loses its lead for ρ ≳ 1.** Each 37–143 ms prefill stalls the co-resident decode
  batch, which a 26 ms budget cannot absorb, so colocated's goodput falls to 9–10 rps for
  ISL ≥ 1648.
- **The best split beats colocated by up to 1.26× around ρ 1–4, and by 1.8–1.9× at the prefill-heavy end.** 3P1D
  reaches about 18 rps at ISL 1984–2016.
- **Colocated still wins for decode-heavy work** (ρ < 0.4), by 7–20%. At ρ 0.44 the two are about level (1.06×).
- **Splits lose goodput only where decode runs full.** A 64-request decode step is 22–28 ms, so the decode GPUs must
  run below 64 requests. For example, 3P1D at ISL 896 drops from 3.22 to 1.86 rps, while prefill-bound cells are unchanged.
- The rate ladders were chosen for 97.2 ms, and these are re-scored runs, not runs tuned for 26 ms.
  A real 26 ms target would also call for fewer decode slots and chunked prefill for colocated, both
  fixed in this experiment.

## Correction: decode-bound cells are overstated by short runs

Found later, while comparing against a roofline (`roofline.py`). In decode-bound cells the decode
GPUs run full (mean batch ≈ 64) at 25–28 ms per step, about 1.3× the roofline step and slightly
slower than calibrated. That full-batch rate supports less than the measured goodput:

| cell | sustainable 64/(OSL·step) | measured goodput | arrival window / mean request lifetime |
|---|---|---|---|
| 3P1D ISL 320 | 1.48 rps | 2.42 | 59 s / 52 s |
| 3P1D ISL 896 | 2.15 rps | 3.22 | 54 s / 35–40 s |
| 2P2D ISL 896 | 4.3 rps | 5.15 | 58 s / 30 s |
| 3P1D ISL 1728 | 7.2 rps | 8.31 | 61 s / 13 s |

With long outputs, a request lives almost as long as the ~60 s arrival window. Overload first
fills the free decode slots and then the 16 KV caches each prefill GPU may hold, and arrivals stop
before that backlog is exhausted, so TTFT never fails. Consequences:

- Goodput in decode-bound cells (the decode-heavy side of every split, and probably colocated
  there too) is overstated, by up to ~1.6× for the longest outputs.
- The refit's "decode efficiency 1.17" is mostly this artifact, not faster decode. That shifts
  the refit ρ axis and the decode-side model comparisons.
- Prefill-bound cells are not affected: their requests are short-lived relative to the run.
- The qualitative conclusions (each peak tracks its split; colocated wins under 97.2 ms) rest
  largely on prefill-bound or balanced cells, but decode-heavy η values should be read as upper bounds.
  Fixing this needs runs much longer than the request lifetime (several minutes for OSL ≥ 1000),
  or steady-state measurement windows.
