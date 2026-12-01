# Experiment 5d: completing the CV curves for workload B (3P1D CV 2; 2P2D, coloc and 3P1D CV 3)

5d's method is exactly 5b's (`workload-experiments.md` "Experiment 5b", `HANDOFF-5b.md`):
- workload B (ISL 1728, OSL 320), TTFT SLO 443 ms, TPOT 26 ms;
- `flash2`, 64 slots, 4 NCCL channels;
- two seeds (1234, 2345) × n = 1,000, pooled; a rate passes at ≥ 90% pooled, and seed 2345 is skipped below 80%;
- early stop at more than 20% known failures;
- ladder: ±0.15 × center steps within 0.4–1.6×, one bisection.

5d adds the four series that complete the CV curves of 5b (coloc, 2P2D) and 5c (3P1D), to locate where the best
layout changes. It has no switch criterion. Log: `PROGRESS.md`.

## Result

The best layout for workload B changes twice as burstiness rises. 2P2D is best at CV 1, coloc from CV 2 on, and 2P2D
falls off a cliff between CV 2 and CV 3.
- **2P2D → coloc:** the two are level at CV 2 (crossings 7.76 vs 8.36; the brackets touch at 8.1). From CV 3, coloc
  leads by about 3× (6.80 vs 2.43).
- **2P2D → 3P1D:** 2P2D is still ahead at CV 2 (7.76 vs 4.90). By CV 3, 3P1D is ahead: ≥ 3.7 against 2.43. So 3P1D
  overtakes 2P2D **between CV 2 and CV 3**, earlier than 5c's data could show. At CV 4, 3P1D is at 1.50 against
  2P2D's < 0.4.
- **Coloc beats 3P1D at every CV measured:** 9.41 / 8.36 / 6.80 / 3.75 against 5.83 / 4.90 / ≥ 3.7 / 1.50.

![goodput vs CV, three layouts, CV 1-4](goodput_cv_3layouts.png)

`goodput_cv_3layouts.png` combines 5b's and 5c's `series.csv` (read-only) with 5d's. Each point is the 90% crossing,
with a bar from last pass to first fail. Arrows mark unbracketed series: down for 2P2D at CV 4 (< 0.4, seed 1234
extension), up for 3P1D at CV 3 (≥ 3.7).

## All series, CV 1–4 (req/s: last pass / first fail, crossing)

| CV | coloc | 2P2D | 3P1D | Best |
|---:|---|---|---|---|
| 1 | 8.8 / 9.5 (9.41) [5b] | 12.0 / 13.0 (12.15) [5b] | 5.8 / 6.2 (5.83) [5c] | 2P2D |
| 2 | 8.1 / 8.6 (8.36) [5b] | 7.5 / 8.1 (7.76) [5b] | **4.8 / 5.2 (4.90)** [5d] | coloc ≈ 2P2D |
| 3 | **6.8 / 7.2 (6.80)** [5d] | **2.3 / 2.5 (2.43)** [5d] | **≥ 3.7** (unbracketed above) [5d] | coloc |
| 4 | 3.5 / 3.9 (3.75) [5b] | < 0.4 (seed 1234) [5b ext.] | 1.4 / 1.6 (1.50) [5c] | coloc |

## 5d series

| Series | Center | Last pass | First fail | Crossing | Rates tested: pooled % (seed 1234 / seed 2345) |
|---|---:|---:|---:|---:|---|
| 3P1D CV 2 | 4.5 | 4.8 | 5.2 | 4.90 | 4.5: 100 (100 / 100); 5.2: 69.9 (85.7 / 54.1); 4.8: 96.7 (100 / 93.3) |
| 2P2D CV 3 | 2.5 | 2.3 | 2.5 | 2.43 | 2.5: 89.7 (90.4 / 88.9); 2.1: 91.2 (91.6 / 90.8); 2.3: 90.7 (91.4 / 89.9) |
| coloc CV 3 | 5.2 | 6.8 | 7.2 | 6.80 | 5.2: 98.5 (99.1 / 97.9); 6.0: 98.2 (99.3 / 97.0); 6.8: 90.2 (92.7 / 87.6); 7.5: 75.1 (87.7 / 62.5); 7.2: 76.8 (88.7 / 64.8) |
| 3P1D CV 3 | 2.3 | 3.7 | — | — (bound: ≥ 3.7) | 2.3: 98.5; 2.6: 98.3; 3.0: 98.2; 3.3: 97.3; 3.7: 93.7 (98.4 / 89.0) |

**3P1D CV 3 is unbracketed above.** It passes at its ladder ceiling (1.6 × center = 3.7), so its goodput is reported
as a bound. Per seed, 3.0 → 98.8 / 97.6, 3.3 → 98.5 / 96.1. The center (2.3, interpolated) was too low: 3P1D holds up
at CV 3 much better than the interpolation assumed. One row per run is in `goodput_cv.csv`, one per series in
`series.csv`.

## Failure causes at the bracketing rates

Counts are per seed (1234 / 2345): TTFT only, TPOT only, both, or not dispatched because of the early stop.

| Series | Rate | Result | TTFT only | TPOT only | Both | Not dispatched |
|---|---:|---|---:|---:|---:|---:|
| 3P1D CV 2 | 4.8 | pass | 0 / 0 | 0 / 67 | 0 / 0 | 0 / 0 |
| 3P1D CV 2 | 5.2 | fail | 0 / 0 | 143 / 215 | 0 / 0 | 0 / 244 |
| 2P2D CV 3 | 2.3 | pass | 86 / 101 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2P2D CV 3 | 2.5 | fail | 96 / 111 | 0 / 0 | 0 / 0 | 0 / 0 |
| coloc CV 3 | 6.8 | pass | 17 / 39 | 55 / 85 | 1 / 0 | 0 / 0 |
| coloc CV 3 | 7.2 | fail | 22 / 51 | 88 / 160 | 3 / 4 | 0 / 137 |
| 3P1D CV 3 | 3.7 | pass (top rung) | 16 / 32 | 0 / 77 | 0 / 1 | 0 / 0 |

**What limits each layout:**
- **3P1D** is TPOT-bound through CV 2. Its single decode GPU limits it, as at CV 1. At CV 3 it still mostly fails on TPOT
  (seed 2345), and only at CV 4 does TTFT take over.
- **2P2D** is TTFT-bound from CV 2 on. At CV 3 its two prefill GPUs already can't absorb the bursts: every failure is
  TTFT, even at 2.3 req/s.
- **Coloc** at CV 3 fails on both, with TPOT ahead (55–88 vs 17–51 per seed). This is the transition between its
  TPOT-bound low-CV regime and its TTFT-bound CV 4 regime.

## Co-tenancy

32 runs and 315 `nvidia-smi` samples, 30 s apart. Every sample showed only this experiment's four rank processes:
**0 foreign samples, 0 reruns**. Another user's job started on the GPUs only after the graceful stop, and the resume
waited until the GPUs were free.

## Decisions made autonomously

1. **Centers** were interpolated in log CV from the measured crossings. 3P1D CV 2 was biased up to 4.5, which bracketed
   it. 3P1D CV 3's center of 2.3 turned out too low: the series passes at its ceiling of 3.7 and is reported as a bound.
   I didn't extend it upward, because the bound (≥ 3.7 > 2.43) already settles the 2P2D/3P1D crossing. An upward
   extension (about 30 min) would sharpen it.
2. **Graceful stop and resume (user requests).**
   - The stop came at 05:39 UTC: after the coloc CV 3 r5.2 seed-2345 run wrote its result, the launch was ended before
     the next run wrote anything.
   - The resume came at 09:35 UTC, on free GPUs, with finished runs skipped.
   - The first session's 2.5 h stamp is kept as `raw/first_launch_epoch.session1`, and a new clock started at the
     resume. GPU time is about 1.25 h + 1.3 h = 2.55 h.
3. **The figure joins only neighbouring CVs with a measured crossing.** Unbracketed series are arrows: down for 2P2D at
   CV 4, up for 3P1D at CV 3.
4. **Only code was copied from 5c:** `run.py`, `slo.py`, `make_traces.py` and `ladder.py` are byte-identical to 5b's.

## Runs

- **Smoke** (3P1D CV 2, r4.5, first 200 requests; 04:25–04:26 UTC): PASS, with the header and co-tenancy checked.
- **3P1D CV 2:** 04:26–04:47 UTC.
- **2P2D CV 3:** 04:47–05:32 UTC.
- **coloc CV 3:** 05:32–05:39 UTC; stopped, then resumed 09:35–09:55 UTC.
- **3P1D CV 3:** 09:55–10:54 UTC.
- **In all:** 32 runs. Every header shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, `model_revision=b968826d…`, the CV,
  the seed, the arrival hash and one `source_sha256` (`15d88de3…`).
- **Raw data** (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/05d-goodput-cv3/raw/`.
