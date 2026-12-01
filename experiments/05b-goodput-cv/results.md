# Experiment 5b: workload B goodput vs CV (2P2D vs colocated)

Spec: `workload-experiments.md`, "Experiment 5b". Handoff: `HANDOFF-5b.md`. Log: `PROGRESS.md`. Workload B (ISL 1728,
OSL 320), TTFT SLO 443 ms, TPOT 26 ms, Qwen3-8B on 4 A100s (`flash2`, 64 slots, 4 NCCL channels). Each rate was tested
on two gamma arrival schedules (seeds 1234 and 2345, n = 1,000 each) and passes at ≥ 90% attainment pooled over the
2,000 requests. Each ladder uses ±0.15 × center steps and one bisection.

## Verdict: **confirmed**

The optimal layout for workload B switches from 2P2D to colocated as burstiness rises. Both conditions of the switch
criterion, which was fixed before any run, hold:
- **CV 1:** 2P2D's last pass (12.0 req/s) exceeds coloc's first fail (9.5).
- **CV 4:** coloc's last pass (3.5 req/s) exceeds 2P2D's first fail (1.6, the bottom of its ladder). An extension
  below the floor (seed 1234) puts 2P2D at < 0.4 req/s.

At CV 2 the two layouts are within one step of each other: coloc 8.1 / 8.6 against 2P2D 7.5 / 8.1, crossings 8.36 vs 7.76.
The brackets touch at 8.1 (coloc passes it, 2P2D fails it), so the switch happens around CV 2.

![goodput vs CV](goodput_cv.png)

![attainment vs rate](attainment_rate.png)

## Per series

| Layout | CV | Center | Last pass | First fail | 90% crossing | Rates tested: pooled % (seed 1234 / seed 2345) |
|---|---:|---:|---:|---:|---:|---|
| coloc | 1 | 9.5 | 8.8 | 9.5 | 9.41 | 9.5: 88.5 (88.6 / 88.3); 8.1: 100 (100 / 100); 8.8: 100 (100 / 100) |
| coloc | 2 | 7.5 | 8.1 | 8.6 | 8.36 | 7.5: 98.8 (99.6 / 98.1); 8.6: 84.5 (84.7 / 84.2); 8.1: 96.0 (97.0 / 94.9) |
| coloc | 4 | 5.0 | 3.5 | 3.9 | 3.75 | 5.0: 87.2 (87.9 / 86.4); 4.2: 89.0 (89.4 / 88.5); 3.5: 91.0 (91.8 / 90.1); 3.9: 89.4 (90.0 / 88.8) |
| 2P2D | 1 | 12.0 | 12.0 | 13.0 | 12.15 | 12: 99.0 (98.6 / 99.3); 14: 10.0 (10.0 / —); 13: 37.8 (37.8 / —) |
| 2P2D | 2 | 7.5 | 7.5 | 8.1 | 7.76 | 7.5: 91.3 (91.2 / 91.4); 8.6: 85.8 (85.6 / 86.1); 8.1: 88.3 (88.0 / 88.7) |
| 2P2D | 4 | 4.0 | — | 0.4 (ext.) | — (bound: < 0.4) | 4.0: 30.5; 3.4: 41.2; 2.8: 48.9; 2.2: 51.9; 1.6: 54.6; extension: 0.8: 81.8; 0.4: 85.6 (seed 1234 only) |

How to read the table:
- **"—" for seed 2345** means the 80% gate on seed 1234 skipped it (that rate can't reach 90% pooled).
- **2P2D at CV 4 is unbracketed.** It fails even at the ladder's floor of 0.4 × center (1.6), and also at 0.8 and 0.4
  req/s in the extension below. So its goodput is reported as a bound: < 0.4 req/s.
- **The 2P2D CV 1 crossing** uses seed 1234's attainment at 13, because seed 2345 was skipped there.
- **One row per run** is in `goodput_cv.csv`, and one row per series in `series.csv`.

## Coloc / 2P2D goodput ratio

| CV | Last pass (coloc / 2P2D) | Ratio | Crossings | Ratio |
|---:|---|---:|---|---:|
| 1 | 8.8 / 12.0 | 0.73 | 9.41 / 12.15 | 0.77 |
| 2 | 8.1 / 7.5 | 1.08 | 8.36 / 7.76 | 1.08 |
| 4 | 3.5 / < 0.4 | > 8.7 | 3.75 / < 0.4 | > 9.4 |

## Failure causes at the bracketing rates

Counts are per seed (1234 / 2345) of failing requests: TTFT only, TPOT only, both, or never dispatched or finished
because of the early stop.

| Series | Rate | Result | TTFT only | TPOT only | Both | Not dispatched |
|---|---:|---|---:|---:|---:|---:|
| coloc CV 1 | 8.8 | pass | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| coloc CV 1 | 9.5 | fail | 0 / 0 | 114 / 117 | 0 / 0 | 0 / 0 |
| coloc CV 2 | 8.1 | pass | 0 / 1 | 30 / 50 | 0 / 0 | 0 / 0 |
| coloc CV 2 | 8.6 | fail | 0 / 1 | 153 / 157 | 0 / 0 | 0 / 0 |
| coloc CV 4 | 3.5 | pass | 82 / 99 | 0 / 0 | 0 / 0 | 0 / 0 |
| coloc CV 4 | 3.9 | fail | 100 / 112 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2P2D CV 1 | 12 | pass | 14 / 7 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2P2D CV 1 | 13 | fail | 33 / — | 236 / — | 9 / — | 344 / — |
| 2P2D CV 2 | 7.5 | pass | 88 / 86 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2P2D CV 2 | 8.1 | fail | 120 / 113 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2P2D CV 4 | 1.6 | fail | 203 / — | 0 / — | 0 / — | 251 / — |
| 2P2D CV 4 (ext.) | 0.8 | fail | 182 / — | 0 / — | 0 / — | 0 / — |
| 2P2D CV 4 (ext.) | 0.4 | fail | 144 / — | 0 / — | 0 / — | 0 / — |

**What limits each layout changes with CV:**
- **Colocated** is TPOT-bound at CV 1 and 2: prefills interrupt the decode batch. At CV 4 it becomes TTFT-bound: bursts
  queue for prefill.
- **2P2D** is decode-bound at CV 1 (TPOT failures at 13 req/s). From CV 2 it becomes TTFT-bound.
  - **Why it collapses at CV 4:** the gamma gaps (shape 1/16) put most arrivals in near-simultaneous bursts of hundreds,
    at any rate, so lowering the rate stretches the quiet gaps but barely spreads the bursts.
  - **The arithmetic:** two P GPUs at about 113 ms per 1,728-token prefill can't clear such a burst inside 443 ms.
  - **The result:** 2P2D fails TTFT at every rate down to 1.6 req/s (p50 272 ms, p90 684 ms at 1.6), while colocated's
    four prefill-capable GPUs hold p50 TTFT at 147 ms at 3.5 req/s.

## Extension: 2P2D at CV 4 below the ladder floor (user request)

This extension asked how low 2P2D's goodput at CV 4 goes. It used the same `run.py` (same `source_sha256`), the same
schedules, SLOs, n = 1,000 and early stop, with seed 1234 only. The driver was `ext_2p2d_cv4.py`, which launches one
fixed rate at a time: 0.8, then 0.4.

| Rate | Seed 1234 | TTFT-only failures | Early stop |
|---:|---:|---:|---|
| 0.8 | 81.8% | 182 | no |
| 0.4 | 85.6% | 144 | no |

- **Neither rate reaches 90%, so goodput is < 0.4 req/s,** 0.1 × the original center. I didn't go lower: 0.2 req/s would
  take about 83 min per run.
- **Why it stays low:** attainment rises only slowly as the rate falls. At this burstiness the bursts stay hundreds of
  near-simultaneous requests at any rate; only the gaps between them stretch. Every failure is TTFT.
- **A CPU replay of the same schedules** through a 2-GPU prefill queue (113 ms per prompt) predicted about 86% at 0.8 and
  90% at 0.4. The measured values are 4–5 points lower, as expected for a model that ignores decode interference.
- **Seed 2345** can be added later at the same rates and tags (`2p2d_cv4_r0.8_s2345`, `…_r0.4_s2345`). `analyze.py` then
  pools both seeds.
- **GPU time:** 00:33–01:37 UTC on 2026-12-01, 1.07 h.

## Comparison with experiment 4 (CV 1)

| Layout | 5b, CV 1: last pass / crossing | Experiment 4 goodput (60 s runs, 1 seed) |
|---|---|---:|
| 2P2D | 12.0 / 12.15 | 12.23 |
| coloc | 8.8 / 9.41 | 9.50 |

- **2P2D** reproduces experiment 4 to within 1%.
- **Coloc's** crossing is 1% lower than experiment 4's. Its last pass is 7% lower: 9.5 fails narrowly, at 88.5% pooled
  with both seeds at about 88%.
- **Ranking at CV 1:** 2P2D leads under either method.

## Co-tenancy

35 runs and 212 `nvidia-smi` samples, 30 s apart. Every sample showed only this experiment's four rank processes:
**0 foreign samples, 0 reruns**. No other GPU work overlapped the runs.

## Decisions made autonomously

1. **TPOT SLO 26 ms set in `run.py`.** It's used for early stop and scoring, and recorded as `tpot_slo_s`. The copied
   `slo.py` still holds experiment 4's recorded 97.2 ms, which isn't used. TTFT comes from `slo.slos(1728)` = 443 ms,
   as specified.
2. **The smoke gate crashed twice on a bug in my port.** `config` got `seed`, `cv` and `rate` twice, before any request
   was served. I fixed it and re-ran the gate. The crash rule had marked the smoke rate as failed; that only affects
   the gate plan, not measured data. No ladder run used the buggy code.
3. **The smoke run uses the first 200 requests of the n = 1,000 schedule** at CV 4, seed 1234, rate 4.0, not a
   separate n = 200 schedule.
4. **2P2D CV 4 was first reported as a bound** (< 1.6 req/s), because its ladder's limits were fixed before the first
   launch. Afterwards, at the user's request, the ladder was extended below that floor (seed 1234 only; next section).
   The bound is now < 0.4.
5. **The crossing at a failing rate where seed 2345 was skipped** uses seed 1234's attainment alone (2P2D CV 1 at 13).
6. **`source_sha256` covers only the code that runs** (`system/*`, `transfer.py`, `constants.py`, `run.py`, `slo.py`,
   `ladder.py`, `make_traces.py`), so analysis edits keep one hash. All 35 runs share `d7405061…`.

## Runs

- **Gates:** check_engine PASS (21:40). Smoke PASS after the port fix (21:42): header correct, co-tenancy samples in the
  log, early stop at more than 40 known failures (110 of 200 dispatched).
- **Ladders, 21:42–23:21 UTC:**

  | Launch | UTC | Duration |
  |---|---|---:|
  | coloc CV 1 + 4 | 21:42–22:28 | 46 min |
  | 2P2D CV 1 + 4 | 22:28–22:54 | 26 min |
  | coloc CV 2 | 22:54–23:08 | 14 min |
  | 2P2D CV 2 | 23:08–23:21 | 13 min |

  That's 35 runs. All 6 series finished their ladders (5 bracketed and bisected; 2P2D CV 4 as a bound), well inside the
  3.5 h limit.
- **GPU time:** about 1.7 h (21:39–23:21 UTC), plus 1.07 h for the extension.
- **Headers:** every one shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, `model_revision=b968826d…`, the CV, the seed,
  the arrival hash, the realized gap CV, and one `source_sha256`.
- **Realized gap CV** (n = 1,000, seed 1234 / 2345): CV 1 → 0.977 / 1.085; CV 2 → 1.942 / 2.018; CV 4 → 3.692 / 3.883.
- **Raw data** (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/05b-goodput-cv/raw/`.
