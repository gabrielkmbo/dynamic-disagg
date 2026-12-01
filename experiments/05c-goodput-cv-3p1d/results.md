# Experiment 5c: workload B goodput vs CV for 3P1D (a 2P2D → 3P1D switch?)

The method is exactly 5b's (`workload-experiments.md` "Experiment 5b", `HANDOFF-5b.md`), on layout 3P1D:
- workload B (ISL 1728, OSL 320), TTFT SLO 443 ms, TPOT 26 ms;
- `flash2`, 64 slots, 4 NCCL channels;
- two seeds (1234, 2345) × n = 1,000, pooled; a rate passes at ≥ 90% pooled, and seed 2345 is skipped below 80%;
- early stop at more than 20% known failures;
- ladder: ±0.15 × center steps, one bisection.

Centers were 5.8 (CV 1) and 2.6 (CV 4). 2P2D and coloc come from 5b. Log: `PROGRESS.md`.

## Verdict: **refuted** (under the criterion fixed before the runs)

The criterion compares against 5b's 2P2D: CV 1 last pass 12.0, first fail 13.0; CV 4 first fail 1.6.
- **CV 1:** 2P2D's last pass (12.0) exceeds 3P1D's first fail (6.2). This half holds.
- **CV 4:** 3P1D's last pass is **1.4**. It fails at 1.6 and at every higher rate tested (1.8, 2.2, 2.6). So "3P1D fails
  at every rate down to 1.6 at CV 4" holds, which **refutes** the switch. 3P1D's last pass does not exceed 1.6.

This is a near miss. The 90% crossing is 1.50 req/s: 1.6 pooled 89.75%, 1.4 pooled 90.25%.

**Context that doesn't change the verdict:**
- 5b's later extension measured 2P2D at CV 4 below 0.4 req/s (seed 1234). Against that, 3P1D (1.4) does beat 2P2D at
  CV 4 by more than 3×. The fixed criterion uses 1.6, 2P2D's first fail as it stood when the criterion was set, and it
  isn't changed after the fact.
- At CV 4 neither disaggregated layout comes close to colocated (3.5 / 3.9).
- The larger prefill pool helps 3P1D against 2P2D at high CV, but not enough to clear the 1.6 bar. And at CV 1, its
  single decode GPU makes it the worst of the three.

![goodput vs CV, three layouts](goodput_cv_3layouts.png)

![attainment vs rate](attainment_rate.png)

`goodput_cv_3layouts.png` shows each series' 90% crossing, with a bar from last pass to first fail. 2P2D at CV 4 is a
downward arrow at its lowest failing rate (0.4, seed 1234). 3P1D has no CV 2 point (see Decisions).

## 3P1D per series

| CV | Center | Last pass | First fail | 90% crossing | Rates tested: pooled % (seed 1234 / seed 2345) |
|---:|---:|---:|---:|---:|---|
| 1 | 5.8 | 5.8 | 6.2 | 5.83 | 5.8: 94.5 (94.3 / 94.7); 6.7: 6.9 (6.9 / —); 6.2: 34.1 (34.1 / —) |
| 4 | 2.6 | 1.4 | 1.6 | 1.50 | 2.6: 83.3 (85.9 / 80.7); 2.2: 86.3 (88.4 / 84.2); 1.8: 88.3 (89.5 / 87.2); 1.4: 90.2 (91.3 / 89.2); 1.6: 89.8 (90.7 / 88.8) |
| 2 | — | — | — | — | not run (the CV 2 launch rule; see Decisions) |

"—" for seed 2345 means seed 1234 was below 80%, so the pool couldn't reach 90% and seed 2345 was skipped. The CV 1
crossing at 6.2 uses seed 1234 alone for that reason. One row per run is in `goodput_cv.csv`, one per series in
`series.csv`.

## Failure causes at the bracketing rates

Counts are per seed (1234 / 2345) of failing requests: TTFT only, TPOT only, both, or never dispatched because of the
early stop.

| CV | Rate | Result | TTFT only | TPOT only | Both | Not dispatched |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 5.8 | pass | 0 / 0 | 57 / 53 | 0 / 0 | 0 / 0 |
| 1 | 6.2 | fail | 0 / — | 224 / — | 0 / — | 435 / — |
| 4 | 1.4 | pass | 87 / 108 | 0 / 0 | 0 / 0 | 0 / 0 |
| 4 | 1.6 | fail | 93 / 112 | 0 / 0 | 0 / 0 | 0 / 0 |

- **CV 1:** 3P1D is decode-bound. It has a single decode GPU, so waiting for a decode slot and a full batch push TPOT
  over 26 ms (TPOT-only failures, then early stop).
- **CV 4:** it's TTFT-bound, like 2P2D. Three prefill GPUs absorb bursts better than two (TTFT failures stay at 9–11%
  down to 1.4 req/s, where 2P2D sits at 14–18% even at 0.4), but not as well as four colocated GPUs.

## Comparison with 5b and experiment 4

Goodput is in req/s: last pass / first fail (90% crossing).

| CV | coloc (5b) | 2P2D (5b) | 3P1D (5c) | Best |
|---:|---|---|---|---|
| 1 | 8.8 / 9.5 (9.41) | 12.0 / 13.0 (12.15) | 5.8 / 6.2 (5.83) | 2P2D |
| 2 | 8.1 / 8.6 (8.36) | 7.5 / 8.1 (7.76) | not run | coloc ≈ 2P2D |
| 4 | 3.5 / 3.9 (3.75) | < 1.6 in the ladder; < 0.4 with the extension (seed 1234) | 1.4 / 1.6 (1.50) | coloc |

- **Ranking at CV 4:** coloc > 3P1D > 2P2D. 3P1D's crossing is 0.40× coloc's and more than 3.7× 2P2D's bound.
- **Against experiment 4 at CV 1:** 3P1D's goodput for workload B was 5.76 req/s. 5c measures a last pass of 5.8 and a
  crossing of 5.83, within 1%.

## Co-tenancy

14 runs and 204 `nvidia-smi` samples, 30 s apart. Every sample showed only this experiment's four rank processes:
**0 foreign samples, 0 reruns**. The smoke run had 3 clean samples too.

## Decisions made autonomously

1. **CV 2 launch skipped.** Your rule runs it only if 5c's GPU time so far is under 1.5 h; after launch 1 it was 1.72 h.
   So there is no 3P1D CV 2 point, and CV 2 can't affect the criterion.
2. **The verdict uses the criterion exactly as fixed,** with 1.6 as 2P2D's CV 4 first fail. 5b's later extension
   (2P2D < 0.4) is reported as context only, and doesn't change the verdict.
3. **The 1.6 boundary was read literally.** 3P1D's last pass (1.4) is below 1.6, so "fails at every rate down to 1.6"
   holds: 1.6, 1.8, 2.2 and 2.6 all fail. That gives refuted, not partial.
4. **The 3-layout figure** joins only neighbouring measured CVs, so there is no line through the missing 3P1D CV 2. 2P2D
   at CV 4 is drawn as a downward arrow at 0.4, its lowest failing rate in 5b's `series.csv` with the extension.
5. **Only code was copied from 5b:** `run.py`, `slo.py`, `make_traces.py` and `ladder.py` are byte-identical. 5b's
   one-off `ext_2p2d_cv4.py` wasn't copied. The tags keep 5b's format, and the `3p1d` layout keeps them separate.

## Runs

- **Smoke** (01:37–01:38 UTC): PASS.
- **Launch 1** (3P1D CV 1 + 4): 01:39–03:20 UTC, 14 runs.
- **GPU time:** 1.72 h, under the 2.5 h hard stop.
- **Headers:** every one shows layout `3p1d`, `engine=flash2`, `nccl_max_p2p_nchannels=4`, `model_revision=b968826d…`, the
  CV, the seed, the arrival hash, the realized gap CV, and one `source_sha256` (`2b425e06…`).
- **Raw data** (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/05c-goodput-cv-3p1d/raw/`.
