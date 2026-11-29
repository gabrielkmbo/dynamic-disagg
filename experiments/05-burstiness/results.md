# Experiment 5: burstiness (CV sweep), p90 TTFT vs p90 TPOT

Spec: `workload-experiments.md`, "Experiment 5". Log: `PROGRESS.md`. Workloads A (576/1472, 5.0 req/s, 400 s), B (1728/320,
8.5 req/s, 240 s), C (1984/64, 11.5 req/s, 180 s); gamma inter-arrival gaps at CV 0.5/1/2/4/8, each schedule scaled so the
last arrival is at exactly n/rate; seed 1234; Qwen3-8B on 4 A100s, `flash2`, 64 slots, 4 NCCL channels. Attainment is joint
(TTFT SLO from `slo.py`, **TPOT 26 ms**) over all n requests.

**Result.** Burstiness hurts every layout, but not equally, so the best layout changes with CV. Colocated absorbs bursts
best in TTFT, because all 4 GPUs can prefill, and pays in TPOT instead. Disaggregated layouts keep TPOT flat, but their
fewer prefill GPUs queue the bursts, so TTFT explodes. At CV ≥ 4 no layout stays above 90% in any workload. In A,
coloc is the clear winner from CV 2 up. In B, 2P2D leads up to CV 1 and coloc from CV 4. In C, 3P1D leads at every CV,
and coloc overtakes 2P2D from CV 2.

![p90 TTFT vs p90 TPOT](p90_all.png)

![attainment vs CV](attainment_cv.png)

Per-workload figures: `p90_{A,B,C}.{png,pdf}`; three panels: `p90_all.{png,pdf}`; attainment: `attainment_cv.{png,pdf}`;
one row per run: `cv.csv`.

## Deviations

- **Instability threshold q4/q2 > 2 instead of > 3 (user decision, 04:00 UTC).** A backlog that grows linearly from
  t = 0 has q4/q2 ≈ (7/8)/(3/8) = 2.33, so the design doc's threshold of 3 can never be reached: under it, no cell
  would be classified unstable (see the table below). The drain condition (> 0.25 × duration) is unchanged.
  `analyze.py` re-applies the rule to the stored ratios, so every run is classified the same way.
  - Runs before the change: all 15 1P3D runs, and 2P2D A CV 1 and CV 0.5. C 1P3D (unstable under the new rule) therefore
    has all 5 CVs; 2P2D A CV 0.5 also ran before the 2P2D launch was stopped. Both are kept and appear in `cv.csv`. On the
    figure they show only as "unstable" markers.
  - The 2P2D launch was stopped at 04:18 UTC, about 3 min into A CV 2 (no file written), and resumed under the new code.
- **Two `source_sha256` values**: `aa53025a…` (1P3D, 2P2D A CV 1 / CV 0.5) and `81bec87d…` (every later run). Only the
  instability threshold in `run.py` differs. Every header shows `engine=flash2`, `nccl_max_p2p_nchannels=4`,
  `model_revision=b968826d9c46…`, `cv` and `arrival_sha256`.
- **TPOT in the run headers is 97.2 ms.** `slo.py` was copied unchanged, as the spec says, so `tpot_slo_s` and the
  live "DONE" attainment in the logs are at 97.2 ms. Every number in this file and in `cv.csv` is re-scored at 26 ms from
  the per-request records, as in experiment 4.
- `source_sha256` hashes `run.py` and `slo.py` from this folder, not every `*.py` as in experiment 4, so analysis
  edits don't change it.

## Runs

53 runs (02:32–07:05 UTC, plus 4 min of gates): 9 stable cells × 5 CVs, C 1P3D × 5 (see above), 2P2D A × 2, 3P1D A × 1.
Every request completed in every run; 0 drain timeouts, 0 crashes. The design doc's "7 stable × 5 + 5 unstable × CV 1"
became 9 stable cells and 3 unstable ones, because two predicted-unstable cells are stable by the rule (next section).
Raw data (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/05-burstiness/raw/` (`raw/cv/`,
`raw/smoke/`, launch logs).

**Gates.**
- `check_engine --engine flash2`: PASS.
- Smoke (2P2D, B, CV 4, first 60 s, 594 requests): header correct, 594/594 completed, no early stop.
- Dispatch lag on the smoke run: p99 0.42 ms, max 0.88 ms (gate < 5 ms).
- During the runs, p99 dispatch lag was ≤ 2.6 ms in 52 of 53 runs. The exception is 1P3D A CV 8: p99 186 ms, max
  194 ms. Lag counts in TTFT by design (arrival = scheduled time). That run overlapped the experiment 6 CPU tests
  (niced, 4 gloo processes), which may have contributed; it can't be separated after the fact.
- Realized gap CV: 0.49–0.50, 0.96, 2.04–2.07, 4.09–4.11 (all within 10%), and 7.36–7.39 at CV 8 (recorded, not
  regenerated). Normalization factor at CV 1: 0.985–0.987 (`arrivals.json`).

## Instability decisions vs the prediction table

| Cell | Predicted | q4/q2 median TTFT | drain / duration | Rule (> 2, used) | Rule (> 3, spec) | Agrees? |
|---|---|---:|---:|---|---|---|
| A 2P2D | unstable | 2.95 | 0.42 | unstable | stable | yes |
| A 3P1D | unstable | 2.65 | 1.79 | unstable | stable | yes |
| B 1P3D | unstable | 2.33 | 0.08 | stable | stable | **no** |
| B 3P1D | borderline | 3.38 | 0.22 | stable | stable | (borderline) |
| C 1P3D | unstable | 2.34 | 0.58 | unstable | stable | yes |
| A coloc, A 1P3D, B coloc, B 2P2D, C coloc, C 2P2D, C 3P1D | stable | 0.82–1.00 | ≤ 0.07 | stable | stable | yes |

- **B 1P3D** is overloaded but not diverging. Its single prefill GPU is 98% busy: about 113 ms per 1728-token
  prefill gives roughly 8.8 req/s against 8.5 offered. p90 TTFT is 13–28 s and attainment ≤ 4% at every CV, but the
  queue stays bounded (drain 19–22 s). Experiment 4's 5.9 req/s is SLO goodput, not capacity.
- **B 3P1D** is decode-bound: one decode GPU, mean batch 62–63 of 64, p90 TPOT 50–54 ms, and waiting for a slot counts
  toward TPOT. It drains in 0.22× the duration, just under the 0.25 cutoff.

## p90 TTFT, p90 TPOT and attainment per run

Busy fractions are the mean over GPUs of each pool, measured from t0 to the last arrival. Colocated GPUs appear in both
pools.

| WL | Layout | CV | realized CV | p90 TTFT (ms) | p90 TPOT (ms) | attainment (%) | drain (s) | mean decode batch | P busy | D busy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | coloc | 0.5 | 0.50 | 62 | 21.2 | 100.0 | 25.0 | 35.5 | 0.06 | 0.94 |
| A | coloc | 1 | 0.96 | 62 | 21.4 | 100.0 | 24.5 | 35.6 | 0.06 | 0.94 |
| A | coloc | 2 | 2.07 | 63 | 21.9 | 100.0 | 26.9 | 35.6 | 0.06 | 0.94 |
| A | coloc | 4 | 4.09 | 190 | 23.6 | 85.5 | 25.1 | 36.9 | 0.06 | 0.93 |
| A | coloc | 8 | 7.37 | 798 | 24.2 | 41.1 | 27.9 | 38.0 | 0.06 | 0.92 |
| A | 1p3d | 0.5 | 0.50 | 54 | 23.4 | 100.0 | 27.7 | 51.6 | 0.23 | 0.99 |
| A | 1p3d | 1 | 0.96 | 78 | 23.5 | 100.0 | 27.0 | 51.9 | 0.23 | 0.99 |
| A | 1p3d | 2 | 2.07 | 206 | 23.7 | 82.7 | 29.9 | 50.7 | 0.23 | 0.99 |
| A | 1p3d | 4 | 4.09 | 5,072 | 26.0 | 21.9 | 28.0 | 52.2 | 0.24 | 0.98 |
| A | 1p3d | 8 | 7.37 | 9,341 | 25.7 | 7.7 | 37.7 | 51.8 | 0.24 | 0.99 |
| A | 2p2d | 0.5 | 0.50 | 117,400 | 31.6 | 8.1 | 170.6 | 60.9 | 0.09 | 0.99 |
| A | 2p2d | 1 | 0.96 | 115,100 | 32.8 | 6.4 | 167.5 | 61.4 | 0.09 | 0.99 |
| A | 3p1d | 1 | 0.96 | 593,500 | 45.8 | 3.2 | 716.7 | 62.8 | 0.03 | 0.99 |
| B | coloc | 0.5 | 0.49 | 135 | 23.2 | 100.0 | 4.8 | 14.6 | 0.25 | 0.74 |
| B | coloc | 1 | 0.96 | 135 | 24.5 | 97.7 | 4.8 | 14.8 | 0.25 | 0.74 |
| B | coloc | 2 | 2.05 | 239 | 26.6 | 83.7 | 4.8 | 15.2 | 0.25 | 0.74 |
| B | coloc | 4 | 4.11 | 699 | 29.4 | 51.8 | 6.2 | 16.3 | 0.25 | 0.71 |
| B | coloc | 8 | 7.36 | 2,135 | 38.6 | 17.3 | 6.3 | 22.7 | 0.25 | 0.58 |
| B | 1p3d | 0.5 | 0.49 | 13,020 | 16.2 | 4.1 | 19.5 | 13.5 | 0.98 | 0.99 |
| B | 1p3d | 1 | 0.96 | 14,240 | 16.2 | 0.7 | 19.4 | 13.5 | 0.98 | 0.99 |
| B | 1p3d | 2 | 2.05 | 13,160 | 16.3 | 1.2 | 20.6 | 13.5 | 0.98 | 0.99 |
| B | 1p3d | 4 | 4.11 | 23,230 | 16.3 | 0.4 | 22.1 | 13.5 | 0.97 | 0.98 |
| B | 1p3d | 8 | 7.36 | 27,510 | 16.3 | 0.4 | 21.1 | 13.5 | 0.98 | 0.99 |
| B | 2p2d | 0.5 | 0.49 | 121 | 19.7 | 100.0 | 5.3 | 25.3 | 0.50 | 0.99 |
| B | 2p2d | 1 | 0.96 | 199 | 20.3 | 100.0 | 5.2 | 25.5 | 0.50 | 0.99 |
| B | 2p2d | 2 | 2.05 | 526 | 21.3 | 84.1 | 5.3 | 26.0 | 0.51 | 0.98 |
| B | 2p2d | 4 | 4.11 | 1,897 | 23.0 | 34.1 | 8.1 | 27.3 | 0.51 | 0.96 |
| B | 2p2d | 8 | 7.36 | 4,610 | 27.5 | 11.8 | 7.7 | 32.9 | 0.51 | 0.89 |
| B | 3p1d | 0.5 | 0.49 | 34,620 | 50.2 | 2.2 | 52.8 | 62.1 | 0.29 | 0.98 |
| B | 3p1d | 1 | 0.96 | 34,820 | 50.9 | 1.2 | 51.8 | 62.6 | 0.30 | 0.98 |
| B | 3p1d | 2 | 2.05 | 32,630 | 51.6 | 1.2 | 52.7 | 62.3 | 0.30 | 0.98 |
| B | 3p1d | 4 | 4.11 | 35,180 | 53.7 | 0.9 | 53.2 | 62.6 | 0.30 | 0.97 |
| B | 3p1d | 8 | 7.36 | 40,890 | 54.0 | 0.5 | 53.3 | 63.0 | 0.30 | 0.97 |
| C | coloc | 0.5 | 0.49 | 145 | 24.9 | 97.5 | 1.0 | 4.1 | 0.38 | 0.61 |
| C | coloc | 1 | 0.96 | 146 | 27.4 | 84.0 | 1.0 | 4.2 | 0.38 | 0.61 |
| C | coloc | 2 | 2.04 | 307 | 36.2 | 62.1 | 1.0 | 4.7 | 0.38 | 0.56 |
| C | coloc | 4 | 4.10 | 1,020 | 54.0 | 28.4 | 1.5 | 7.6 | 0.38 | 0.38 |
| C | coloc | 8 | 7.39 | 2,656 | 97.0 | 7.4 | 2.7 | 14.6 | 0.38 | 0.23 |
| C | 1p3d | 0.5 | 0.49 | 93,440 | 14.0 | 0.3 | 104.6 | 2.1 | 0.99 | 0.99 |
| C | 1p3d | 1 | 0.96 | 94,530 | 14.0 | 0.4 | 104.8 | 2.1 | 0.99 | 0.99 |
| C | 1p3d | 2 | 2.04 | 91,830 | 13.9 | 0.4 | 105.3 | 2.1 | 0.98 | 0.99 |
| C | 1p3d | 4 | 4.10 | 94,060 | 13.9 | 0.4 | 106.5 | 2.1 | 0.98 | 0.98 |
| C | 1p3d | 8 | 7.39 | 90,180 | 13.9 | 0.3 | 105.9 | 2.1 | 0.98 | 0.99 |
| C | 2p2d | 0.5 | 0.49 | 189 | 15.2 | 100.0 | 1.0 | 5.2 | 0.76 | 0.98 |
| C | 2p2d | 1 | 0.96 | 375 | 15.3 | 96.6 | 1.1 | 5.3 | 0.76 | 0.98 |
| C | 2p2d | 2 | 2.04 | 1,105 | 15.4 | 55.1 | 1.0 | 5.4 | 0.76 | 0.96 |
| C | 2p2d | 4 | 4.10 | 3,016 | 15.4 | 16.6 | 3.1 | 6.0 | 0.76 | 0.86 |
| C | 2p2d | 8 | 7.39 | 7,043 | 15.4 | 7.2 | 5.9 | 6.2 | 0.75 | 0.82 |
| C | 3p1d | 0.5 | 0.49 | 132 | 17.4 | 100.0 | 1.1 | 11.9 | 0.49 | 0.97 |
| C | 3p1d | 1 | 0.96 | 179 | 18.5 | 100.0 | 1.1 | 12.1 | 0.50 | 0.97 |
| C | 3p1d | 2 | 2.04 | 414 | 20.2 | 95.2 | 1.1 | 12.9 | 0.51 | 0.95 |
| C | 3p1d | 4 | 4.10 | 1,435 | 21.7 | 51.1 | 1.8 | 16.1 | 0.51 | 0.80 |
| C | 3p1d | 8 | 7.39 | 3,357 | 22.0 | 17.4 | 3.3 | 21.1 | 0.51 | 0.64 |

## How the ranking changes with CV

**A (decode-heavy, 576/1472).** At CV ≤ 1, coloc and 1P3D both reach 100%. 1P3D has the better p90 TTFT at CV 0.5
(54 vs 62 ms) and coloc the better p90 TPOT (21.4 vs 23.5 ms). From CV 2, coloc pulls ahead: 100 / 85 / 41% at
CV 2 / 4 / 8, against 83 / 22 / 8% for 1P3D. 1P3D's single prefill GPU is only 23% busy on average, but a burst queues
behind it: p90 TTFT is 5.1 s at CV 4 and 9.3 s at CV 8. Coloc spreads each burst over 4 prefill-capable GPUs, so its
p90 TTFT is still 190 ms at CV 4. TPOT barely moves for either layout (decode-bound, 21–26 ms). 2P2D and 3P1D lack the
decode capacity for 5 req/s at any CV: p90 TTFT 115 s and 594 s, drains of 168 s and 717 s.

**B (middle, 1728/320).** At CV ≤ 1, 2P2D is best (100% at both CVs, p90 TPOT 20 ms), with coloc close behind (100%,
then 97.7%). At CV 2 they tie (84%). From CV 4, coloc leads: 52 vs 34% at CV 4 and 17 vs 12% at CV 8. The two layouts
fail differently. 2P2D's p90 TPOT stays at 21–28 ms, but its two prefill GPUs queue the bursts, giving p90 TTFT of 1.9 s
at CV 4. Coloc keeps TTFT lower (0.7 s at CV 4) and pays in TPOT instead: prefills interrupt decode, and p90 TPOT rises
from 24.5 to 38.6 ms. 1P3D (prefill-saturated) and 3P1D (decode-saturated) stay below 5% at every CV.

**C (prefill-heavy, 1984/64).** 3P1D leads at every CV: 100 / 100 / 95 / 51 / 17%. 2P2D is second at CV ≤ 1 (100,
then 97%) but falls below coloc from CV 2 (55 vs 62% at CV 2, 17 vs 28% at CV 4), because two prefill GPUs can't
absorb the bursts. Coloc's misses are almost all TPOT: p90 TPOT goes 25 → 27 → 36 → 54 → 97 ms over CV 0.5 → 8,
because whole 1984-token prefills interrupt the decode batch. Coloc already fails the 90% bar at CV 1 (84%). 1P3D is
unstable (prefill capacity about 7.6 req/s against 11.5 offered).

**Across workloads.** The more prefill GPUs a layout has, the better it holds TTFT under bursts. Colocated has the most
prefill-capable GPUs, so it degrades most gracefully in TTFT, but in B and C the price is TPOT. The disaggregated
layouts keep TPOT flat (decode isolation) until decode slots saturate. CV 8 with about 2,000 requests is a handful of
large bursts, so read its points as indicative.
