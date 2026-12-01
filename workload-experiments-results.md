# Workload experiments 5–7: results

One host session on `ee339-team-wu-yu-sun`, branch `jan/workload-experiments` (not pushed), 2026-11-29 02:26–20:58 UTC, plus a
resume on 2026-11-30 02:06–02:12 UTC. Design: `workload-experiments.md`; handoff: `HANDOFF-workload-experiments.md`. The
session was paused on request at 20:57 UTC, with one experiment 6 series unfinished, and resumed later to finish it.

## Experiment 5: burstiness. [results](experiments/05-burstiness/results.md)

Burstiness changes which layout is best. Colocated absorbs bursts in TTFT, because all 4 GPUs can prefill, and pays in
TPOT. Disaggregated layouts keep TPOT flat but queue bursts on fewer prefill GPUs. A: coloc leads from CV 2 (100 / 85 / 41%
at CV 2 / 4 / 8, against 83 / 22 / 8% for 1P3D). B: 2P2D leads up to CV 1, coloc from CV 4. C: 3P1D leads at every CV. No
layout stays at or above 90% at CV ≥ 4 in any workload.

- **GPU time:** about 4.6 h, 53 runs.
- **Deviations:**
  - Instability threshold q4/q2 > 2 instead of > 3 (user decision). A linearly growing queue never exceeds 2.33, so with 3
    no cell would have counted as unstable.
  - Two `source_sha256` values, because of that change.
  - Live headers record TPOT 97.2 ms (`slo.py` copied unchanged); all results are re-scored at 26 ms.
  - B 1P3D was predicted unstable but is stable by the rule (overloaded, with a bounded queue).

## Experiment 5b: workload B goodput vs CV, 2P2D vs coloc. [results](experiments/05b-goodput-cv/results.md)

**Verdict: confirmed.** For workload B the optimal layout switches from 2P2D to colocated as burstiness rises. Each rate
was pooled over two 1,000-request schedules, then the ladder bracketed it and bisected once. Goodput brackets (last
pass / first fail, req/s):

| | coloc | 2P2D |
|---|---|---|
| CV 1 | 8.8 / 9.5 | 12.0 / 13.0 |
| CV 2 | 8.1 / 8.6 | 7.5 / 8.1 |
| CV 4 | 3.5 / 3.9 | < 0.4 (seed 1234, ladder extended below its floor) |

- **Why it switches:** at CV 4, 2P2D's two prefill GPUs can't clear the near-simultaneous bursts within the TTFT SLO at
  any rate. Colocated is TPOT-bound at low CV and TTFT-bound at CV 4.
- **Against experiment 4 at CV 1:** 2P2D 12.15 (crossing) vs 12.23.
- **GPU time:** about 1.7 h. All 35 runs share one `source_sha256`, with 0 foreign GPU samples.
- **Deviations and decisions:**
  - TPOT 26 ms set in `run.py`;
  - a port bug fixed before the gate re-run;
  - the smoke run uses the first 200 of the 1,000-request schedule;
  - 2P2D CV 4 reported as a bound; extended at the user's request to < 0.4 (seed 1234, +1.07 h GPU);
  - the source hash covers only the code that runs.
- **Raw data:** `/home/team/jan/dynamic-disagg/experiments/05b-goodput-cv/raw/`.

## Experiment 5c: workload B goodput vs CV for 3P1D. [results](experiments/05c-goodput-cv-3p1d/results.md)

**Verdict: refuted** under the criterion fixed before the runs: no 2P2D → 3P1D switch.
- **CV 1:** 3P1D brackets at 5.8 / 6.2 req/s (crossing 5.83; experiment 4 had 5.76), far below 2P2D's 12.0.
- **CV 4:** 3P1D brackets at 1.4 / 1.6 (crossing 1.50, pooled 90.25% vs 89.75%). It fails at 1.6 and above, which the
  criterion counts as refuting.

3P1D does beat 2P2D at CV 4 against 5b's extended bound (< 0.4), but coloc (3.5 / 3.9) beats both. The larger prefill
pool helps against bursts, though not enough. At CV 1, 3P1D's single decode GPU makes it the weakest of the three
layouts (TPOT-bound).

- **GPU time:** 1.72 h, 14 runs plus the smoke. One `source_sha256`, 0 foreign GPU samples.
- **Decisions:**
  - CV 2 skipped by the 1.5 h rule;
  - the verdict is kept at the fixed 1.6 threshold, with the extension reported only as context;
  - the 1.6 boundary is read literally;
  - the figure leaves a gap at the unmeasured CV 2;
  - only code was copied from 5b.
- **Raw data:** `/home/team/jan/dynamic-disagg/experiments/05c-goodput-cv-3p1d/raw/`.

## Experiment 5d: completing the workload B CV curves (CV 2 and 3). [results](experiments/05d-goodput-cv3/results.md)

Four new series with 5b's method: 3P1D CV 2, then 2P2D, coloc and 3P1D at CV 3. With 5b and 5c, each layout now has a
goodput curve over CV 1–4 (req/s, 90% crossing):

| CV | coloc | 2P2D | 3P1D |
|---:|---:|---:|---:|
| 1 | 9.41 | 12.15 | 5.83 |
| 2 | 8.36 | 7.76 | 4.90 |
| 3 | 6.80 | 2.43 | ≥ 3.7 |
| 4 | 3.75 | < 0.4 | 1.50 |

- **2P2D vs coloc:** 2P2D wins at CV 1, the two tie at CV 2, and coloc wins from CV 3.
- **2P2D vs 3P1D:** 2P2D collapses between CV 2 and 3, and 3P1D overtakes it in the same interval.
- **Coloc vs 3P1D:** coloc beats 3P1D at every CV.
- **GPU time:** about 2.55 h over two sessions (graceful stop and resume on request). 32 runs, one `source_sha256`,
  0 foreign GPU samples.
- **Decisions:**
  - centers interpolated in log CV;
  - 3P1D CV 3 reported as a lower bound (passes at its 1.6× ceiling; not extended upward);
  - the figure joins only neighbouring measured CVs.
- **Raw data:** `/home/team/jan/dynamic-disagg/experiments/05d-goodput-cv3/raw/`.

## Experiment 6: multi-turn KV policies. [results](experiments/06-multiturn/results.md)

All 11 series are bracketed in round 1; round 2 added nothing. Goodput in conversations/s:

| Layout | R | BF | PK |
|---|---:|---:|---:|
| Coloc | 3.9 | 6.0 (local cache, shared by BF and PK) | 6.0 (local cache, shared by BF and PK) |
| 1P3D | 1.7 | 4.8 | 5.5 |
| 2P2D | 4.6 | 5.8 | 5.8 |
| 3P1D | 2.9 | 2.9 | 2.9 |

Keeping KV between turns pays off wherever prefill is the bottleneck: about 3× on 1P3D, +54% for colocated local cache
(the best result overall, despite a 7% store miss rate), and +26% on 2P2D. On 3P1D the policy doesn't matter, because
the single decode GPU is the limit. PK and BF tie on 2P2D: PK holds more KV on P (11.3 vs 7.2 GB peak), while BF moves
77% more bytes per turn.

- **GPU time:** about 2.7 h, including gates.
- **Deviations:**
  - The store budget excludes the warmup activation peak (user decision), and one budget covers stored and in-flight KV.
  - The stress gate needed three fixes: two OOMs and a `list.remove` bug.
  - The GPU poll interval is 30 s (user decision).

## Experiment 6b: multi-turn shapes matched to workloads A/B/C. [results](experiments/06b-multiturn-shapes/results.md)

Three conversation shapes (`mtA`/`mtB`/`mtC`), each holding exactly one request of workload A/B/C. Every series uses
a finer ladder: 0.2 × center steps plus two bisections. Keeping KV between turns pays off wherever prefill limits the
layout, giving 2.4–3.3× R's goodput, and does nothing where decode does (2P2D/3P1D on `mtA`, 3P1D on `mtB`). The best
layouts follow single-turn: coloc local and 1P3D BF on `mtA` (5.3 conv/s), 2P2D BF on `mtB` (9.6), 3P1D PK on `mtC`
(12.0). BF and PK separate only where PK's recompute (`mtA` 1P3D: BF 5.3 > PK 4.8) or BF's return path (`mtC` 3P1D: PK
12.0 > BF 11.0, the single decode GPU skips returns) hits the bottleneck. Re-bisecting experiment 6's own shape
(`orig`) shows its "1P3D PK > BF" was a coarse-ladder artifact: BF 6.1 beats PK 5.5, and 2P2D BF = PK = 6.5.

- **GPU time:** about 10.7 h (gates 0.2 h, 33 series 9.05 h, `orig` 1.45 h). All 175 ladder runs share one
  `source_sha256`.
- **Deviations and decisions:**
  - the ladder's upward walk stops at 2.0 × center;
  - smoke misses ≤ late returns count as a pass;
  - the source hash covers only the code that runs;
  - a two-pass reorder was cancelled by the user before anything ran under it;
  - one crash (`mtC` 3P1D BF, D-side OOM at r14) was retried once and completed.
- **Gaps:** none. All 33 series and all 11 `orig` series are bracketed and bisected.
- **Raw data:** `/home/team/jan/dynamic-disagg/experiments/06b-multiturn-shapes/raw/`.

## Experiment 7: Azure trace, readjustment interval. [results](experiments/07-readjust/results.md)

On the one segment run (2024-05-16 21:10 UTC, p 0.551), readjusting the layout gains nothing at any interval. Colocated is
the best layout in every window down to 15 s, so U(W) = U½(W) = L(T) = the fixed coloc value of 51.75% (U½(15) − L(180) =
−0.04 pp). This reflects a single competitive layout at this load, not a small gap between close layouts.

- **GPU time:** about 3.5 h.
- **Deviations:**
  - One segment instead of two (user decision): the utilization model predicts the same best layout everywhere.
  - Gate 4 missed twice: coloc got 0.0% at p 0.777, then 51.7% at p 0.551 (user chose p by measured load, then chose to
    continue).
  - 1P3D has no result. It is 2.2× overloaded, hit the launch timeout, and counts as 0 passes.
  - The model underestimates coloc load (decode counted as slot share) and short prefills (there's a ~20 ms floor).

## What is missing

- **Experiment 6:** nothing beyond the design. Goodputs are the last passing rung of the 0.6–1.4× ladder: every series
  is bracketed, so round 2 (which only fills unbracketed series) added no rates.
- **Experiment 7:** segment 1 (dropped by decision); the 1P3D run (timed out); a best-layout attainment of 80–95% (the
  gate 4 target, missed twice).
- **Time lost:**
  - another team's vLLM jobs held the GPUs 07:10–07:27, 07:39–08:01 and 08:44–09:53 UTC;
  - the GPUs sat idle 10:48–16:58 UTC while a question to the user was open.

## Raw data (gitignored, on the host)

- `/home/team/jan/dynamic-disagg/experiments/05-burstiness/raw/` (`cv/`, `smoke/`, launch logs)
- `/home/team/jan/dynamic-disagg/experiments/06-multiturn/raw/` (`round1/`, `gates/`, `smoke/`, `stress/`, launch logs)
- `/home/team/jan/dynamic-disagg/experiments/07-readjust/raw/` (`seg2/`, `smoke/`, launch logs)
- `/home/team/jan/dynamic-disagg/experiments/07-readjust/data/` (the Azure CSVs and the overlap parquet; sha256 in
  `data/README.md`)
- Overlays: `/home/team/jan/overlays/{transformers,plot}`
