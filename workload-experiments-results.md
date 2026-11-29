# Workload experiments 5–7: results

One host session on `ee339-team-wu-yu-sun`, branch `jan/workload-experiments` (not pushed), 2026-11-29 02:26–20:58 UTC.
Design: `workload-experiments.md`; handoff: `HANDOFF-workload-experiments.md`. The session was stopped early on request,
with experiment 6 almost complete (see "What is missing").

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

## Experiment 6: multi-turn KV policies. [results (interim)](experiments/06-multiturn/results.md)

Round 1, 10 of 11 series complete. Goodput in conversations/s:

| Layout | R | BF | PK |
|---|---:|---:|---:|
| Coloc | 3.9 | 6.0 (local cache, shared by BF and PK) | 6.0 (local cache, shared by BF and PK) |
| 1P3D | 1.7 | 4.8 | 5.5 |
| 2P2D | 4.6 | 5.8 | 5.8 |
| 3P1D | 2.9 | 2.9 | ≥ 2.2 (incomplete) |

Keeping KV between turns helps most where prefill is the bottleneck (1P3D: about 3×). Colocated local cache is the best
result overall, despite a 7% store miss rate. On 3P1D caching doesn't help, because decode is the limit.

- **GPU time:** about 2.6 h, including gates.
- **Deviations:**
  - The store budget excludes the warmup activation peak (user decision), and one budget covers stored and in-flight KV.
  - The stress gate needed three fixes: two OOMs and a `list.remove` bug.
  - The GPU poll interval is 30 s (user decision).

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

- **Experiment 6:**
  - 3P1D PK rates 2.9–5.1 (1 of up to 5 done; that launch was stopped at the requested end);
  - round 2, which by its rule would only add rates for 3P1D PK if still unbracketed;
  - the final `results.md` sections: a paragraph per layout, the memory and traffic table, and store statistics.
  - To resume, follow "To resume" in `experiments/06-multiturn/results.md` (about 25 min of GPU time, then the analysis).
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
