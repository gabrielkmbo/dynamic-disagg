# Experiment 7: Azure 2024 trace, readjustment interval vs per-window upper bound

Spec: `workload-experiments.md`, "Experiment 7". Log: `PROGRESS.md`. One 30-min segment of the merged Azure LLM 2024
code + conversation trace (2024-05-16 21:10–21:40 UTC, plus a 60 s lead-in, the "random" segment), lengths scaled by
1/4, thinned to p = 0.5506 (seed 1234), replayed in real time on coloc, 1P3D, 2P2D and 3P1D (Qwen3-8B, 4 A100s,
`flash2`, 64 slots, 4 NCCL channels). Joint attainment: TTFT SLO `slo.slos(ISL')` per request, TPOT 26 ms.

**Result.** Readjusting the P:D ratio gains nothing on this segment, at any interval. Colocated is the best layout in
**every** window, from 15 s up: in all 120 15-s windows it passes more requests than 3P1D (the closest window by 2
requests), and 1P3D and 2P2D pass nothing. So U(W), U½(W) and L(T) all equal the best fixed layout, 51.75%.

| (percentage points) | Segment 2 |
|---|---:|
| What fast readjustment adds, U½(15 s) − U½(180 s) | −0.04 |
| What lagging costs at 3 min, U½(180 s) − L(180 s) | 0.00 |
| Total, U½(15 s) − L(180 s) | −0.04 |
| Gain of L(180 s) over the best fixed layout (coloc 51.75%) | 0.00 |

U(15 s) = 51.75%, U½(15 s) = 51.71% (the split-half noise), L(T) = 51.75% for every T. All values: `readjust.csv`.

This is the expected direction (the mix barely moves within 30 min), but the size is set by something else: at this load
only one layout is competitive, so there is nothing to switch to. Read it as "no gain because one layout dominates", not
as a measured small gap between close layouts.

![attainment vs window](readjust_vs_window_seg2.png)

![timeline](timeline_seg2.png)

`readjust_vs_window_seg2.{png,pdf}`, `timeline_seg2.{png,pdf}`, `readjust.csv`, `layouts.csv`. The model's prediction is
`predicted_timeline_seg2.png` (coloc best in every minute, which matched the measurement).

## Per layout (scored requests, N = 93,102)

| Layout | Attainment | p50 / p90 TTFT (ms) | p50 / p90 TPOT (ms) | TTFT pass | TPOT pass | Drain (s) |
|---|---:|---:|---:|---:|---:|---:|
| coloc | **51.75%** | 76 / 211 | 21.5 / 49.3 | 77.9% | 62.0% | 2.2 |
| 3P1D | 38.58% | 81 / 253 | 27.0 / 55.0 | 73.6% | 52.5% | 1.7 |
| 2P2D | 0.00% | 213,900 / 310,300 | 22.8 / 44.7 | 0% | 61.4% | 338.7 |
| 1P3D | 0 (no result) | — | — | — | — | — |

TPOT pass counts prefill-only requests (OSL' = 1, TPOT 0) as passing.

- **coloc** is TPOT-bound: the scaled trace's median output is 4 tokens, so one ~40 ms prefill interrupting the decode
  batch breaks the 26 ms TPOT. Conversation requests fare worse than code (joint 38.8% vs 61.5%).
- **3P1D** has prefill headroom (load ≈ 0.74 per P GPU) but one decode GPU: p50 TPOT is already 27 ms.
- **2P2D** is prefill-saturated (load ≈ 1.1 per P GPU): the queue grows for the whole replay.
- **1P3D** is about 2.2× overloaded on its single P GPU. Its run hit the launcher's 66-min timeout with 87,275 of 96,637
  requests completed, and wrote no result file. It is counted as 0 passes. That's safe for every bound here: at 2.2× load,
  the 60 s lead-in alone builds more than 70 s of backlog, so no scored request could meet TTFT, and a layout that never
  passes can't be a window's max.
- The layouts pass rather different requests: 20.0 k pass only on 3P1D, 32.3 k only on coloc, 15.9 k on both. Routing
  per request would gain far more than any per-window layout choice could, but that is outside this experiment's question.

## Deviations and gaps

- **One segment instead of two (user decision).** The utilization model predicted the same best layout (coloc) in every
  60 s window of every candidate, so "most changes" was 0 everywhere and the "picked" segment would only have been a
  tie-break. The user chose to run the random segment only. `prepare.py` still computes the picked one (the random segment
  is drawn from the candidates that don't overlap it) and marks it `dropped`.
- **The model is degenerate for ranking.** Coloc's score (prefill + decode pooled over 4 GPUs) can never exceed a split
  layout's max(ρ_P, ρ_D). Restricted to split layouts, 3P1D wins every window of every candidate as well. It also
  underestimates coloc's load: it counts coloc decode as slot share (b/64), but on a colocated GPU decode costs GPU time.
- **Gate 4 (thinning check) missed twice.**
  - p = 0.7774 (model, peak score 0.85): coloc 0.0% scored attainment, p90 TTFT 186 s; measured offered load 1.061 per GPU.
  - p = 0.5506 (user decision: scale by measured load, p × 0.85 / (1.061 × 1.131 peak/mean minute rate)): coloc 51.7%,
    no backlog (drain 2.2 s) but TPOT-bound; offered load 0.971 per GPU, because decode time doesn't fall with p.
  - Per the handoff the result was kept and the user chose to continue at p 0.5506. Both coloc results are in `raw/seg2/`
    (`coloc_seg2.jsonl` at p 0.777, `coloc_seg2_v2.jsonl` at p 0.551); the analysis uses only runs at the final p.
  - With a target of 80–95% for the best layout, the trace would have needed a much lower p. At p 0.551, three of four
    layouts are overloaded or nearly so, which is why there is nothing to switch to.
- **1P3D has no result** (launch timeout, above). Not rerun: a ~75 min rerun would have pushed experiment 6 past the
  22 h cutoff, and its outcome (0 passes) is determined by the load.
- **GPU time lost to waits:** another team's vLLM jobs held the GPUs 07:10–07:27, 07:39–08:01 and 08:44–09:53 UTC, and
  the GPUs were idle 10:48–16:58 UTC while a question to the user was open. GPU polling was switched from 10 min to 30 s
  (user decision) to catch gaps between the other team's jobs.

## Scaling distortions

- **Floor of 2 output tokens:** it adds 5.3% to code's output tokens and 0.5% to conversation's. The design doc
  expected about 10% and 1%. Here it is computed as Σ OSL' / Σ (OSL / 4) − 1, with OSL 1 kept at 1.
- **Prefill-only requests:** 16.3% of code requests have OSL 1. They stay prefill-only and finish on P.
- **Length clipping:** 0.036% of requests were clipped to ISL' = 2048 − OSL'.
- **Shorter contexts make decode cheaper per token.** At batch 64, a decode step costs 18.3 ms at 512 tokens of context
  and 28.4 ms at 1984, so the scaled workload leans more toward prefill. The measured steps on coloc ran at about 14.9 ms
  with a mean batch of about 13.
- **Prefill has a ~20 ms floor below 256 tokens** (gate 2: 64 → 20.28 ms, 128 → 20.55, 256 → 20.45, 512 → 35.93), and 37% of
  scaled requests are shorter than 256 tokens. Measured prefill averaged 42.7 ms per request on coloc (mean ISL' 528),
  against 37.7 ms in the model (40.9 ms with the gate 2 floor). Short requests therefore cost much more prefill time per
  token than they would unscaled. Together with the 26 ms TPOT on 4-token outputs, this makes the scaled trace much
  harsher on colocated TPOT than the original would be.

## Caveats

The stitched windows come from separate runs. They ignore the queue and KV state a window inherits from a different
layout, reconfiguration time, and KV migration. So U is an optimistic bound and L is optimistic too; only differences
between them are meaningful. Here every difference is 0 within noise.

## Runs and gates

- **Gate 2, short-prompt prefill** (1 GPU): see "Scaling distortions" above.
- **Smoke** (2P2D, first 180 s of the segment at p 0.777): every record carries its TTFT SLO and `scored` flag, there was
  no length assertion, and every request completed.
- **Headers:** `engine=flash2`, `nccl_max_p2p_nchannels=4`, `model_revision=b968826d…`, one `source_sha256` (`b46913cc…`)
  for every run.
- **Dispatch lag:** p99 ≤ 0.2 ms in every run.
- **GPU time:** about 3.5 h (gates 0.1 h, coloc × 2 1.1 h, 1P3D 1.1 h until the timeout, 2P2D 0.6 h, 3P1D 0.5 h).
- **Raw data** (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/07-readjust/raw/`. The trace is
  `traces/seg2.jsonl` (gitignored, regenerated by `prepare.py`; sha256 in `segments.json`), and the CSVs are in `data/`
  (gitignored; sha256 in `segments.json` and `data/README.md`).
