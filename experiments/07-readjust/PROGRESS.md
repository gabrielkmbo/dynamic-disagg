# Experiment 7 progress (UTC)

Host ee339-team-wu-yu-sun, branch jan/workload-experiments. Python: /home/team/kvplace/.venv (unmodified);
EXP_OVERLAY=/home/team/jan/overlays/transformers (transformers 4.51.3, tokenizers 0.21.4, huggingface_hub 0.36.2);
/home/team/jan/overlays/plot (matplotlib 3.11.2, pandas 3.1.1, pyarrow 26.0.1, pytz, tzdata) for prepare.py and analysis.

- 02:33 free RAM 317 GiB, disk 56 GB free. Downloaded both CSVs (data/, gitignored):
  code 691,989,454 B sha256 71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f;
  conv 1,135,195,393 B sha256 a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941.
- 02:38 prepare.py (nice 19, 1 thread, 2 min, 3.0 GB peak RSS; chunked CSV reads): overlap 34,067,132 requests,
  mean 78.9 req/s, hourly 27.6–146.7 req/s, hourly code share 11.2–63.3% (all as in the design doc). Length scaling:
  0.036% clipped to ISL' = 2048 − OSL'; floor of 2 adds 5.3% to code output tokens and 0.5% to conv (design doc says
  ~10% / 1%; computed here as Σ OSL' / Σ OSL/4 − 1 with OSL 1 kept at 1); 16.3% of code requests are prefill-only.
  Utilization model: calibration.json + calibration_extra.json (prefill 256–2032; below 256 the 256–512 line is
  extrapolated) + calibration_decode_small.json (decode batch 1–64); ρ_D = slot utilization b/64 at the Little's-law
  batch b = token rate × step(ctx, b).
- 02:38 **Model degeneracy (asked the user):** the predicted best layout is coloc in every 60 s window of all 519
  candidates (0 changes everywhere), because coloc's score (pooled over 4 GPUs) can never exceed a split layout's
  max(ρ_P, ρ_D). Restricted to split layouts, 3P1D wins every window (0 changes in all 744 candidates; the scaled mix
  is prefill-heavy, 3P1D peak score ≈ 1.5× lower than 2P2D). Segment 1 therefore falls to the tie-break (variance of
  code share): 2024-05-14 17:10 UTC, p 0.591; segment 2 (random): 2024-05-16 21:10 UTC, p 0.777. segments.json and
  predicted timelines are written but **not committed** until the user decides.
- 03:05 **User decision:** run only the random segment (segment 2, 2024-05-16 21:10–21:40 UTC, p 0.777); drop the
  picked segment. prepare.py still computes segment 1 (segment 2 is drawn from candidates not overlapping it) but
  marks it `dropped` and writes no trace or timeline for it. Re-run: traces/seg2.jsonl unchanged (sha256 57709212…,
  136,787 requests, 131,710 scored). Plan is now 4 runs (one per layout), ~2.3 h instead of ~4.4 h.
  traces/ is gitignored (deterministic from prepare.py; sha256 in segments.json). Model's best fixed layout for
  segment 2: coloc (first run, gate 4).
- 03:08 committed segments.json and predicted_timeline_seg2.png; segment choice fixed from here.
- 07:29 calib start: prefill p50 at 64/128/256/512 tokens, 1 GPU (experiments/04's calibrate.py, read-only)
- 07:30 calib end
- 07:30 gate short-prompt prefill calibration (1 GPU, experiments/04's calibrate.py --prefill-only, read-only use) →
  calibration_short.json, p50: 64 → 20.28 ms, 128 → 20.55 ms, 256 → 20.45 ms, 512 → 35.93 ms (exp. 4: 256 → 20.39,
  512 → 35.82). **Prefill has a ~20 ms floor below 256 tokens**; prepare.py's model extrapolated the 256–512 line
  down (≈ 8.5 ms at 64), so it underestimates short-request prefill load and p may be high. Not changed now (segment
  and p committed); gate 4 checks it, and a p adjustment, if needed, will use these points.
- 07:31 smoke/2p2d launch: 2p2d_seg2_smoke, timeout 24 min
- 07:37 smoke/2p2d exit 0
- 07:37 gate smoke (2P2D, first 180 s of seg2 incl. the 60 s lead-in; 14,145 requests, 9,068 scored): PASS on its criteria —
  every record carries ttft_slo_s (per request), tpot_slo_s 0.026, scored and service; no length assertion; 14,145/14,145
  completed; header engine=flash2, nccl_max_p2p_nchannels=4, model_revision b968826d…, source_sha256 b46913cc….
  Scored attainment 0.0% (p90 TTFT 137 s, drain 154 s): 2P2D is prefill-saturated (P busy 318 of ~334 s; the model also
  scores 2P2D ≈ 1.4–1.5 here). Dispatch lag p99 0.2 ms, max 162 ms. (The smoke plan doesn't record p; cut_s=180 marks it.)
