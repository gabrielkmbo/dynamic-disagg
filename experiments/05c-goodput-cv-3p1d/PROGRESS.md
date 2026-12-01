# Experiment 5c progress (UTC)

5b's method (workload-experiments.md "Experiment 5b", HANDOFF-5b.md) on layout 3P1D, to test a 2P2D → 3P1D switch for
workload B as CV rises. Requested by the user on 2026-12-01; runs after 5b's 2P2D CV 4 extension. Host
ee339-team-wu-yu-sun, branch jan/workload-experiments. Python /home/team/kvplace/.venv (unmodified),
EXP_OVERLAY=/home/team/jan/overlays/transformers, /home/team/jan/overlays/plot for analysis. Ports 29610/29620.

Switch criterion (fixed by the user before any 5c run; never changed), against 5b's 2P2D (CV 1 last pass 12.0, first
fail 13.0; CV 4 first fail 1.6, unbracketed below):
- confirmed: at CV 1, 12.0 > 3P1D's first fail, AND at CV 4, 3P1D's last pass > 1.6;
- partial: the brackets overlap at either CV;
- refuted: 3P1D's last pass ≥ 13.0 at CV 1, or 3P1D fails at every rate down to 1.6 at CV 4.

- 00:45 port (CPU): copied 5b's run.py, slo.py, make_traces.py, ladder.py, stage.py, analyze.py (code only).
  run.py, slo.py, make_traces.py, ladder.py byte-identical to 5b's. stage.py: layout 3P1D, centers CV 1 = 5.8,
  CV 4 = 2.6, CV 2 = 5.8; launches 3P1D CV 1 + 4, then CV 2 only if 5c GPU time < 1.5 h; hard stop for new rates
  2.5 h after 5c's first GPU launch; smoke gate 3P1D CV 4 r2.6 seed 1234 first 200 requests. analyze.py: layout
  3P1D, the user's verdict, goodput_cv_3layouts.png (coloc and 2P2D from 5b's series.csv, read-only), exp. 4's
  3P1D CV 1 goodput 5.76. `stage.py cv --dry`: CV 1 → r5.8, CV 4 → r2.6, CV 2 → r5.8 (seed 1234).
- 00:45 **Decision:** 5b's ext_2p2d_cv4.py (a one-off for 5b) is not copied; tags keep 5b's format
  ({layout}_cv{cv}_r{rate}_s{seed}, layout 3p1d), which already separates them.
- 01:37 first GPU launch: no new rate starts after 04:07 UTC
- 01:37 smoke_3p1d_cv4 launch: next {4: (2.6, 1234)}
- 01:38 smoke_3p1d_cv4 exit 0
- 01:38 smoke chain done
- 01:38 gate smoke PASS: 3p1d_cv4_r2.6_s1234_smoke (first 200 requests of the n = 1000 CV 4 seed-1234 schedule,
  realized CV 3.698). Header layout 3p1d, engine=flash2, nccl_max_p2p_nchannels=4, model_revision b968826d…, cv 4,
  seed 1234, arrival_sha256 1a3d41d2…, tpot_slo_s 0.026, ttft_slo_s 0.443, fail_frac 0.2, source_sha256 2b425e06….
  Co-tenancy: 3 samples, our 4 rank pids only, 0 foreign. Attainment 90.0% (180/200), no early stop.
- 01:39 cv start: launches 3p1d cv [1, 4], 3p1d cv [2]
- 01:39 cv_3p1d_1-4 launch: next {1: (5.8, 1234), 4: (2.6, 1234)}
- 03:20 cv_3p1d_1-4 exit 0
- 03:20 **Decision:** CV 2 launch skipped: 5c GPU time 1.72 h >= 1.5 h (rule)
- 03:20 cv end
- 03:20 launch 1 done (01:39–03:20): 3P1D CV 1 pass 5.8 / fail 6.2 (crossing 5.83); CV 4 pass 1.4 / fail 1.6
  (crossing 1.50; pooled 90.25% / 89.75%). 14 runs, 0 foreign co-tenancy samples (204 samples), one source hash.
- 03:20 **Decision:** CV 2 launch skipped (5c GPU time 1.72 h ≥ 1.5 h, the user's rule).
- 03:30 analyze.py: **verdict refuted** (3P1D's CV 4 last pass 1.4 < 1.6 — it fails at every rate down to 1.6).
  **Decision:** keep the fixed 1.6 threshold; 5b's later 2P2D CV 4 extension (< 0.4) is reported as context only.
  **Decision:** the 3-layout figure joins only neighbouring measured CVs (no line across the missing 3P1D CV 2).
  results.md written; root report section added.
