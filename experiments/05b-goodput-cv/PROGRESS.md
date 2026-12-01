# Experiment 5b progress (UTC)

Host ee339-team-wu-yu-sun, branch jan/workload-experiments (start at 602dcff, "5b handoff"). Python:
/home/team/kvplace/.venv (unmodified); EXP_OVERLAY=/home/team/jan/overlays/transformers; /home/team/jan/overlays/plot
for analysis. Ports: controller 29610 (constants.py), torchrun master 29620. GPU poll 30 s.

- 21:36 start; tip 602dcff has HANDOFF-5b.md and the "Experiment 5b" section. GPUs idle.
- 21:39 port (CPU): experiments/05b-goodput-cv/ from experiment 5's run.py, slo.py, make_traces.py, stage.py:
  - make_traces.py: schedules on demand per (CV, seed, rate), n = 1000, exactly experiment 5's generator per seed;
    realized gap CV (independent of rate): CV 1 → 0.977 / 1.085, CV 2 → 1.942 / 2.018, CV 4 → 3.692 / 3.883 for seeds
    1234 / 2345 (recorded, not regenerated);
  - run.py: per-seed early stop at > 20% known failures (fail_frac 0.2) at TTFT 443 ms and **TPOT 26 ms** (set in
    run.py and recorded as tpot_slo_s; the copied slo.py still holds experiment 4's 97.2 ms, which isn't used);
    instability rule dropped; arrival = t0 + arrival_s; pooling (seed 2345 only if seed 1234 ≥ 80%; pass at ≥ 90%
    pooled over 2,000 requests); co-tenancy thread on rank 0 (nvidia-smi every 30 s into the log and header; a run
    with a foreign pid is rerun once as the next _vN, a second flagged run is kept); tags
    {layout}_cv{cv}_r{rate}_s{seed}; source_sha256 over system/*, transfer.py, constants.py, run.py, slo.py,
    ladder.py, make_traces.py;
  - ladder.py: stateless walk() as in 6b, ±0.15 × center within 0.4–1.6×, one bisection, 2 significant figures;
  - stage.py: launches coloc CV 1+4, 2P2D CV 1+4, coloc CV 2, 2P2D CV 2; 3.5 h limit from the first GPU launch
    (raw/first_launch_epoch); crash rule (relaunch once; a (rate, seed) that crashes twice counts its rate as failed);
  - analyze.py: replays the ladders, brackets, crossings, verdict (criterion as in the design doc), failure causes,
    co-tenancy summary, goodput_cv.csv, series.csv, goodput_cv.png, attainment_rate.png.
- 21:39 CPU check on synthetic run files (outside raw/): ladders bracket and bisect once, the seed gate skips seed
  2345 below 80%, a foreign-sample run is rerun once (_v2), verdict computed. `stage.py cv --dry`: first rates
  coloc CV 1 9.5, CV 4 5.0; 2P2D CV 1 12.0, CV 4 4.0; coloc CV 2 7.5; 2P2D CV 2 7.5 (all seed 1234).
- 21:39 first GPU launch (check_engine); 3.5 h limit for new rates: 01:09 UTC
- 21:40 gate check_engine exit 0 ("checks": "PASS")
- 21:40 smoke_2p2d_cv4 launch: next {4: (4.0, 1234)}
- 21:40 smoke_2p2d_cv4 exit 1
- 21:40 smoke_2p2d_cv4: crash at cv 4 r4 s1234; retrying once
- 21:40 smoke_2p2d_cv4 launch: next {4: (4.0, 1234)}
- 21:41 smoke_2p2d_cv4 exit 1
- 21:41 **Decision:** smoke_2p2d_cv4 cv 4 r4 s1234 crashed twice: rate counted as failed, ladder continues
- 21:41 smoke_2p2d_cv4: all ladders done
- 21:41 gates chain done
- 21:41 gate smoke crashed twice in run.py (TypeError: config got `seed`/`cv`/`rate` twice, from make_traces info) —
  a port bug, before any request was served. The crash rule then marked r4 failed, which is meaningless for a gate.
  **Decision:** fix the bug (filter those keys from `info`) and re-run the smoke gate; no ladder run has happened,
  so every measured run carries the fixed code and one source hash. The 3.5 h limit still counts from 21:39.
- 21:41 smoke_2p2d_cv4 launch: next {4: (4.0, 1234)}
- 21:42 smoke_2p2d_cv4 exit 0
- 21:42 gate smoke (re-run) PASS: 2p2d_cv4_r4_s1234_smoke, first 200 requests of the n = 1000 CV 4 seed-1234 schedule
  (realized CV 3.698, arrival_sha256 35419609…). Header engine=flash2, nccl_max_p2p_nchannels=4, model_revision
  b968826d…, cv 4, seed 1234, tpot_slo_s 0.026, ttft_slo_s 0.443, fail_frac 0.2, source_sha256 d7405061…. Co-tenancy:
  2 samples in the log (21:41:49, 21:42:19), apps = our 4 rank pids, 0 foreign. Early stop fired as designed
  (> 40 known failures → stopped at 110 dispatched; 31.0%, 62/200). Dispatch lag p99 0.56 ms.
- 21:42 cv start: launches coloc cv [1, 4], 2p2d cv [1, 4], coloc cv [2], 2p2d cv [2]
- 21:42 cv_coloc_1-4 launch: next {1: (9.5, 1234), 4: (5.0, 1234)}
- 22:28 cv_coloc_1-4 exit 0
- 22:28 cv_2p2d_1-4 launch: next {1: (12.0, 1234), 4: (4.0, 1234)}
- 22:54 cv_2p2d_1-4 exit 0
- 22:54 cv_coloc_2 launch: next {2: (7.5, 1234)}
- 22:55 2P2D CV 4 fails at every rung down to the ladder floor 0.4 × 4.0 = 1.6 req/s (seed 1234 30.5 / 41.2 / 48.9 /
  51.9 / 54.6% at 4.0 / 3.4 / 2.8 / 2.2 / 1.6, all early-stopped; seed 2345 skipped by the 80% gate). Failures are TTFT
  only (r1.6: 203 TTFT-only, 0 TPOT, 251 not dispatched; TTFT p50 272 ms, p90 684 ms; TPOT p90 16 ms). At CV 4 the
  schedule's bursts (gamma shape 1/16, most gaps ≈ 0) stay hundreds of near-simultaneous arrivals at any rate, and two
  P GPUs (~113 ms per 1728-token prefill) can't clear one inside 443 ms. Reported as a bound (goodput < 1.6) per the
  design; the ladder floor isn't extended (fixed before the first launch).
- 23:08 cv_coloc_2 exit 0
- 23:08 cv_2p2d_2 launch: next {2: (7.5, 1234)}
- 23:21 cv_2p2d_2 exit 0
- 23:21 cv end
- 23:23 all 6 series done (23:21); analyze.py: verdict confirmed; results.md written; root report section added.
- 00:30 **Extension (user, option B):** 2P2D CV 4 below the ladder floor, seed 1234 only, n = 1000, same run.py
  (unchanged, same source hash), schedules, SLOs and early stop. ext_2p2d_cv4.py launches one fixed rate at a time:
  0.8; if it fails 0.4, then the midpoint of the bracket (0.6 or 1.2). Stops with a bound if 0.4 fails. A CPU replay of
  the real schedules through a 2-GPU prefill queue (113 ms per prompt, TTFT 443 ms) predicted ~90% TTFT attainment
  near 0.4 req/s. **Decision:** the original 3.5 h limit for new rates (01:09 UTC on 11-30) no longer applies to this
  user-requested extension; estimate ~1.6 h. Results go to raw/cv/ with the usual tags, so seed 2345 can be added later.
- 00:33 ext 2p2d cv 4 launch: r0.8 seed 1234
- 00:54 ext 2p2d cv 4 r0.8: 81.8% -> fail
- 00:54 ext 2p2d cv 4 launch: r0.4 seed 1234
- 01:37 ext 2p2d cv 4 r0.4: 85.6% -> fail
- 01:37 ext 2p2d cv 4: 0.4 also fails; bound < 0.4 (not going lower without asking)
- 01:37 ext chain done
- 01:39 extension result folded in: 2P2D CV 4 bound < 0.4 (seed 1234); analyze.py, results.md, root report updated.
