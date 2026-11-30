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
