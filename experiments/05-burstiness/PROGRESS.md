# Experiment 5 progress (UTC)

Host ee339-team-wu-yu-sun, branch jan/workload-experiments (start at 8dabb33). Python: /home/team/kvplace/.venv (unmodified)
with overlays copied from /home/team/.claude-jan/jobs/e0cd4fee/:
- EXP_OVERLAY=/home/team/jan/overlays/transformers (transformers 4.51.3, tokenizers 0.21.4, huggingface_hub 0.36.2);
- /home/team/jan/overlays/plot (matplotlib 3.11.2; pandas 3.1.1, pyarrow 26.0.1, pytz, tzdata added for exp. 7), analysis only.

- 02:26 start; GPUs idle (no compute apps); 323 GiB RAM available.
- 02:28 port: make_traces.py (15 traces + arrivals.json). Realized gap CV: CV 0.5 → 0.495–0.497, CV 1 → 0.957–0.959,
  CV 2 → 2.045–2.067, CV 4 → 4.087–4.106 (all within 10%), CV 8 → 7.361–7.391 (below 8, recorded, not regenerated).
  Normalization factor at CV 1: A 0.9869, B 0.9860, C 0.9849 (all in arrivals.json).
- 02:28 run.py / stage.py ported from 04 (ReplayController: arrival = t0 + arrival_s, no early stop, instability rule after CV 1,
  order 1, 0.5, 2, 4, 8). Note: source_sha256 covers system/*.py, system/*.cu, transfer.py, constants.py, run.py, slo.py
  (not the analysis scripts, so analysis edits don't change it). stage.py also has a `smoke` stage for the gate.
  `stage.py cv --dry`: 60 runs.
- 02:30 gate check_engine --engine flash2: PASS (prefill top1 at 33/722/1651/4000; decode top1 6/8, 8/8, 8/8, 8/8; max decode KL 0.00166 at 33, as in exp. 4)
- 02:30 smoke/2p2d launch: 1 runs (1 not yet done), timeout 17 min
- 02:31 smoke/2p2d exit 0
- 02:32 gate smoke OK (2p2d_B_cv4_smoke, first 60 s of B_cv4 = 594 requests, realized CV 3.79): header engine=flash2,
  nccl_max_p2p_nchannels=4, cv=4, arrival_sha256 93de5b4d…, model_revision b968826d…, source_sha256 aa53025a…;
  594/594 completed, early_stopped False, drain_timed_out False, drain 5.6 s. Attainment 28.3% (p90 TTFT 1545 ms, p90 TPOT 24.1 ms;
  the window opens with a burst). Mean decode batch 32.1.
- 02:32 gate dispatch lag (smoke, 594 requests): p50 0.11 ms, **p99 0.42 ms**, max 0.88 ms. Pass (< 5 ms).
