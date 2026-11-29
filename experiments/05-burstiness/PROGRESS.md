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
- 02:32 cv start: ['1p3d', '2p2d', 'coloc', '3p1d']
- 02:32 cv/1p3d launch: 15 runs (15 not yet done), timeout 135 min
- 02:39 stability 1p3d A CV 1: stable (q4/q2 median TTFT 1.00, drain 27.0 s = 0.07x duration); predicted stable: agrees
- 03:12 stability 1p3d B CV 1: stable (q4/q2 median TTFT 2.33, drain 19.4 s = 0.08x duration); predicted unstable: **disagrees**
- 03:35 stability 1p3d C CV 1: stable (q4/q2 median TTFT 2.34, drain 104.8 s = 0.58x duration); predicted unstable: **disagrees**
- 03:37 **Rule limitation (reported to the user):** 1p3d C CV 1 is clearly overloaded (p90 TTFT 94.5 s, 0.4%, drain
  104.8 s = 0.58× duration) but its q4/q2 median-TTFT ratio is 2.34 < 3, so the rule calls it stable. A backlog that
  grows linearly from t = 0 gives q4/q2 ≈ (7/8)/(3/8) = 2.33, so the threshold of 3 can't be reached without
  superlinear growth. B 1p3d (ratio 2.33, drain 0.08×) is near-critical (prefill ρ ≈ 0.97). Continuing with the rule
  as specified (all CVs run for these cells); analysis will also show a post-hoc classification.
- 03:37 **Dispatch lag at CV 8:** 1p3d_A_cv8 p99 185.8 ms (gate at CV 4: 0.42 ms). Counted in TTFT by design; reported, not tuned.
- 03:54 cv/1p3d exit 0
- 03:54 cv/2p2d launch: 15 runs (15 not yet done), timeout 135 min
- 04:04 stability 2p2d A CV 1: stable (q4/q2 median TTFT 2.95, drain 167.5 s = 0.42x duration); predicted unstable: **disagrees**
- 04:00 **Deviation (user decision): instability threshold q4/q2 > 2 instead of > 3**; drain > 0.25 × duration unchanged.
  run.py `RATIO_THRESHOLD = 2.0`, `is_unstable()` re-applies the rule to stored ratios on resume (stage.py dry run too).
  This changes run.py, so **source_sha256 changes** for runs launched from now on (1p3d's 15 runs and the 2p2d launch
  already running keep aa53025a…). Under the new rule 1p3d C (2.34, 0.58×) would be unstable; its CVs 0.5–8 were
  already run and are kept. 1p3d B (2.33, 0.08×) stays stable.
- 04:18 **Stopped the 2p2d launch** (own processes: stage.py parent 1355132, then torchrun 1401135) after 2p2d A CV 1 came out unstable under the new rule (q4/q2 2.95, drain 167.5 s = 0.42×); the old in-memory code had already run A CV 0.5 (kept, 10.8%) and was ~3 min into CV 2 (no file written). Relaunching cv for 2p2d, coloc, 3p1d with the new run.py.
- 04:18 cv start: ['2p2d', 'coloc', '3p1d']
- 04:18 cv/2p2d launch: 15 runs (10 not yet done), timeout 135 min
- 04:22 stability 2p2d B CV 1: stable (q4/q2 median TTFT 1.00, drain 5.2 s = 0.02x duration); predicted stable: agrees
- 04:42 stability 2p2d C CV 1: stable (q4/q2 median TTFT 0.82, drain 1.1 s = 0.01x duration); predicted stable: agrees
- 04:54 cv/2p2d exit 0
- 04:54 cv/coloc launch: 15 runs (15 not yet done), timeout 135 min
- 05:02 stability coloc A CV 1: stable (q4/q2 median TTFT 0.99, drain 24.5 s = 0.06x duration); predicted stable: agrees
- 05:35 stability coloc B CV 1: stable (q4/q2 median TTFT 1.00, drain 4.8 s = 0.02x duration); predicted stable: agrees
- 05:54 stability coloc C CV 1: stable (q4/q2 median TTFT 1.00, drain 1.0 s = 0.01x duration); predicted stable: agrees
- 06:06 cv/coloc exit 0
- 06:06 cv/3p1d launch: 15 runs (15 not yet done), timeout 135 min
- 06:08 **Note:** slo.py (copied unchanged) records tpot_slo_s = 97.2 ms, so the DONE lines and header attainment are at 97.2 ms. analyze.py scores attainment at TPOT 26 ms from the records (as exp. 4 re-scored). The instability rule doesn't use TPOT.
- 06:25 stability 3p1d A CV 1: unstable (q4/q2 median TTFT 2.65, drain 716.7 s = 1.79x duration); predicted unstable: agrees; other CVs skipped
- 06:30 stability 3p1d B CV 1: stable (q4/q2 median TTFT 3.38, drain 51.8 s = 0.22x duration); predicted borderline: agrees
- 06:53 stability 3p1d C CV 1: stable (q4/q2 median TTFT 1.00, drain 1.1 s = 0.01x duration); predicted stable: agrees
- 07:05 cv/3p1d exit 0
- 07:05 cv end: exit codes {'2p2d': 0, 'coloc': 0, '3p1d': 0}
- 07:20 analysis: analyze.py (scored at TPOT 26 ms, stability re-applied at threshold 2) → cv.csv (53 runs), p90_{A,B,C}, p90_all, attainment_cv; results.md written. GPU time ≈ 4.6 h (gates 02:28–02:32, runs 02:32–07:05).
