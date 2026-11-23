# Experiment 4 progress (UTC)

Host ee339-team-wu-yu-sun, branch jan/04-workload-split-flash2. Python: /home/team/kvplace/.venv (torch 2.13.0+cu132,
Triton 3.7.1, vLLM 0.30.0) with a Transformers 4.51.3 overlay at /home/team/.claude-jan/jobs/e0cd4fee/overlay
(`pip install --no-deps --target`: transformers 4.51.3, tokenizers 0.21.4, huggingface_hub 0.36.2; 4.51.3 refuses the venv's
tokenizers 0.23.3 / hub 2.3.0). Run with EXP_PY, EXP_TORCHRUN, EXP_OVERLAY set.

- 19:31 start at 8ec33e8; GPUs idle (no compute apps).
- 19:33 step 0: restored 86e0106:experiments/02-workload-split code + inputs; ported to flash2 / 4 NCCL channels / .cu hash /
  ladder stop at 26 ms (`ladder_tpot_slo_s`); `stage.py repro --dry`: 52 entries, 26 longer than 60 s.
- 19:37 step 1.1 check_engine --engine flash2: PASS (prefill top1 4/4, decode top1 30/32, max KL 0.00166; native prefill extension built in ~/.cache/torch_extensions)
- 19:37 step 1.2 calibration (calibrate.py on GPU 0; calibrate_extra on GPU 1 and --decode-only B1-16 on GPU 2 run concurrently).
  Native path ran: runner `Model`, variant flash2, head_dim 128.
  - Memory, 64 slots + ISL 2000 prefill: peak **33.74 / 39.49 GiB** (02: 33.74). Fits.
  - Prefill p50 vs 86e0106 (gqa): 512 39.5→35.8 (−9.3%), 1024 74.7→69.3 (−7.2%), 1536 104.9→98.2 (−6.3%),
    2000 142.3→133.2 (−6.4%); whole grid −5.8 to −9.3%. In range (faster, < 15%). calibrate_extra: 448–2032 −8 to −10%;
    256/320/384 are −44/−28/−26% (02's gqa sits at a flat ~36–37 ms floor there; flash2 scales down to 20 ms at 256).
  - **Decode step B48/B64 vs gqa** (ms, p50): ctx 512 19.03→16.63 (−12.6%), 22.13→18.33 (−17.2%);
    ctx 1024 20.74→19.10 (−7.9%), 24.02→21.76 (−9.4%); ctx 1536 22.37→21.57 (−3.6%), 26.04→25.27 (−3.0%);
    ctx 1984 23.87→23.72 (−0.6%), 28.30→28.35 (+0.2%). Above 5% at ctx ≤ 1024 (the paged FA2 kernel above 54 rows,
    and grouped at 48), so TPOT-limited short/medium-ISL cells will probably move past the 1.2× rung: **round 2 likely**.
  - Batch-1 step (flash2): 13.48 / 12.91 / 12.95 / 13.00 ms at ctx 512/1024/1536/1984 (02: 12.91–13.02). Course rule
    2 × 13.0 = 26 ms, unchanged; SLO stays 26 ms.
- 19:38 step 1.3 smoke: 2p2d ISL 1728 rates {7, 14}, 30 s, ladder_stop off, ladder TPOT 26 ms
- 19:38 smoke/2p2d launch: 2 rates (2+ not yet done), timeout 11 min
- 19:40 smoke/2p2d exit 0
- 19:40 step 1.3 smoke OK: headers engine=flash2, nccl_max_p2p_nchannels=4, tpot_slo_s=0.0972, model_revision b968826d…,
  source_sha256 5f3499aa…. r7: 210/210 completed, 100.0% (ladder@26 ms 100.0%). r14: early stop at 190 dispatched,
  35.0% (ladder@26 ms 25.0%). `attainment_ladder_planned_pct` written.
- 19:40 repro round 1 start
- 19:40 repro/1p3d launch: 65 rates (65+ not yet done), timeout 251 min
- 21:36 repro/1p3d exit 0
- 21:36 repro/2p2d launch: 65 rates (65+ not yet done), timeout 255 min
- 21:36 repro/1p3d exit 0 (1 h 56 min, 64 runs + 1 ladder skip). At 26 ms: 6/13 bracketed (1.07–1.13× g26_gqa),
  7 cells (ISL 1136, 1648–2016) still ≥ 90% at 1.2×. 2p2d launched 21:36.
- 22:00 **Approved deviation (user):** shift the remaining round-1 ladders (coloc, 3p1d) up. 2p2d left running as planned.
  SIGTERM to the `stage.py repro --fg` parent only (PID 2016058, not its group); torchrun 2050201 and ranks
  2050220–2050223 alive afterwards, raw/repro_2p2d.log still being written (22:00:26).
- 22:02 plans/repro_cells.json: coloc and 3p1d rates = sorted({sig2(f · g26_gqa)}) for f in 0.9/1.0/1.1/1.2/1.35
  (stage.py sig2); 1p3d/2p2d unchanged; note in `note_round1_shift`. Original is committed at c38453a. No *.py edited.
- 23:39 repro/2p2d torchrun 2050201 exited (not our child after the parent stop, so no exit code); 63 DONE, 2 SKIP, 0 Traceback in raw/repro_2p2d.log
- 23:40 GPUs free; starting stage.py repro --layouts coloc 3p1d (shifted ladders, cc67100)
- 23:40 repro round 1 start
- 23:40 repro/coloc launch: 65 rates (65+ not yet done), timeout 251 min
- 23:58 **User override:** don't stop at the 10 h GPU budget (HANDOFF operating rules); run round 2 to completion.
- 01:12 repro/coloc exit 0
- 01:12 repro/3p1d launch: 65 rates (65+ not yet done), timeout 307 min
- 03:29 repro/3p1d exit 0
- 03:29 repro round 1 end: exit codes {'coloc': 0, '3p1d': 0}
- 03:31 round 1 done: 229 runs, one source_sha256 (5f3499aa), 0 tracebacks, 0 incomplete non-early-stopped. At 26 ms: coloc 13/13 and 3p1d 13/13 bracketed; 1p3d 8 and 2p2d 6 cells still >= 90% at 1.2x (all '>=').
- 03:31 repro round 2: 14 unbracketed cells at 26 ms: 1p3d@1136(>= -> [9.0, 10.0]), 1p3d@1648(>= -> [7.7, 8.6]), 1p3d@1728(>= -> [6.6, 7.4]), 1p3d@1840(>= -> [6.1, 6.8]), 1p3d@1888(>= -> [6.3, 7.1]), 1p3d@1920(>= -> [6.1, 6.7]), 1p3d@1984(>= -> [5.8, 6.4]), 1p3d@2016(>= -> [6.0, 6.6]), 2p2d@1136(>= -> [6.1, 6.8]), 2p2d@1840(>= -> [15.0, 17.0]), 2p2d@1888(>= -> [15.0, 17.0]), 2p2d@1920(>= -> [15.0, 17.0]), 2p2d@1984(>= -> [14.0, 15.0]), 2p2d@2016(>= -> [14.0, 15.0])
- 03:31 repro round 2 start
- 03:31 repro/1p3d launch: 16 rates (16+ not yet done), timeout 50 min
- 03:35 repro/1p3d exit 0
- 03:35 repro/2p2d launch: 12 rates (12+ not yet done), timeout 40 min
- 03:39 repro/2p2d exit 0
- 03:39 repro round 2 end: exit codes {'1p3d': 0, '2p2d': 0}
- 03:40 round 2 done (03:31–03:39): 14 runs at 1.35×, all early-stopped at 2.6–50.7% (TTFT cliff), 14 ladder skips at 1.5×; 0 tracebacks.
- 03:45 step 4/5: analyze.py --tpot-slo-ms 26 --out-dir tpot26 (52/52 '~'), plain analyze.py for serving.csv; results.md written. matplotlib via a separate --no-deps plot overlay.
