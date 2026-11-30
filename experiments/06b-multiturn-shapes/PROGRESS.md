# Experiment 6b progress (UTC)

Host ee339-team-wu-yu-sun, branch jan/workload-experiments (start at 5287255, "6b handoff"). Python:
/home/team/kvplace/.venv (unmodified); EXP_OVERLAY=/home/team/jan/overlays/transformers (transformers 4.51.3, tokenizers
0.21.4, huggingface_hub 0.36.2); /home/team/jan/overlays/plot for analysis. Live ports 29610/29620, CPU tests
29710/29720, GPU poll EXP_GPU_POLL_S=30.

- 08:35 start; git tip 5287255 has HANDOFF-6b.md and the "Experiment 6b" section. GPUs idle.
- 08:40 port (CPU): copied experiments/06-multiturn/*.py (code only) to experiments/06b-multiturn-shapes/. Changes:
  - conversations.py: SHAPES = mtA 384/64/368, mtB 1536/64/80, mtC 1792/64/16, orig 640/128/192; set_shape(name),
    called by every process from the plan; no hardcoded 640/128/192 or 129/320 left (docstrings and tests included).
  - shape in headers (`shape`, `shape_tokens`), MATCH_KEYS and tags `{shape}_{layout}_{policy}_r{rate}`.
  - ladder.py (new): stateless walk() over the results so far — 1.0 × center, ±0.2 × center steps (down to 0.4 ×),
    then two bisections; 2 significant figures; repeated rates skipped. run.py asks it for each next rate, so a
    relaunch resumes from the finished runs on disk. One launch per series replaces round 1 and round 2.
  - stage.py: predict | smoke | run | orig | analyze; centers = experiment 6's model at the shape × experiment 6's
    ratio, in plans/predicted.json with experiment 4's goodput alongside; orig reads experiment 6's round 1 brackets
    (read-only) and only bisects.
  - analyze.py: per-shape figures (figures/<shape>/), goodput = highest pass and the interpolated 90% crossing,
    goodput_vs_shape (cross-shape figure), mt6b.csv, goodput.csv, single_turn.csv (vs experiment 4).
  - test_gpu.py: engine, BF round trip at mtA's lengths (last turn: 1680 + 368 = 2048 final context; first turn also
    checks the BF delta vs full prefill), smoke check of the 6 runs, delta timing (informative).
- 08:40 **Decision (setup default):** the ladder's upward walk stops at 2.0 × center (5 rungs above 1.0); a series
  still passing there is reported unbracketed above. The design doc gives no upper limit; 2.0 × is above every
  experiment 6 crossing (≤ 1.0 × of its model × ratio).
- 08:40 plans/predicted.json: orig centers reproduce experiment 6's goodput (3.93, 6.01, 1.71, 4.77, 5.52, 4.58, 5.73,
  5.73, 2.94 ×3 vs 3.9, 6.0, 1.7, 4.8, 5.5, 4.6, 5.8, 5.8, 2.9 ×3). `stage.py run --dry`: 33 series, all at 0 runs.
- 08:59 test_cpu.py PASS (nice 19, ports 29710/29720): test_ladder (bracket up/down, unbracketed both ways, repeated
  rates skipped, orig bisection-only, crossing), test_conversations (every shape matches the design table: prompts per
  turn, BF prefill 65/65/65 (orig 129), PK 432/144/80 (orig 320), final context 2048 (orig 1792)), test_kvstore,
  test_controller (all 4 shapes), test_gloo_protocol (all 4 shapes, every (layout, policy), KV round trip exact:
  admit checks 1920 per shape; forced misses; tight budget 56/92/105/59 evictions, 0 returns skipped). 794.5 s.
- 08:59 gate engine start
- 09:00 gate engine exit 0
- 09:00 gate roundtrip start
- 09:01 gate roundtrip exit 0
- 09:01 gate smoke start
- 09:01 smoke_mtA_1p3d_BF launch: center 0, 0 runs done, pass None fail None, next r1, timeout 14 min
- 09:02 smoke_mtA_1p3d_BF exit 0: 1 runs, pass None fail None
- 09:02 smoke_mtA_1p3d_PK launch: center 0, 0 runs done, pass None fail None, next r1, timeout 14 min
- 09:04 smoke_mtA_1p3d_PK exit 0: 1 runs, pass None fail None
- 09:04 smoke_mtB_1p3d_BF launch: center 0, 0 runs done, pass None fail None, next r0.94, timeout 14 min
- 09:06 smoke_mtB_1p3d_BF exit 0: 1 runs, pass None fail None
- 09:06 smoke_mtB_1p3d_PK launch: center 0, 0 runs done, pass None fail None, next r1, timeout 14 min
- 09:07 smoke_mtB_1p3d_PK exit 0: 1 runs, pass None fail None
- 09:07 smoke_mtC_1p3d_BF launch: center 0, 0 runs done, pass None fail None, next r0.83, timeout 14 min
- 09:09 smoke_mtC_1p3d_BF exit 0: 1 runs, pass None fail None
- 09:09 smoke_mtC_1p3d_PK launch: center 0, 0 runs done, pass None fail None, next r1, timeout 14 min
- 09:10 smoke_mtC_1p3d_PK exit 0: 1 runs, pass None fail None
- 09:10 gate smoke exit 0
- 09:10 gates chain done
- 09:00 gate check_engine --engine flash2: PASS.
- 09:01 gate BF round trip (2 GPUs, D 64 slots paged), mtA: **last turn** prompt 1680 + 368 outputs = 2048 final
  context, extracted length 2047 (expected 2047), checksum match, prompt region bitwise identical; decode-written
  columns vs reference prefill 22.1% bitwise, max |Δ| 4.0 (kernels differ, as in exp. 6). **First turn** 384 → 751,
  checksum match, prompt bitwise; BF delta (65 tokens) vs full prefill: same first token, key max |Δ| 2.0. PASS.
- 09:10 gate smoke (1P3D BF and PK per shape, 60 s, rate min(1, 0.3 × center)): 6/6 ok. Headers carry shape and
  shape_tokens; per-turn prefill lengths match the table (0 mismatches); every turn completed, last turns at 2048
  context; 0 evictions; budgets 21.0–21.1 GB; attainment 100%. mtA BF/PK r1: 180 hits, 0 misses; mtB BF r0.94:
  170 hits, 1 miss = 1 late return; mtB PK r1: 0 misses; mtC BF r0.83: 149 hits, 1 miss = 1 late return; mtC PK r1: 0.
- 09:11 **Decision:** the smoke gate's "no store misses" is read as experiment 6's rule (misses ≤ late returns; a BF
  turn may arrive before its KV is back, by design a miss, never a wait). Alternatives: fail the gate on the 2 late
  returns (would change nothing to fix: it's the policy, not a bug), or re-run at lower rate. Chosen: keeps the
  comparison with exp. 6.
- 09:11 **Decision:** source_sha256 now hashes only the code that runs (system/*, transfer.py, constants.py, run.py,
  worker_mt.py, controller_mt.py, kvstore.py, conversations.py, ladder.py, slo.py), not analyze/stage/tests, so
  analysis edits during the runs keep one hash. Alternative: hash every *.py (exp. 6) and freeze analyze.py for 10 h.
  The smoke runs above carry the earlier hash; every ladder run gets the new one.
- 09:11 run start: shapes ['mtA', 'mtB', 'mtC']
- 09:11 ladder_mtA_coloc_R launch: center 2.88, 0 runs done, pass None fail None, next r2.9, timeout 76 min
- 09:30 ladder_mtA_coloc_R exit 0: 4 runs, pass 3.4 fail 3.5
- 09:30 ladder_mtA_coloc_BF launch: center 3.79, 0 runs done, pass None fail None, next r3.8, timeout 76 min
- 09:38 **Reorder (user): coarse pass first, then refinement.** Pass 1 brackets all 33 series (bisections 0); pass 2
  runs the two bisections per series (bisections 2), resuming from pass 1's results on disk. The rates tested are
  the same as the single-pass ladder (walk() is stateless), so results are unchanged; the cost is one more launch per
  series (~1.4 h). ladder.walk / run.py / stage.py take `bisections` from the plan. This changes run.py/ladder.py, so
  **source_sha256 changes**: mtA coloc R and mtA coloc local (running now, full ladder) keep the earlier hash; every
  later run gets the new one. Paused the stage driver (SIGSTOP 2048126, chain 2048125); the running launch
  (torchrun 2053069, mtA coloc local) finishes, then the driver is ended and the two-pass chain starts.
- 09:41 **Reorder cancelled (user: the extra launch overhead isn't worth it).** Stopped the waiting two-pass chain
  (never launched anything), restored run.py / ladder.py / stage.py to 96c27f6 (so the source hash is unchanged
  for every ladder run), and resumed the original driver (SIGCONT). The running launch (mtA coloc local) was never
  interrupted. Order and ladder are as designed: one launch per series, two bisections.
- 09:52 ladder_mtA_coloc_BF exit 0: 6 runs, pass 5.3 fail 5.5
- 09:52 ladder_mtA_1p3d_R launch: center 1.86, 0 runs done, pass None fail None, next r1.9, timeout 76 min
- 10:09 ladder_mtA_1p3d_R exit 0: 4 runs, pass 2.0 fail 2.1
- 10:09 ladder_mtA_1p3d_BF launch: center 3.34, 0 runs done, pass None fail None, next r3.3, timeout 76 min
- 10:37 ladder_mtA_1p3d_BF exit 0: 7 runs, pass 5.3 fail 5.5
- 10:37 ladder_mtA_1p3d_PK launch: center 4.59, 0 runs done, pass None fail None, next r4.6, timeout 76 min
- 10:52 ladder_mtA_1p3d_PK exit 0: 4 runs, pass 4.8 fail 5.0
- 10:52 ladder_mtA_2p2d_R launch: center 2.98, 0 runs done, pass None fail None, next r3, timeout 76 min
- 11:10 ladder_mtA_2p2d_R exit 0: 5 runs, pass 3.6 fail 3.8
- 11:10 ladder_mtA_2p2d_BF launch: center 2.98, 0 runs done, pass None fail None, next r3, timeout 76 min
- 11:28 ladder_mtA_2p2d_BF exit 0: 4 runs, pass 3.5 fail 3.6
- 11:28 ladder_mtA_2p2d_PK launch: center 2.98, 0 runs done, pass None fail None, next r3, timeout 76 min
- 11:47 ladder_mtA_2p2d_PK exit 0: 5 runs, pass 3.6 fail 3.8
- 11:47 ladder_mtA_3p1d_R launch: center 1.53, 0 runs done, pass None fail None, next r1.5, timeout 76 min
- 12:01 ladder_mtA_3p1d_R exit 0: 5 runs, pass 1.8 fail 1.9
- 12:01 ladder_mtA_3p1d_BF launch: center 1.53, 0 runs done, pass None fail None, next r1.5, timeout 76 min
- 12:18 ladder_mtA_3p1d_BF exit 0: 4 runs, pass 1.7 fail 1.8
- 12:18 ladder_mtA_3p1d_PK launch: center 1.53, 0 runs done, pass None fail None, next r1.5, timeout 76 min
- 12:33 ladder_mtA_3p1d_PK exit 0: 5 runs, pass 1.8 fail 1.9
- 12:33 run: shape mtA done
- 12:33 ladder_mtB_coloc_R launch: center 3.61, 0 runs done, pass None fail None, next r3.6, timeout 76 min
- 12:33 shape mtA done (11/11 series bracketed + bisected, 09:11–12:33, ~18 min per series). analyze.py → figures/mtA/, mt6b.csv, goodput.csv, single_turn.csv.
- 12:52 ladder_mtB_coloc_R exit 0: 5 runs, pass 2.7 fail 2.9
- 12:52 ladder_mtB_coloc_BF launch: center 7.48, 0 runs done, pass None fail None, next r7.5, timeout 76 min
- 13:05 ladder_mtB_coloc_BF exit 0: 5 runs, pass 4.5 fail 4.8
- 13:05 ladder_mtB_1p3d_R launch: center 1.09, 0 runs done, pass None fail None, next r1.1, timeout 76 min
- 13:22 ladder_mtB_1p3d_R exit 0: 4 runs, pass 1.4 fail 1.5
- 13:22 ladder_mtB_1p3d_BF launch: center 3.15, 0 runs done, pass None fail None, next r3.1, timeout 76 min
- 13:46 ladder_mtB_1p3d_BF exit 0: 6 runs, pass 4.4 fail 4.6
- 13:46 ladder_mtB_1p3d_PK launch: center 4.32, 0 runs done, pass None fail None, next r4.3, timeout 76 min
- 14:00 ladder_mtB_1p3d_PK exit 0: 4 runs, pass 4.5 fail 4.8
- 14:00 ladder_mtB_2p2d_R launch: center 2.92, 0 runs done, pass None fail None, next r2.9, timeout 76 min
- 14:17 ladder_mtB_2p2d_R exit 0: 4 runs, pass 3.4 fail 3.5
- 14:17 ladder_mtB_2p2d_BF launch: center 8.43, 0 runs done, pass None fail None, next r8.4, timeout 76 min
- 14:33 ladder_mtB_2p2d_BF exit 0: 4 runs, pass 9.6 fail 10.0
- 14:33 ladder_mtB_2p2d_PK launch: center 8.43, 0 runs done, pass None fail None, next r8.4, timeout 76 min
- 14:47 ladder_mtB_2p2d_PK exit 0: 4 runs, pass 9.2 fail 9.6
- 14:47 ladder_mtB_3p1d_R launch: center 4.49, 0 runs done, pass None fail None, next r4.5, timeout 76 min
- 15:03 ladder_mtB_3p1d_R exit 0: 5 runs, pass 5.4 fail 5.6
- 15:03 ladder_mtB_3p1d_BF launch: center 6.07, 0 runs done, pass None fail None, next r6.1, timeout 76 min
- 15:17 ladder_mtB_3p1d_BF exit 0: 4 runs, pass 5.2 fail 5.5
- 15:17 ladder_mtB_3p1d_PK launch: center 6.07, 0 runs done, pass None fail None, next r6.1, timeout 76 min
- 15:32 ladder_mtB_3p1d_PK exit 0: 4 runs, pass 5.2 fail 5.5
- 15:32 run: shape mtB done
- 15:32 ladder_mtC_coloc_R launch: center 3.9, 0 runs done, pass None fail None, next r3.9, timeout 76 min
- 15:32 shape mtB done (11/11 series bracketed + bisected, 12:33–15:32, ~16 min per series). analyze.py → figures/mtB/, CSVs updated.
- 15:49 ladder_mtC_coloc_R exit 0: 6 runs, pass 1.6 fail 1.8
- 15:49 ladder_mtC_coloc_BF launch: center 9.99, 0 runs done, pass None fail None, next r10, timeout 76 min
- 16:02 ladder_mtC_coloc_BF exit 0: 6 runs, pass 4.0 fail 4.5
- 16:02 ladder_mtC_1p3d_R launch: center 0.983, 0 runs done, pass None fail None, next r0.98, timeout 76 min
- 16:16 ladder_mtC_1p3d_R exit 0: 4 runs, pass 1.2 fail 1.3
- 16:16 ladder_mtC_1p3d_BF launch: center 2.76, 0 runs done, pass None fail None, next r2.8, timeout 76 min
- 16:37 ladder_mtC_1p3d_BF exit 0: 6 runs, pass 3.9 fail 4.0
- 16:37 ladder_mtC_1p3d_PK launch: center 3.78, 0 runs done, pass None fail None, next r3.8, timeout 76 min
- 16:49 ladder_mtC_1p3d_PK exit 0: 4 runs, pass 3.8 fail 4.0
- 16:49 ladder_mtC_2p2d_R launch: center 2.63, 0 runs done, pass None fail None, next r2.6, timeout 76 min
- 17:05 ladder_mtC_2p2d_R exit 0: 5 runs, pass 3.2 fail 3.4
- 17:05 ladder_mtC_2p2d_BF launch: center 7.38, 0 runs done, pass None fail None, next r7.4, timeout 76 min
- 17:19 ladder_mtC_2p2d_BF exit 0: 4 runs, pass 8.2 fail 8.6
- 17:19 ladder_mtC_2p2d_PK launch: center 7.38, 0 runs done, pass None fail None, next r7.4, timeout 76 min
- 17:33 ladder_mtC_2p2d_PK exit 0: 4 runs, pass 8.2 fail 8.6
- 17:33 ladder_mtC_3p1d_R launch: center 4.05, 0 runs done, pass None fail None, next r4.1, timeout 76 min
- 17:50 ladder_mtC_3p1d_R exit 0: 5 runs, pass 4.9 fail 5.1
- 17:50 ladder_mtC_3p1d_BF launch: center 11.3, 0 runs done, pass None fail None, next r11, timeout 76 min
- 17:56 ladder_mtC_3p1d_BF exit 1: 1 runs, pass 11.0 fail None, next r14 not run
- 17:56 ladder_mtC_3p1d_PK launch: center 11.3, 0 runs done, pass None fail None, next r11, timeout 76 min
- 17:56 **crash:** ladder_mtC_3p1d_BF exit 1 after r11 (97.3%, pass): at r14 (3,360 conversations) D rank 3 hit CUDA OOM
  allocating a 264 MiB forward-receive buffer (worker_mt.Link.recv; 253 MiB free). Forward receives on D are bounded by
  free slots, not by the memory budget (the risk noted in experiment 6's port); with 3 P → 1 D at 14 conv/s the pending
  handoffs exhausted D's ~4 GiB headroom. The driver went on to mtC 3P1D PK.
- 17:58 **Decision:** retry once as is (handoff rule), after the driver finishes; if the same rate crashes again, count
  it as a failed rung through the plan's `known` (no result file is written for it) and let the ladder bisect below
  it. Alternatives: bound D's forward receives by its budget (a worker change: changes D's admission under overload and
  the source hash for one series — not comparable), or skip the series (loses its bracket). analyze.py ignores such
  crash points for the crossing. The queued orig refinement moved after this retry pass.
- 18:11 ladder_mtC_3p1d_PK exit 0: 4 runs, pass 12.0 fail 13.0
- 18:11 run: shape mtC done
- 18:11 run chain done
- 18:11 retry pass for unfinished mtC series (crash rule)
- 18:11 ladder_mtC_3p1d_BF launch: center 11.3, 1 runs done, pass 11.0 fail None, next r14, timeout 76 min
- 18:14 ladder_mtC_3p1d_BF exit 0: 3 runs, pass 11.0 fail 12.0
- 18:14 retry pass done
- 18:14 **Decision:** optional orig refinement started (fits before the 14 h cutoff at 22:35 UTC)
- 18:14 orig start: bisection from experiment 6's round 1 brackets
- 18:14 ladder_orig_coloc_R launch: center 3.93, 0 runs done, pass 3.9 fail 5.2, next r4.5, timeout 76 min
- 18:14 retry of mtC 3P1D BF (same code, same plan): r14 ran without a crash (early stop, 0.9%), so the OOM was a
  timing-dependent pile-up, not deterministic; bisection r12 failed (36.3%, early stop); the second bisection's
  midpoint 11.5 rounds to 12 (already tested) and is skipped by the ladder rule. Bracket 11.0 / 12.0. No rate needed
  the "counted as failed" fallback. **All 33 series bracketed and bisected** (09:11–18:14, ≈ 9.05 h).
- 18:15 shape mtC done; analyze.py → figures/mtC/, goodput_vs_shape, CSVs.
- 18:21 ladder_orig_coloc_R exit 0: 2 runs, pass 3.9 fail 4.2
- 18:21 ladder_orig_coloc_BF launch: center 6.01, 0 runs done, pass 6.0 fail 8.0, next r7, timeout 76 min
- 18:28 ladder_orig_coloc_BF exit 0: 2 runs, pass 6.5 fail 7.0
- 18:28 ladder_orig_1p3d_R launch: center 1.71, 0 runs done, pass 1.7 fail 2.3, next r2, timeout 76 min
- 18:38 ladder_orig_1p3d_R exit 0: 2 runs, pass 2.1 fail 2.3
- 18:38 ladder_orig_1p3d_BF launch: center 4.77, 0 runs done, pass 4.8 fail 6.5, next r5.7, timeout 76 min
- 18:47 ladder_orig_1p3d_BF exit 0: 2 runs, pass 6.1 fail 6.5
- 18:47 ladder_orig_1p3d_PK launch: center 5.52, 0 runs done, pass 5.5 fail 6.8, next r6.2, timeout 76 min
- 18:53 ladder_orig_1p3d_PK exit 0: 2 runs, pass 5.5 fail 5.8
- 18:53 ladder_orig_2p2d_R launch: center 4.58, 0 runs done, pass 4.6 fail 5.8, next r5.2, timeout 76 min
- 19:02 ladder_orig_2p2d_R exit 0: 2 runs, pass 4.9 fail 5.2
- 19:02 ladder_orig_2p2d_BF launch: center 5.73, 0 runs done, pass 5.8 fail 7.3, next r6.5, timeout 76 min
- 19:09 ladder_orig_2p2d_BF exit 0: 2 runs, pass 6.5 fail 6.9
- 19:09 ladder_orig_2p2d_PK launch: center 5.73, 0 runs done, pass 5.8 fail 7.3, next r6.5, timeout 76 min
- 19:17 ladder_orig_2p2d_PK exit 0: 2 runs, pass 6.5 fail 6.9
- 19:17 ladder_orig_3p1d_R launch: center 2.94, 0 runs done, pass 2.9 fail 3.6, next r3.2, timeout 76 min
- 19:25 ladder_orig_3p1d_R exit 0: 2 runs, pass 3.2 fail 3.4
- 19:25 ladder_orig_3p1d_BF launch: center 2.94, 0 runs done, pass 2.9 fail 3.6, next r3.2, timeout 76 min
- 19:33 ladder_orig_3p1d_BF exit 0: 2 runs, pass 3.2 fail 3.4
- 19:33 ladder_orig_3p1d_PK launch: center 2.94, 0 runs done, pass 2.9 fail 3.6, next r3.2, timeout 76 min
- 19:41 ladder_orig_3p1d_PK exit 0: 2 runs, pass 3.2 fail 3.4
- 19:41 orig chain done
- 19:41 all GPU work done
- 19:42 orig refinement done (11 series, 22 runs, 18:14–19:41); final analyze.py; results.md complete; root report section added.
