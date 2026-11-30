# Experiment 6 progress (UTC)

Host ee339-team-wu-yu-sun. Code written by a subagent in worktree /home/team/jan/dynamic-disagg-mt, branch
jan/06-multiturn (755d463), CPU only, while exp. 5 ran. Python: /home/team/kvplace/.venv (unmodified);
EXP_OVERLAY=/home/team/jan/overlays/transformers; /home/team/jan/overlays/plot for analyze.py.

- 03:00 test_cpu.py rerun by the main agent (nice 19, OMP_NUM_THREADS=1, ports 29710/29720): PASS test_conversations,
  test_kvstore, test_controller (6.7 s), test_gloo_protocol (185.5 s; every (layout, policy) at 10 and 20 conversations,
  KV content checks prefill 720 / admit 1680, forced misses on 2p2d BF / 3p1d PK / coloc local fall back to full prefill).
- Interpretations by the subagent (accepted): coloc R also sticks to one GPU; coloc PK = coloc BF (local), launched once;
  "stop rule from exp. 4" = early stop (10% of planned scored turns) + ladder stop (< 90%); delta-prefill prediction
  clamps 129 tokens to the 256-token calibration point; smoke "no misses" = 0 evictions and misses ≤ late returns.
- Round 1 predictions (conv/s): coloc R 6.4, local 10.0; 1P3D R 2.9 BF 8.1 PK 6.8; 2P2D R 5.8 BF 7.3 PK 7.3;
  3P1D 3.6 / 3.6 / 3.6 (plans/predicted.json).
- 07:06 phase B start: GPUs free after exp. 5. GPU gates via test_gpu.py with MT_CONTROL_PORT=29610 MT_MASTER_PORT=29620 (live-run ports; the code defaults to the CPU-test ports 29710/29720).
- 07:07 gate engine (check_engine --engine flash2): PASS.
- 07:08 gate roundtrip (2 GPUs; D with 64 slots, paged layout): PASS. Returned length 831 (expected 831), checksum of
  D's extracted KV == P's received copy, prompt region (640 tokens) bitwise identical after P→D→extract→D→P;
  Link.pack == transfer.pack_kv. Reported only: the 191 decode-written columns vs a reference prefill of the same
  tokens are 19.6% bitwise equal, max |Δ| 1.75 (decode and prefill kernels differ in bf16); BF delta prefill vs full
  960-token prefill: same first token, key max |Δ| 0.5. Reading of "bit for bit for the transferred part": what is
  moved arrives unchanged (prompt region + checksum), not decode-vs-prefill equality.
- 07:08 gate delta prefill (1 GPU, median of 20): 129 new on 831/1151/1471 cached: 26.6/26.1/26.2 ms vs full
  960/1280/1600: 68.6/83.2/104.2 ms (ratio 0.388/0.314/0.251); 320 new on 640/960/1280: 29.0/29.4/30.1 ms
  (0.423/0.354/0.289). **Pass** (129-token delta ≤ 0.5 × full). Delta time is ~flat in cache length: mostly fixed cost.
- 07:16 **GPU wait:** team1 started vLLM (VLLM::EngineCore, 7 processes, ~29 GiB on GPUs 0–2, ~10 GiB per process
  on GPU 3) at 07:10:48, after our gates ended at 07:08:23 (no overlap). Waiting, checking every 10 min.
- 07:27 GPUs free (no compute apps)
- 07:27 gates stress + smoke launched (test_gpu.py stress smoke, detached)
- 07:27 stress/2p2d/BF launch: ['2p2d_BF_r11'], timeout 15 min
- 07:28 stress/2p2d/BF exit 1
- 07:28 **gate stress FAILED (CUDA OOM, not a hang):** BF 2P2D at 11 conv/s (1.5 × predicted 7.3). After ~1 min, P rank 0
  OOM in Link.recv (118 MiB return buffer; 36.56 GiB allocated, 31 MiB free); D rank 2 OOM 1 s later; launch exit 1,
  no result file. Cause: the store budget (free − 2 GiB) doesn't cover in-flight KV (pending sends, return receive
  buffers, pack copies, delta-prefill growth). Smoke not run. Fix is CPU work by the subagent (stored + in-flight under
  one budget); stress and smoke re-run in the next GPU gap. Exp. 7 gates go ahead now.
- 07:41 test_cpu.py on bea20bd (budget covers stored + in-flight): PASS (gloo 202 s; tight budget 56 evictions, 0 returns skipped). Re-running gates stress + smoke.
- 07:41 GPUs busy (pids ['1488914', '1490314', '1491902']); waiting 10 min
- 07:41 **Aborted re-run of stress + smoke**: team1 vLLM was back on the GPUs (3 processes); stage.launch saw it and waited, never started torchrun; stopped our waiting process. Chained script (/home/team/.claude-jan/jobs/736dad34/tmp/chain.sh) now waits for free GPUs, then stress + smoke, then exp. 7 seg2.
- 07:41 GPU wait: 3 foreign compute processes (team1 vLLM)
- 07:51 GPU wait: 7 foreign compute processes (team1 vLLM)
- 08:01 GPUs free; gates stress + smoke
- 08:01 stress/2p2d/BF launch: ['2p2d_BF_r11'], timeout 15 min
- 08:03 stress/2p2d/BF exit 1
- 08:03 test_gpu.py stress smoke exit 0
- 08:01 GPUs free (team1 vLLM waited 07:39–08:00); stress re-run on bea20bd.
- 08:03 **gate stress FAILED again, different cause (not OOM, not a hang):** after 175 of 5,280 turns, D rank 3 raised
  `RuntimeError: size of tensor a (84860928) must match tensor b (108453888)` in `returning.remove(r)`
  (worker_mt.py:255): list.remove compares dicts with ==, which compares their tensors when an earlier return finishes
  after a later one (out-of-order completion; the gloo CPU test completes in order, so it never hit this). 84,860,928 /
  108,453,888 elements = 1151 / 1471 tokens. No OOM this time. Smoke not run; exp. 7 seg2 started next (chain).
- 08:10 fix (main agent): the four `list.remove(item)` calls in worker_mt.py (sends, returns, receiving, returning) now
  remove by identity. test_cpu.py PASS (gloo 200.6 s). Stress + smoke re-run after exp. 7.
- 08:38 exp. 7 chain ended; gates stress + smoke (stage.launch waits if GPUs are busy)
- 08:38 stress/2p2d/BF launch: ['2p2d_BF_r11'], timeout 15 min
- 08:40 stress/2p2d/BF exit 1
- 08:40 test_gpu.py stress smoke exit 0
- 08:40 **gate stress FAILED a third time (CUDA OOM on P ranks 0 and 1, 39.3–39.45 GiB in use, 90–226 MiB requests)**
  after 136 completions, with stored + in-flight KV under one budget (bea20bd + 0ab5ffd). The 2 GiB headroom doesn't
  cover prefill activations (up to 1600 tokens, masked-SDPA delta path) and allocator fragmentation. Asked the user.
- 08:55 **Deviation (user decision): store budget = free memory after setup, warmup and NCCL communicator setup − the
  warmup's activation peak (max_memory_allocated − memory_allocated) − 2 GiB.** Warmup now runs the worst-case shapes:
  full 1600-token prefill, BF delta 129 on a 1471-token cache, PK delta 320 on a 1280-token cache. The budget is
  measured after the NCCL probes (communicator buffers). Header: `budget_rule`; per-rank budgets in ranks[].store.budget.
  test_cpu.py PASS. Stress + smoke re-run after exp. 7's segment-2 runs.
- 10:25 exp. 7 seg2 stage ended; gates stress + smoke
- 10:25 stress/2p2d/BF launch: ['2p2d_BF_r11'], timeout 15 min
- 10:29 stress/2p2d/BF exit 0
- 10:29 smoke/coloc/R launch: ['coloc_R_r1'], timeout 14 min
- 10:31 smoke/coloc/R exit 0
- 10:31 smoke/coloc/BF launch: ['coloc_BF_r1'], timeout 14 min
- 10:33 smoke/coloc/BF exit 0
- 10:33 smoke/1p3d/R launch: ['1p3d_R_r0.87'], timeout 14 min
- 10:34 smoke/1p3d/R exit 0
- 10:34 smoke/1p3d/BF launch: ['1p3d_BF_r1'], timeout 14 min
- 10:36 smoke/1p3d/BF exit 0
- 10:36 smoke/1p3d/PK launch: ['1p3d_PK_r1'], timeout 14 min
- 10:38 smoke/1p3d/PK exit 0
- 10:38 smoke/2p2d/R launch: ['2p2d_R_r1'], timeout 14 min
- 10:39 smoke/2p2d/R exit 0
- 10:39 smoke/2p2d/BF launch: ['2p2d_BF_r1'], timeout 14 min
- 10:41 smoke/2p2d/BF exit 0
- 10:41 smoke/2p2d/PK launch: ['2p2d_PK_r1'], timeout 14 min
- 10:43 smoke/2p2d/PK exit 0
- 10:43 smoke/3p1d/R launch: ['3p1d_R_r1'], timeout 14 min
- 10:44 smoke/3p1d/R exit 0
- 10:44 smoke/3p1d/BF launch: ['3p1d_BF_r1'], timeout 14 min
- 10:46 smoke/3p1d/BF exit 0
- 10:46 smoke/3p1d/PK launch: ['3p1d_PK_r1'], timeout 14 min
- 10:48 smoke/3p1d/PK exit 0
- 10:48 test_gpu.py stress smoke exit 0
- 10:4x gate stress PASS (2fbd9a1 budget rule): BF 2P2D 11 conv/s, 120 s: 5,280/5,280 turns completed, no hang, no drain
  timeout, exit 0; attainment 0.13% (1.5× predicted, overloaded by design); 1,495 hits / 2,465 misses (all from
  evictions: P stores at their 21.5 GB budget, peak_reserved 21.5 GB); D budget 2.43 GB, peak_reserved 2.2 GB;
  returns_skipped 0, late_returns 0. 24.4 turns/s.
- 10:48 gate smoke PASS (all 11 series, 60 s, rate min(1, 0.3 × predicted)): exit 0 everywhere, every turn completed,
  headers carry policy/layout, store budgets P ranks 21.1–21.9 GB, coloc 3.4 GB; 659–758 memory samples per rank;
  0 evictions; 1P3D BF 1 miss = 1 late return, every other series 0 misses.
- All GPU gates passed. **Note for the runs:** at 11 conv/s about 330 conversations are live (≈ 76 GB of KV) against
  21.5 GB per P store, so BF/PK store misses will appear well below that; reported with goodput, as the spec says.
- 16:59 merged jan/06-multiturn into jan/workload-experiments (7361ddf); worktree removed (raw/ and plans moved into this tree). Phase D: round 1 (11 series, 55 runs) queued right after exp. 7's 1P3D/2P2D/3P1D, ports 29610/29620, GPU poll 30 s.
- 19:14 round1 start
- 19:14 round1/coloc/R launch: ['coloc_R_r3.9', 'coloc_R_r5.2', 'coloc_R_r6.4', 'coloc_R_r7.7', 'coloc_R_r9'], timeout 51 min
- 19:20 round1/coloc/R exit 0
- 19:20 round1/coloc/BF launch: ['coloc_BF_r6', 'coloc_BF_r8', 'coloc_BF_r10', 'coloc_BF_r12', 'coloc_BF_r14'], timeout 51 min
- 19:26 round1/coloc/BF exit 0
- 19:26 round1/1p3d/R launch: ['1p3d_R_r1.7', '1p3d_R_r2.3', '1p3d_R_r2.9', '1p3d_R_r3.5', '1p3d_R_r4.1'], timeout 51 min
- 19:35 round1/1p3d/R exit 0
- 19:35 round1/1p3d/BF launch: ['1p3d_BF_r4.8', '1p3d_BF_r6.5', '1p3d_BF_r8.1', '1p3d_BF_r9.7', '1p3d_BF_r11'], timeout 51 min
- 19:43 round1/1p3d/BF exit 0
- 19:43 round1/1p3d/PK launch: ['1p3d_PK_r4.1', '1p3d_PK_r5.5', '1p3d_PK_r6.8', '1p3d_PK_r8.2', '1p3d_PK_r9.5'], timeout 51 min
- 19:54 round1/1p3d/PK exit 0
- 19:54 round1/2p2d/R launch: ['2p2d_R_r3.5', '2p2d_R_r4.6', '2p2d_R_r5.8', '2p2d_R_r7', '2p2d_R_r8.1'], timeout 51 min
- 20:06 round1/2p2d/R exit 0
- 20:06 round1/2p2d/BF launch: ['2p2d_BF_r4.4', '2p2d_BF_r5.8', '2p2d_BF_r7.3', '2p2d_BF_r8.7', '2p2d_BF_r10'], timeout 51 min
- 20:17 round1/2p2d/BF exit 0
- 20:17 round1/2p2d/PK launch: ['2p2d_PK_r4.4', '2p2d_PK_r5.8', '2p2d_PK_r7.3', '2p2d_PK_r8.7', '2p2d_PK_r10'], timeout 51 min
- 20:29 round1/2p2d/PK exit 0
- 20:29 round1/3p1d/R launch: ['3p1d_R_r2.2', '3p1d_R_r2.9', '3p1d_R_r3.6', '3p1d_R_r4.4', '3p1d_R_r5.1'], timeout 51 min
- 20:40 round1/3p1d/R exit 0
- 20:40 round1/3p1d/BF launch: ['3p1d_BF_r2.2', '3p1d_BF_r2.9', '3p1d_BF_r3.6', '3p1d_BF_r4.4', '3p1d_BF_r5.1'], timeout 51 min
- 20:51 round1/3p1d/BF exit 0
- 20:51 round1/3p1d/PK launch: ['3p1d_PK_r2.2', '3p1d_PK_r2.9', '3p1d_PK_r3.6', '3p1d_PK_r4.4', '3p1d_PK_r5.1'], timeout 51 min
- 20:55 **graceful stop (user: done before 13:15 PST):** paused stage.py (1742783) and chain5 (1699003); waiting for the running launch (torchrun 1777153) to finish
- 20:55 user: stop gracefully before 13:15 PST (21:15 UTC) so the rest can be picked up later. Stopper armed: at 20:40 UTC pause stage.py round1 + chain5 (SIGSTOP), let the running launch finish, then end the driver; no run is cut. Resume later with `stage.py round1` (finished runs are skipped).
- 20:57 **stopped:** ended the 3p1d/PK launch (torchrun 1777153) about 5 min in, during its 2nd run (r2.9, no file written); 3p1d_PK_r2.2 is kept. Then ended the paused driver, chain5 and the stopper. GPUs free. Round 1: 10 of 11 series done, 3p1d PK at 1 of up to 5 rates. Round 2 not started.
- 20:59 analysis of round 1 (figures/, mt.csv); interim results.md with resume commands; final report workload-experiments-results.md.
- 02:06 **resume (user):** round 1 for the remaining 3p1d PK rates, then round 2; GPUs free; poll 30 s; ports 29610/29620.
- 02:06 round1 start
- 02:06 round1/coloc/R: 0 of 5 to run [], no launch
- 02:06 round1/coloc/BF: 0 of 5 to run [], no launch
- 02:06 round1/1p3d/R: 0 of 5 to run [], no launch
- 02:06 round1/1p3d/BF: 0 of 5 to run [], no launch
- 02:06 round1/1p3d/PK: 0 of 5 to run [], no launch
- 02:06 round1/2p2d/R: 0 of 5 to run [], no launch
- 02:06 round1/2p2d/BF: 0 of 5 to run [], no launch
- 02:06 round1/2p2d/PK: 0 of 5 to run [], no launch
- 02:06 round1/3p1d/R: 0 of 5 to run [], no launch
- 02:06 round1/3p1d/BF: 0 of 5 to run [], no launch
- 02:06 round1/3p1d/PK launch: ['3p1d_PK_r2.9', '3p1d_PK_r3.6', '3p1d_PK_r4.4', '3p1d_PK_r5.1'], timeout 43 min
- 02:12 round1/3p1d/PK exit 0
- 02:12 round2/coloc/R: bracketed, nothing to add
- 02:12 round2/coloc/BF: bracketed, nothing to add
- 02:12 round2/1p3d/R: bracketed, nothing to add
- 02:12 round2/1p3d/BF: bracketed, nothing to add
- 02:12 round2/1p3d/PK: bracketed, nothing to add
- 02:12 round2/2p2d/R: bracketed, nothing to add
- 02:12 round2/2p2d/BF: bracketed, nothing to add
- 02:12 round2/2p2d/PK: bracketed, nothing to add
- 02:12 round2/3p1d/R: bracketed, nothing to add
- 02:12 round2/3p1d/BF: bracketed, nothing to add
- 02:12 round2/3p1d/PK: bracketed, nothing to add
- 02:12 resume chain done
- 02:14 round 1 complete (3p1d PK: 2.2, 2.9 pass; 3.6 early stop), round 2 nothing to add; final analysis and results.md; final report updated.
