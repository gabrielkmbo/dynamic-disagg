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
