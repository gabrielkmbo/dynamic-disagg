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
