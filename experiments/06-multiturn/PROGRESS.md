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
