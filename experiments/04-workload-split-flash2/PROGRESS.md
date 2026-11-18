# Experiment 4 progress (UTC)

Host ee339-team-wu-yu-sun, branch jan/04-workload-split-flash2. Python: /home/team/kvplace/.venv (torch 2.13.0+cu132,
Triton 3.7.1, vLLM 0.30.0) with a Transformers 4.51.3 overlay at /home/team/.claude-jan/jobs/e0cd4fee/overlay
(`pip install --no-deps --target`: transformers 4.51.3, tokenizers 0.21.4, huggingface_hub 0.36.2; 4.51.3 refuses the venv's
tokenizers 0.23.3 / hub 2.3.0). Run with EXP_PY, EXP_TORCHRUN, EXP_OVERLAY set.

- 19:31 start at 8ec33e8; GPUs idle (no compute apps).
- 19:45 step 0: restored 86e0106:experiments/02-workload-split code + inputs; ported to flash2 / 4 NCCL channels / .cu hash /
  ladder stop at 26 ms (`ladder_tpot_slo_s`); `stage.py repro --dry`: 52 entries, 26 longer than 60 s.
