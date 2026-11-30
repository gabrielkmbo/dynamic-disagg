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
