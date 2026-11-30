# Handoff: experiment 6b, multi-turn shapes matched to workloads A/B/C

You'll run experiment 6b on the 4×A100 host in one session.

**The design is in `workload-experiments.md`, section "Experiment 6b".** It builds on "Experiment 6" in the same file and
on `experiments/06-multiturn/` (code, `results.md`, `PROGRESS.md`). Read all three before starting. The design is decided:
don't re-plan it.

**Budget:** about 10 h of exclusive GPU time for the three shapes plus about 0.5 h of gates. The optional `orig`
refinement adds about 2 h. Stop starting new GPU work after 14 h. If you're stopped short, analyze what exists and
report what is missing.

## How decisions work in this session

**Setup phase.** This runs from the start of the session until you launch the first GPU gate.
- You may ask the user, but only when something blocks setup and there is no reasonable default. Examples: the
  environment can't be matched, the repo isn't at the expected commit, or the design contradicts the code in a way that
  changes results.
- Keep questions few and batched.

**From the first GPU launch on, don't ask the user anything.** Make the most reasonable decision yourself and keep
going. For each decision:
- log it in `PROGRESS.md` as `**Decision:**`, with the alternatives and why you chose this one;
- list it in the "Decisions made autonomously" section of `results.md`.

How to choose:
- **Prefer the option that keeps results comparable** with experiment 6 and the design doc.
- **Then prefer the one that preserves data and GPU time.**
- **Gate fails:** fix the cause (CPU work), re-run that gate, and continue. If a fix would change what's being measured
  (policies, SLOs, store rule, shapes), don't change it. Instead, skip the affected series or shape and record why.
- **Run crashes:** retry once. If it crashes again, skip that rate or series, record it, and move on.
- **GPUs held by someone else:** keep polling every 30 s (`EXP_GPU_POLL_S=30`), and do CPU work (analysis) meanwhile.
  Never touch their processes.
- **Running out of budget:** finish the current series, drop the optional `orig` refinement first, then shapes in the
  order `mtC`, `mtB`. Write up what exists.

These operating rules still hold:
- never kill or signal another user's process;
- never overwrite or delete measured data (`_vN` rule);
- never modify `system/`, `scripts/`, `transfer.py`, `constants.py` or any existing experiment's folder;
- never push.

## 0. Starting point

- **Repo.** Host `ee339-team-wu-yu-sun`, repo `/home/team/jan/dynamic-disagg`, branch `jan/workload-experiments`.
  - Run `git log --oneline -3`. The tip must contain this file and the "Experiment 6b" section. If it doesn't, ask
    (setup phase).
  - The host has no GitHub credentials. Commit locally; the user collects results with `scripts/pull.sh`.
- **Environment.** Same as experiment 6. See `experiments/06-multiturn/results.md`, "To reproduce or extend":
  ```bash
  export EXP_PY=/home/team/kvplace/.venv/bin/python EXP_TORCHRUN=/home/team/kvplace/.venv/bin/torchrun \
         EXP_OVERLAY=/home/team/jan/overlays/transformers EXP_GPU_POLL_S=30
  export OMP_NUM_THREADS=1 NCCL_NET=Socket HF_HUB_OFFLINE=1 NCCL_MAX_P2P_NCHANNELS=4 \
         CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0
  # analysis: PYTHONPATH=$PWD:/home/team/jan/overlays/plot
  ```
  - Live runs use `MT_CONTROL_PORT=29610` and `MT_MASTER_PORT=29620`. CPU tests use 29710 and 29720.
  - If the overlays under `/home/team/jan/overlays/` are missing, rebuild them as described in `HANDOFF-workload-experiments.md` §1.

## 1. Operating rules

- **Shared GPUs.**
  - Before every launch, `nvidia-smi --query-compute-apps=pid --format=csv,noheader` must be empty. If it isn't, poll
    every 30 s and log the wait.
  - Only one GPU job at a time, including gates.
- **Run detached** with `stage.py`'s launcher, and check that interrupted launches resume (finished runs are skipped).
- **Logs.** Keep `experiments/06b-multiturn-shapes/PROGRESS.md` in experiment 6's style: UTC timestamps for every
  launch, exit, gate number and decision.
- **ETA updates in PST.** Post a short status message:
  - at each step boundary (§2);
  - whenever a series finishes;
  - at least every 2 h. Schedule a wakeup or use a Monitor so updates don't stop during long launches.

  Each message gives: the current shape and series, series done out of 33, ETA in PST (America/Los_Angeles) for the end
  of the three shapes and for the end of the session, and anything blocking.
  - Use measured series durations once you have some.
  - Overwrite `STATUS.md` at the repo root with the same content. It is gitignored.
- **Git.** Commit as you go: the code port, gate results, then results per shape. `raw/` stays gitignored, so add a
  `.gitignore` with `raw/`, `*.log` and `__pycache__/` to the new folder.

## 2. Steps

1. **Port (CPU; setup phase).**
   - Copy `experiments/06-multiturn/` (code only: `*.py`, no `raw/`, `plans/`, `figures/` or results) to
     `experiments/06b-multiturn-shapes/`.
   - Make the changes in the design doc's "Changes" list:
     - shape parameter (`mtA`, `mtB`, `mtC`, `orig`);
     - no hardcoded 640 / 128 / 192;
     - shape in headers and tags;
     - ladder centers from experiment 6's model × ratios into `plans/predicted.json`;
     - the one-launch-per-series ladder with two bisection steps;
     - goodput as both the highest pass and the interpolated crossing.
   - Keep the code as minimal and readable as experiment 6's.
   - Run `test_cpu.py` niced for all four shapes, then `stage.py run --dry` (or the equivalent name you choose) to list
     the plan. Commit.
2. **Gates (GPU; from here on, no questions).** `check_engine`, the 6 smoke runs, and the BF round trip at `mtA`'s
   lengths, as in the design doc. Log the numbers and commit.
3. **Runs.** `mtA`, then `mtB`, then `mtC`: 11 series each, in the design doc's order. After each shape:
   - run `analyze.py` for that shape;
   - commit `mt6b.csv` and that shape's figures;
   - post an ETA update.
4. **Optional `orig` refinement**, if the remaining budget allows it (see "Budget" at the top): bisection only, starting from experiment
   6's brackets.
5. **Write up.** `experiments/06b-multiturn-shapes/results.md` with everything in the design doc's "Deliverables",
   including the cross-shape figure, the single-turn comparison with experiment 4, and the "Decisions made autonomously"
   section. Then add a short experiment 6b section to `workload-experiments-results.md` at the repo root: headline in 2–3
   sentences, a link, GPU hours, deviations. Commit.

## 3. Done when

- All 33 series are bracketed and bisected, or each gap is listed with its reason in `results.md`.
- Every header shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, the frozen `model_revision`, the shape, and one
  `source_sha256` (any change is logged).
- `results.md`, `mt6b.csv`, the figures and `PROGRESS.md` are committed, and `raw/` is not.
- Your final message gives the headline per shape, GPU hours used, the autonomous decisions in one line each, and the
  host path of `raw/`.
