# Handoff: experiment 5b, workload B goodput vs CV (2P2D vs coloc)

You'll run experiment 5b on the 4×A100 host in one short session.

**The design is in `workload-experiments.md`, section "Experiment 5b".** It builds on "Experiment 5" and on
`experiments/05-burstiness/` (code, `results.md`, `PROGRESS.md`). For the ladder, also read
`experiments/06b-multiturn-shapes/ladder.py`. Read these before starting. The design is decided, including the switch
criterion: don't re-plan it.

**Budget:** about 2.5 h of GPU time. **Stop starting new rates at 3.5 h** from the first GPU launch. If you're stopped
short, analyze what exists and report what is missing.

## How decisions work in this session

**Setup phase.** This runs from the start of the session until you launch the first GPU gate.
- You may ask the user, but only when something blocks setup and there's no reasonable default.
- Keep questions few and batched.

**From the first GPU launch on, don't ask the user anything.** Make the most reasonable decision yourself and keep
going. For each decision:
- log it in `PROGRESS.md` as `**Decision:**`, with the alternatives and why;
- list it in the "Decisions made autonomously" section of `results.md`.

How to choose:
- **Prefer the option that keeps results comparable** with experiment 5 and the design doc.
- **Then prefer the one that preserves data and GPU time.**
- **Never change the switch criterion, SLOs, seeds, or n per seed after the first launch.**
- **Run crashes:** retry once. If it crashes again, count that rate as failed, record it, and move on.
- **GPUs held by someone else:** poll every 30 s and log the wait. Never touch their processes.
- **Running out of budget:** finish the current rate, then stop. CV 2 is last in the order for this reason.

These operating rules still hold:
- never kill or signal another user's process;
- never overwrite or delete measured data (`_vN` rule);
- never modify `system/`, `scripts/`, `transfer.py`, `constants.py` or any existing experiment's folder;
- never push.

## 0. Starting point

- **Repo.** Host `ee339-team-wu-yu-sun`, repo `/home/team/jan/dynamic-disagg`, branch `jan/workload-experiments`.
  - Run `git log --oneline -3`. The tip must contain this file and the "Experiment 5b" section. If it doesn't, ask
    (setup phase).
  - The host has no GitHub credentials. Commit locally.
- **Environment.** Same as experiment 5. See its `PROGRESS.md` and `HANDOFF-workload-experiments.md` §1:
  ```bash
  export EXP_PY=/home/team/kvplace/.venv/bin/python EXP_TORCHRUN=/home/team/kvplace/.venv/bin/torchrun \
         EXP_OVERLAY=/home/team/jan/overlays/transformers EXP_GPU_POLL_S=30 EXP_MASTER_PORT=29620
  export OMP_NUM_THREADS=1 NCCL_NET=Socket HF_HUB_OFFLINE=1 NCCL_MAX_P2P_NCHANNELS=4 \
         CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0
  # analysis: PYTHONPATH=$PWD:/home/team/jan/overlays/plot
  ```

## 1. Operating rules

- **Shared GPUs.**
  - Before every launch, `nvidia-smi --query-compute-apps=pid --format=csv,noheader` must be empty. If it isn't, poll
    every 30 s.
  - During runs, follow the co-tenancy check in the design doc (30 s samples, rerun once).
  - Only one GPU job at a time.
- **Run detached,** and check that interrupted launches resume (finished runs are skipped).
- **Logs.** Keep `experiments/05b-goodput-cv/PROGRESS.md` in experiment 5's style: UTC timestamps for every launch,
  exit, gate number and decision.
- **ETA updates in PST.** Post a short status message after the gates, after each series, and at least every hour.
  Each gives: the current series and rate, series done out of 6, ETA in PST (America/Los_Angeles) for the end, and
  anything blocking. Overwrite `STATUS.md` at the repo root with the same content (it is gitignored).
- **Git.** Commit the code port, gate results, then results. `raw/` stays gitignored, so add a `.gitignore` with `raw/`,
  `*.log` and `__pycache__/` to the new folder.

## 2. Steps

1. **Port (CPU; setup phase).** Create `experiments/05b-goodput-cv/` by copying experiment 5's `run.py`, `slo.py`,
   `make_traces.py` and `stage.py` and adapting them. Add a `ladder.py` modelled on 6b's. Changes:
   - **Traces.** One per (CV, seed, rate), generated on demand: n = 1000, seeds 1234 and 2345, workload B only. Record
     the arrival hash, seed and realized gap CV in each header.
   - **Run rules.**
     - Per-seed early stop at more than 20% known failures (`fail_frac` 0.2).
     - Drop experiment 5's instability rule.
     - Arrival time = scheduled time, as in experiment 5.
   - **Pooling.** Seed 2345 runs only if seed 1234's attainment is ≥ 80%. A rate passes if the pooled attainment over
     both seeds is ≥ 90%.
   - **Ladder.** As in the design doc: centers from its table; steps ±0.15 × center between 0.4× and 1.6×; one
     bisection; rates to 2 significant figures. Keep it stateless like 6b's `walk()`, so resumed launches only need the
     finished runs on disk.
   - **Tags.** `{layout}_cv{cv}_r{rate}_s{seed}`.
   - **Launches.** Use the design doc's launch order.
   - **Co-tenancy sampler.** A background thread in rank 0 writes `nvidia-smi` samples into the run log every 30 s.
   - **`analyze.py`.** Produces the deliverables, applying the switch criterion mechanically.

   Then do a dry run listing the first rate of each series. Keep the code minimal and readable. Commit.
2. **Gates (GPU; from here on, no questions).**
   - `check_engine --engine flash2`.
   - Smoke: 2P2D, CV 4, rate 4.0, seed 1234, cut to the first 200 requests. The header must be correct and the
     co-tenancy samples must be in the log.

   Log and commit.
3. **Runs.** The 4 launches in order. After each launch: run `analyze.py`, commit, and post an ETA update.
4. **Write up** `results.md` as in the design doc's deliverables, with the verdict (confirmed / partial / refuted) first.
   Add a short experiment 5b section to `workload-experiments-results.md` at the repo root. Commit.

## 3. Done when

- All 6 series are bracketed and bisected, or each gap is listed with its reason.
- Every header shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, the frozen `model_revision`, the CV, the seed, the
  arrival hash, and one `source_sha256`.
- `results.md`, `goodput_cv.csv`, the figures and `PROGRESS.md` are committed, and `raw/` is not.
- Your final message gives the verdict, the six brackets, GPU hours used, and the autonomous decisions in one line each.
