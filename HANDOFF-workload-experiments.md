# Handoff: workload experiments 5, 6 and 7 (one host session)

You'll run three experiments one after another on the 4×A100 host. While experiment 5 runs, a subagent writes the code
for experiment 6.

**The design is in `workload-experiments.md`. This file covers how to execute it.** Read the design doc in full before
starting. For every experiment, its sections (grid, arrivals, rules, code, steps, done-when) are the spec. **Everything
in it is decided. Don't re-plan.** Where this handoff and the design doc disagree, stop and ask.

| Exp. | Folder | What | GPU estimate |
|---|---|---|---|
| 5 | `experiments/05-burstiness/` | CV sweep on workloads A/B/C × 4 layouts, p90 TTFT vs p90 TPOT | ~4.5 h |
| 6 | `experiments/06-multiturn/` | multi-turn conversations, KV policies R/BF/PK × 4 layouts, goodput and KV memory | ~1 h gates + ~5.5–6 h runs |
| 7 | `experiments/07-readjust/` | Azure 2024 trace, readjustment interval vs per-window upper bound | ~20 min gates + ~5 h runs |

**Budget: about 16–17 h of exclusive GPU time, plus any waits for the shared GPUs.** Stop starting new GPU work after
22 h. If you're stopped short, analyze what exists and report what is missing.

## 0. Before you start

- **Host and repo.** Host `ee339-team-wu-yu-sun`, repo `/home/team/jan/dynamic-disagg`, branch
  `jan/workload-experiments`.
  - Run `git log --oneline -3`. The tip must contain `workload-experiments.md` and this file. If it doesn't, stop and
    ask.
  - The host has no GitHub credentials: commit locally and **don't push**. The user collects results with
    `scripts/pull.sh`.
- **Read first:**
  - `workload-experiments.md` (the spec);
  - `workloads.md`;
  - `experiments/04-workload-split-flash2/HANDOFF.md` §1–2 (frozen-engine settings and environment);
  - experiment 4's `PROGRESS.md` and `results.md` (how the environment was actually set up and what went wrong);
  - experiment 4's `run.py`, `stage.py`, `slo.py` and `calibration.json`.
- **Never modify** `system/`, `scripts/`, `transfer.py`, `constants.py` or anything in `experiments/0[1-4]*`. New code
  goes only in the three new folders.

## 1. Environment

Same as experiment 4 (its HANDOFF §2 and the "Environment additions" bullet in its `results.md`):

```bash
export EXP_PY=/home/team/kvplace/.venv/bin/python EXP_TORCHRUN=/home/team/kvplace/.venv/bin/torchrun
export EXP_OVERLAY=<transformers overlay>        # transformers 4.51.3 + tokenizers 0.21.4 + huggingface_hub 0.36.2
export OMP_NUM_THREADS=1 NCCL_NET=Socket HF_HUB_OFFLINE=1 NCCL_MAX_P2P_NCHANNELS=4
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0
```

- **Overlays.** Experiment 4's overlays were in a job folder, `/home/team/.claude-jan/jobs/e0cd4fee/`.
  - If they still exist, copy them to `/home/team/jan/overlays/{transformers,plot}`.
  - Otherwise rebuild them there with `pip install --no-deps --target`:
    - transformers 4.51.3, tokenizers 0.21.4, huggingface_hub 0.36.2;
    - a separate overlay with matplotlib 3.11.2, for analysis only.
  - Never modify the kvplace venv; another team uses it.
  - Log the overlay paths in each experiment's `PROGRESS.md`.
- **Python packages for data prep.** Experiment 7 needs pandas and pyarrow. If the venv lacks them, add them to the plot
  overlay the same way.
- **Weights.** Qwen3-8B @ `b968826d…` is in the HF cache. No downloads.
- **Native prefill kernel.** It is cached in `~/.cache/torch_extensions`. `check_engine --engine flash2` rebuilds it if
  needed. Run it before the first torchrun of each experiment.

## 2. Operating rules (all experiments)

- **The GPUs are shared.**
  - Before every GPU launch, `nvidia-smi --query-compute-apps=pid --format=csv,noheader` must be empty. If it isn't,
    check every 10 min and log the wait.
  - Never kill or signal a process you didn't start.
  - The design's numbers assume exclusive GPUs (experiments use about 34 of 39.5 GiB per GPU).
- **Only one GPU job at a time**, including gates and calibrations. Nothing else touches the GPUs while a run is live.
- **Run detached.** Use each `stage.py`'s detached launcher, as in experiment 4, and check that interrupted launches
  resume. In experiment 2, the host was killed for idleness mid-run.
- **Ports.**
  - Live runs: controller 29610 (hardcoded in `constants.py`) and torchrun master 29620 (`EXP_MASTER_PORT`).
  - CPU tests: 29710 and 29720 (see §5).
  - If 29620 is taken, use another master port rather than waiting.
- **Never overwrite measured data.** Keep `find_result`'s rule that a new run gets the next `_vN` tag instead of
  replacing a result file. `raw/` and `data/` stay gitignored: add a `.gitignore` with `raw/`, `data/`, `*.log` and
  `__pycache__/` to each new folder. Add `STATUS.md` to the root `.gitignore`.
- **Logs.** Each experiment has a `PROGRESS.md` in experiment 4's style. Log, with a UTC timestamp:
  - every launch, exit and decision;
  - every gate, with the numbers behind it;
  - every deviation, marked **bold**.
- **ETA updates for the user (in PST).** Post a short status message in the conversation:
  - at each phase boundary (§3);
  - whenever a launch exits;
  - at least every 2 h in any case. If nothing else wakes you, schedule a wakeup (or use a Monitor) so updates don't
    stop during long runs.

  Each message gives:
  - the current phase and run (for example "exp. 5, 2P2D, workload B, CV 4");
  - runs done out of planned for the current experiment;
  - ETA in PST (America/Los_Angeles, UTC−8 in winter) for the end of the current experiment and for the whole session;
  - anything blocking (GPU waits, failed gates, waiting on the user).

  Compute the ETA from the remaining runs, using the design doc's per-run estimates. Once real run times are logged,
  use those instead.

  Write the same content to `STATUS.md` at the repo root, overwritten each time and uncommitted, so the user can also
  read it with `scripts/pull.sh`. `PROGRESS.md` stays in UTC.
- **Git.** Commit to `jan/workload-experiments` as you go, per experiment: code port, gate results, results. Never commit
  raw data.
- **Stop and ask, don't improvise, when:**
  - a gate fails or a gate number is out of the stated range;
  - `check_engine` fails;
  - a run crashes twice, or drains hang;
  - a design-doc setting can't be matched;
  - the experiment 6 deadlock stress gate hangs;
  - the experiment 6 delta-prefill gate shows a 129-token delta taking more than half the time of the full prefill;
  - the Azure download fails (the user can copy the files over);
  - experiment 7's thinning check misses twice. In that case keep the result, report it, and ask whether to continue.

  Everything else in the design doc is decided.

## 3. Schedule

| Phase | GPU (main agent) | CPU in parallel | GPU time |
|---|---|---|---|
| A | Experiment 5: port, gates, runs (§4) | **subagent:** experiment 6 code in a worktree (§5). **Main agent, between launches:** experiment 7 data prep (§6, step 1) | ~4.5 h |
| B | Experiment 6 GPU gates, then experiment 7 gates | — | ~1.3 h |
| C | Experiment 7 runs | experiment 6 fixes from its gates (CPU only); experiment 5 analysis and write-up | ~5 h |
| D | Experiment 6 runs | experiment 7 analysis and write-up | ~5.5–6 h |
| E | — | experiment 6 analysis and write-up; final report | — |

- Start the experiment 6 subagent as soon as experiment 5's first launch is running.
- If experiment 6's code isn't ready, or its gates fail, by the end of phase B, run phase C anyway. Come back to
  experiment 6 after.

CPU work during a live run follows §5's rules: `nice -n 19`, `OMP_NUM_THREADS=1`, at most 4 processes, no GPU.

## 4. Experiment 5: burstiness

Spec: design doc, "Experiment 5".

1. **Port (no GPU).**
   - Create the folder.
   - Write `make_traces.py`.
   - Copy and adapt `run.py`, `stage.py` and `analyze.py` from experiment 4, with the changes listed in the spec.
   - Copy `slo.py` unchanged.
   - Check `stage.py cv --dry` lists 60 runs and the realized CVs. Commit.
2. **Gates.** Run `check_engine`, the smoke test, and the dispatch-lag check from the spec. Log the numbers. Commit.
3. **Runs.** `stage.py cv`: one launch per layout, in the order 1P3D, 2P2D, coloc, 3P1D.
   - After each workload's CV 1 run, log the stability decision against the prediction table in the spec.
4. **Analyze** (phase C): `analyze.py`, then `results.md` as specified. Commit.

## 5. Experiment 6: multi-turn (subagent writes the code; you run the gates and runs)

### 5.1 Starting the subagent

1. Create its worktree yourself:
   ```bash
   git worktree add -b jan/06-multiturn ../dynamic-disagg-mt jan/workload-experiments
   ```
2. Spawn one subagent with the brief in §5.2, pasted as is. Don't use the Agent tool's own worktree isolation; use this
   path.
3. When it reports back, read its summary and run `test_cpu.py` yourself (niced).

Merge `jan/06-multiturn` into `jan/workload-experiments` only after experiment 6's GPU gates pass. Then remove the
worktree.

### 5.2 Subagent brief (paste this)

> You are implementing experiment 6 (multi-turn conversations with KV policies R, BF, PK on layouts coloc, 1P3D, 2P2D,
> 3P1D) in the git worktree `/home/team/jan/dynamic-disagg-mt`, on branch `jan/06-multiturn`. Work and commit only
> there, and never push.
>
> **Spec.** `workload-experiments.md`, section "Experiment 6", is your spec. Policies, workload, store, metrics,
> figures, the file list with target sizes, the mechanisms, and the CPU test list are all decided there. Also read:
> - `system/worker.py`, `system/controller.py`, `system/engine.py`, `system/fast.py` (`DecodeBatch.admit`, the paged KV
>   layout), `transfer.py`;
> - `experiments/04-workload-split-flash2/run.py`, `stage.py`, `slo.py`.
>
> **Hard rules.** Experiment 5 is running on all 4 GPUs right now and is timing-sensitive.
> - **No GPU use of any kind.** Don't import anything that initializes CUDA in your tests, and don't set
>   `CUDA_VISIBLE_DEVICES`. Every test must run on CPU. Use gloo with CPU tensors and a fake engine that implements
>   only what the worker loops call.
> - **Ports.** Use 29710 for the controller and 29720 for gloo/torchrun, read from `MT_CONTROL_PORT` and
>   `MT_MASTER_PORT`. Never use 29610 or 29620.
> - **CPU and memory.** Run everything with `nice -n 19` and `OMP_NUM_THREADS=1`, at most 4 processes, no parallel test
>   runners, no builds.
> - **Processes.** Never kill or signal a process you didn't start.
> - **Files.** Never modify `system/`, `scripts/`, `transfer.py`, `constants.py` or other experiments' folders. Copy the
>   worker loops into `experiments/06-multiturn/worker_mt.py` and trim them; don't patch `system/`.
>
> **Code style.** Keep it minimal and easy for a human to read.
> - Each file should make sense on its own, close to the target sizes in the spec.
> - The policy is the only switch. No speculative options.
> - Short docstrings that say *why* (for example, why the return path uses a second process group).
>
> **Done when:**
> - `test_cpu.py` passes and covers every item in the spec's step 1;
> - `test_gpu.py` (the GPU gates in the spec's step 2) is written but **not run**;
> - `stage.py` can write the round 1 plans (`plans/predicted.json` from experiment 4's calibration) in a dry run;
> - `analyze.py` produces the four figures from synthetic records produced by the CPU test;
> - everything is committed.
>
> **Report back** with:
> - files and line counts;
> - test output;
> - anything in the spec you couldn't follow, or had to interpret;
> - what the GPU gates must confirm.
>
> If something in the spec is ambiguous, choose the simplest reading, note it in your report and continue. Stop and
> report only if the spec can't be met.

### 5.3 GPU gates and runs (you)

- **Phase B:** in the worktree, run the spec's step 2 gates with `test_gpu.py`, in order: check_engine, bitwise round
  trip, delta-prefill timing, deadlock stress, then a smoke run of all 11 series.
  - Log every number in `experiments/06-multiturn/PROGRESS.md`.
  - If a gate fails, the fix is CPU work (subagent or you) during phase C. Re-run only the failed gates in the next GPU
    gap.
- **Phase D:** merge, then `stage.py` round 1 (11 series), then round 2 for unbracketed series.
- **Write-up** as in the spec's step 4.

## 6. Experiment 7: Azure trace and readjustment interval

Spec: design doc, "Experiment 7".

1. **Data prep (phase A, CPU only, niced).**
   - Check free RAM.
   - Download the two Azure 2024 CSVs into `experiments/07-readjust/data/` and record their sha256.
   - Write and run `prepare.py`: merge the overlap days, scale lengths, run the utilization model, select segments, set
     thinning, write the traces.
   - Read the CSVs in chunks. Never run this while a GPU launch is starting up.
   - **Commit `segments.json` and the predicted timelines before any experiment 7 GPU run.** Segment choice is fixed
     from then on.
2. **Gates (phase B):** short-prompt prefill calibration (64, 128 and 256 tokens, 1 GPU), then the 3-min smoke run.
3. **Runs (phase C):** `stage.py seg1`, then `seg2`. In each segment, run the predicted best layout first, then apply
   the thinning check. Allow at most one rerun per segment.
4. **Analyze** (phase D): `analyze.py`, then `results.md` with the four differences per segment, the scaling
   distortions and the caveats.

## 7. Done when

- Each experiment meets its own "Done when" in the design doc, or its gaps are listed in its `results.md`.
- Every result header shows:
  - `engine=flash2`, `nccl_max_p2p_nchannels=4` and the frozen `model_revision`;
  - one `source_sha256` per experiment, or each change logged.
- `PROGRESS.md`, `results.md`, CSVs and figures are committed for all three experiments. `raw/` and `data/` are not.
- The `jan/06-multiturn` worktree is merged and removed.

## 8. Final report

Write a short `workload-experiments-results.md` at the repo root:
- per experiment: the headline result in 2–3 sentences, a link to its `results.md`, GPU hours used, and deviations;
- what is missing;
- the host paths of each `raw/` folder.

Also put it in your final message.
