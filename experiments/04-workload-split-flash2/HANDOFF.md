# Experiment 4: workload split at TPOT 26 ms on the frozen engine (`flash2`)

**Goal:** reproduce `tpot_rescore/tpot26/goodput_abs_causes_logosl.png` from experiment 2 (`86e0106`,
`experiments/02-workload-split/`) with the frozen GPU engine of `gabe/frozen-engines` (`6fa1b75`, which adds the native CUDA prefill kernel) in place
of `gqa`. Same 52 cells (13 workloads with `ISL + OSL = 2048` × colocated, 1P3D, 2P2D, 3P1D), same per-cell run
lengths, seed 1234, TTFT SLO from `slo.py`, **TPOT SLO 26 ms**. Nothing else from experiment 2 is redone (§5).

Budget: about **7.5 h of exclusive 4×A100 time** (round 1 runs alone take 5.5–7.3 h), plus about 1 h of setup and checks.

## Before you start (operating rules)

- **Starting point.** Branch `jan/04-workload-split-flash2` at `e90aa8c` or later, on host `ee339-team-wu-yu-sun`, repo
  `/home/team/jan/dynamic-disagg`. Run `git log --oneline -1` first. If the tip is `4a90530`, the branch hasn't been moved to
  the rebased stack: stop and ask. Work only in `experiments/04-workload-split-flash2/`.
- **Python.** 02's `stage.py` hardcodes `ROOT/.venv/bin/python` and `ROOT/.venv/bin/torchrun` (lines 22 and 109). This repo has
  no `.venv`. Make both read `PY = os.environ.get("EXP_PY", …)` and `TORCHRUN = os.environ.get("EXP_TORCHRUN", …)`, and run with
  `EXP_PY=/home/team/kvplace/.venv/bin/python EXP_TORCHRUN=/home/team/kvplace/.venv/bin/torchrun`. Don't symlink or modify the kvplace venv.
  For the overlay (§2), use `/home/team/kvplace/.venv/bin/pip install --no-deps --target <job dir>/overlay transformers==4.51.3`, which leaves the venv itself untouched.
- **Weights.** `~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d…` is present. Run with `HF_HUB_OFFLINE=1`, with no downloads.
- **GPUs are shared.** Never kill or signal another user's process. Before each launch, if
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader` is non-empty, wait (check every 10 min) and log the wait to `PROGRESS.md`.
  `stage.py` uses `--master_port=29620`; if it's taken, use another port instead of waiting.
- **Budget.** Stop starting new GPU work after 10 h of GPU time (the estimate is 7.5 h). If you're stopped short, analyze what exists and report the unbracketed cells.
- **Stop and ask (don't improvise)** when:
  - any §1 setting can't be matched (e.g. the Transformers 4.51.3 overlay won't import);
  - `check_engine` fails;
  - a step 1 gate is out of range;
  - a cell is still unbracketed after round 2;
  - a run crashes twice.

  Everything else in this file is decided. Don't re-plan it.
- **Git.** Commit to this branch as you go: code port, calibration, then results. This host has no GitHub credentials, so don't push. `raw/` stays uncommitted.
- **Log.** `PROGRESS.md` in 02's style: a UTC timestamp per launch and per decision, plus the numbers behind each gate.

## How experiment 2 produced the 26 ms figure (and how this run differs)

In 02 every run was configured at TPOT 97.2 ms: early stop, ladder stop and the recorded config. The 26 ms figure is a
re-score of those recorded requests (`analyze.py --tpot-slo-ms 26 --out-dir tpot_rescore/tpot26`), plus `bracket26` runs
for cells the 97.2 ms ladders hadn't bracketed at 26 ms. This run keeps the 97.2 ms run config and the re-scoring
analysis, so method, headers and fail-cause markers stay comparable. Two things change:

- **Ladders start at the 26 ms crossing.** At 26 ms, goodput is 0.49–1.0× the 97.2 ms value, and 34 of 52 cells fail
  TPOT first. `plans/repro_cells.json` has 0.8/0.9/1.0/1.1/1.2 × the 02 goodput at 26 ms (`g26_gqa`) for each cell.
- **The ladder stops at 26 ms.** It stops once a run is below 90% joint attainment *at 26 ms* (computed from the run's
  own records). Early stop (more than 10% failures at 97.2 ms) is unchanged. Without this change, every rung between the 26 ms
  and 97.2 ms crossings would pass and keep running.

The 26 ms value comes from 02's course rule, 2 × the batch-1 decode step (13.0 ms on `gqa`). It stays **fixed at 26 ms**
here, so the figures are comparable. Measure the `flash2` batch-1 step in step 1 and report it (the frozen README has 13.04 ms/token).

## 1. What must match the frozen engine

Source of truth: `experiments/03-frozen-baseline/README.md` on this branch. Every result header must show the right-hand
values. Change them in the restored code, never in `system/`, `scripts/`, `transfer.py` or `constants.py`.

| Setting | Experiment 2 | This run (frozen) | Where to change |
|---|---|---|---|
| Engine | `gqa` | `flash2` | `run.py` (`DISAGG_ENGINE` and `engine=` in config), `calibrate.py` (same two), `stage.py` (`engine=` in `pending`) |
| NCCL P2P channels | 1 | **4** | `stage.py` `env()` hardcodes `"1"`; `run.py` `setdefault("…", "1")`. Both become `"4"`. Assert `os.environ["NCCL_MAX_P2P_NCHANNELS"] == "4"` in `run.py` after setup. |
| Engine source | branch `experiments/02-workload-split` | `system/` at `6fa1b75`, unmodified | Run from this branch. `source_sha256` in each header pins it. 02's `run.py` hashes only `system/*.py`; add `system/*.cu`, as `scripts/run_experiment.py` now does. |
| Prefill QKV preparation | PyTorch split, Triton RMSNorm, PyTorch RoPE | native CUDA kernel `system/prefill_qkv.cu`: QKV split, Q/K RMSNorm and RoPE in one launch per layer (bitwise equal to the old path), plus `is_causal` SDPA for whole prompts | Automatic for `flash2`. It compiles with `torch.utils.cpp_extension` on first use (§2). |
| Model | Qwen3-8B @ `b968826d…` | same, BF16 weights and BF16 KV | Assert `config.model_revision == constants.MODEL_REVISION` in `run.py`. |
| Software stack | as recorded in 02 | PyTorch 2.13.0+cu132, Triton 3.7.1, vLLM 0.30.0 FA2 wrapper, **Transformers 4.51.3** | See §2. |
| Decode kernel choice | grouped GQA always | frozen rule: grouped while padded rows × 8 KV heads ≤ 4 × SMs (≤ 54 rows on A100), paged FA2 above | Automatic in `system/fast.py`; nothing to set. With 64 slots the KV is allocated paged (256-token pages), the same 18 GiB as before. |

Kept from experiment 2 on purpose. These define the experiment, not the engine: 64 decode slots per GPU, whole-prompt prefill
with batch 1, no chunking, `max_seq` 2048, round-robin routing, `MAX_PENDING_SENDS = 16` (unchanged in `constants.py`),
`traces/s2048_i*.jsonl` (400 identical requests), `slo.py` (TTFT = 3× staff quadratic, recorded TPOT 97.2 ms),
`n = max(150, ⌈rate · run_seconds⌉)`, Poisson seed 1234, and early stop at more than 10% known failures. The frozen baseline used 16 slots for the
assignment traces. The 64-slot cap is experiment 2's policy and is kept, which is why the memory check in step 1 is required.

## 2. Environment

- The frozen setup, from `experiments/03-frozen-baseline/README.md` at `6fa1b75`:
  ```bash
  export PATH="/home/team2/kvplace/.venv/bin:/usr/local/cuda/bin:$PATH"
  export PYTHONPATH="$PWD:/home/team2/gabe/gpu-runtime"      # Transformers 4.51.3 overlay
  export HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0
  export NCCL_MAX_P2P_NCHANNELS=4
  ```
  From `/home/team`, use `/home/team/kvplace/.venv`. It has PyTorch 2.13.0+cu132, Triton 3.7.1, vLLM 0.30.0 and Ninja, but
  Transformers 5.21.0. Don't modify it, since another team uses it. `/home/team2/gabe/gpu-runtime` isn't readable from `/home/team`. Ask Gabe for
  a copy, or rebuild the overlay with `pip install --no-deps --target $OVERLAY transformers==4.51.3` (plus `tokenizers`/`huggingface_hub`
  if its import fails) and put `$OVERLAY` where `gpu-runtime` is. `stage.py env()` overwrites `PYTHONPATH` with `ROOT`, so add the overlay there,
  along with `CUDA_HOME`, `TORCH_CUDA_ARCH_LIST` and the CUDA `PATH`.
- Native prefill toolchain (checked on this host): `/usr/local/cuda` → CUDA 12.9 `nvcc`, Ninja in the kvplace venv, `/usr/bin/g++`.
  The extension compiles once and is cached in `~/.cache/torch_extensions`. Compile it with `check_engine` (step 1) before the first torchrun,
  so four ranks don't build it concurrently during warmup.
- `../dynamic-disagg-realistic/.venv` (torch 2.14, vLLM 0.33) is the vLLM reference env. **Don't use it for this run.**
- `export OMP_NUM_THREADS=1 NCCL_NET=Socket HF_HUB_OFFLINE=1`.
- **The GPUs are shared.** team2 (`kvplace`) runs `flash2` jobs on all four A100s, about 17 GiB each. This
  experiment needs about 34 of the 39.5 GiB per GPU, so book a window. Before every launch, check
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader` is empty.

## 3. Steps

**Step 0. Restore and port (no GPU).**
1. Copy the code and inputs from `86e0106:experiments/02-workload-split/` into this folder:
   `*.py`, `qwen3_8b_config.json`, `traces/`, `workloads.json`, `workloads_refit.json`, `refit.json`.
   Do **not** copy `calibration*.json`, the CSVs, the figures, `plans/`, `tpot_rescore/` or `raw/`.
   `plans/repro_cells.json` is already here.
2. Make the §1 edits.
3. Ladder stop at 26 ms, in `run.py`. A new plan key `ladder_tpot_slo_s` (default `None` keeps 02's behaviour) sets the TPOT
   SLO for the ladder. After each run, `att_ladder = 100 · #(r.meets_slo(ttft_slo, ladder_tpot_slo_s) for completed r) / n`,
   and `stopped = ladder_stop and att_ladder < 90`. Store it in the summary as `attainment_ladder_planned_pct`, and use it on resume too.
   Keep it **out of** `MATCH_KEYS` and leave `tpot_slo_s` at 97.2 ms, so the run config matches 02.
4. Add a stage `repro` to `stage.py` that reads `plans/repro_cells.json` and launches one torchrun per layout. Each cell becomes
   one entry `dict(trace=…, rates=cell["rates"], run_seconds=cell["run_seconds"])` (`run.py` already honours per-entry
   `run_seconds`). Use `stage="repro"`, `ladder_stop=True`, `ladder_tpot_slo_s=0.026`, ascending rates.
   Round 2 (`--round 2`, after round 1) re-scores at 26 ms:
   - for a cell whose lowest rate fails, use `{0.6, 0.7}× g26_gqa`;
   - for a cell whose every rate passes, use `{1.35, 1.5}× g26_gqa`.

   Write the plan to `plans/repro_round2.json` before launching. If a cell is still unbracketed, stop and report it. Don't widen further.
5. Dry check: `python stage.py repro --dry` should list 52 entries, 26 of them longer than 60 s.

**Step 1. Gates (about 20 min of GPU time).**
1. `python -m scripts.check_engine --engine flash2` passes in the §2 environment. It builds the native prefill extension and checks it bit for bit.
2. `python calibrate.py` (1 GPU) writes `calibration.json`. Required: the 64-slot and ISL-2000 prefill memory check fits
   (02 recorded a peak of 33.74 of 39.49 GiB). Then `calibrate_extra`, and `calibrate.py --decode-only --batches 1 2 4 8 16`
   writes `calibration_decode_small.json`. Compare against `86e0106`:
   - **Decode step at B=48 and 64, all four contexts.** This matters most here. In 02 these steps (22–28 ms) sit right at the
     26 ms SLO, so TPOT-limited cells move by much more than the step does. A shift above about 5% means round 2 is likely.
     Report it before step 2.
   - **Prefill should be faster** than 02's 39.5–142.3 ms. The native kernel measured 7–9% lower full-model prefill on one A100
     (56.37 → 51.17 ms at 722 tokens, 113.34 → 103.97 ms at 1,651). If it's not faster, or more than about 15% faster, check that the
     native path ran (`variant == "flash2"`, `head_dim == 128`) before going on. TTFT-limited cells (18 of 52 at 26 ms) should gain about as much.
   - The batch-1 step (02: 12.9–13.0 ms) gives the course-rule SLO for `flash2`. Record it. The SLO stays 26 ms.
3. Smoke: one 2P2D launch at ISL 1728, rates {7, 14}, 30 s. Check that the header shows `engine=flash2` and
   `nccl_max_p2p_nchannels=4`, that every request completes at 7 rps, and that `attainment_ladder_planned_pct` is written.

**Step 2. Round 1 (5.5–7.3 h).** `python stage.py repro` covers 52 cells with up to 5 rates each. The ladder stop usually ends
a cell after 3–4 rates. Order: 1p3d, 2p2d, coloc, 3p1d (3P1D has the 240–300 s cells, so it goes last). Resumable: an
interrupted launch reruns only missing results. Log each launch to `PROGRESS.md`.

**Step 3. Round 2 (about 0.5–1 h).** `python stage.py repro --round 2` for the cells not bracketed at 26 ms only.

**Step 4. Analyze.** `python analyze.py --tpot-slo-ms 26 --out-dir tpot26`, then `tpot26/goodput_abs_causes_logosl.png`. The figure reads only the
seed-1234 crossings at 26 ms and each cell's first-fail cause. Also run plain `python analyze.py` for `serving.csv`, but don't
report its 97.2 ms crossings: most are unbracketed because the ladders stop below them. The model columns combine the new
calibration with 02's refit factors and aren't used in this figure.

**Step 5. Write-up.** `results.md` with the new figure next to `86e0106`'s `tpot_rescore/tpot26/goodput_abs_causes_logosl.png`
and a per-cell table (`g26_gqa`, `g26_flash2`, ratio, fail cause before and after). Include the decode-step comparison from step 1. Flag any cell
whose fail cause flipped or whose goodput moved by more than 10%.

## 4. Done when

- 52 cells bracketed at 26 ms (`goodput_kind == "~"` in `tpot26/goodput.csv`), 0 crashes, 0 incomplete runs that weren't early-stopped.
- Every result header shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, `tpot_slo_s=0.0972`, the frozen `model_revision` and one `source_sha256`.
- `tpot26/goodput_abs_causes_logosl.{png,pdf}`, `tpot26/goodput.csv`, `serving.csv`, `calibration*.json`, `results.md` and `PROGRESS.md` are committed.
  `raw/` stays gitignored, so record its host path in `results.md`.

## 5. Out of scope, and what that costs

Experiment 2 took about 14.5 h of GPU time and 419 runs. This run takes about 7.5 h and skips:

| Skipped | Experiment 2 time | Why it can be skipped here | What is lost |
|---|---|---|---|
| Discovery chain: `smoke` ladders, `core`, `refit`, `edge`, `extend`, `refine*`, 60 s runs for long cells | ~5 h | The 13 ISLs, each cell's run length and a rate near its 26 ms crossing are known from 02 (`plans/repro_cells.json`). | No model-predicted vs measured check for `flash2`. No independent choice of ISLs or of the long cells (§6). No 60 s goodput column. |
| Repeated `long` rounds and rule changes | ~6 h → ~4–5 h kept | The final run lengths are applied once. | Nothing for this figure. |
| `bracket26` as a separate stage | ~1 h | Folded in: the ladders already target 26 ms. | Nothing. |
| The 97.2 ms figure set | (shared runs) | The ladders stop below the 97.2 ms crossing. | The main-folder `goodput_abs_causes_logosl` and the other 97.2 ms figures. They would need about 1–2 h more of rungs above the 26 ms crossing. |
| `confirm` (seeds 2345/3456) | ~20 min | Not in this figure | No seed error bars. |
| `pareto`, `fixed_rate` | ~3.3 h | Latency figures only | `latency_pareto*`, `latency_fixed_5rps`. |
| 1-channel control | — | Not chosen | The figure changes both the engine and the channel count compared with 02. Channels affect the first→second token gap, which counts in TPOT for short outputs. |

## 6. Known risks

- **The SLO is close to the decode step.** At 26 ms, TPOT-limited cells sit where the B≈64 decode step (22–28 ms on `gqa`) almost equals
  the SLO. So a few percent of engine speed, or a few ms of handoff gap from the 4 channels, moves those crossings disproportionately.
  The ladders are 0.8–1.2× and round 2 reaches 0.6× and 1.5×. Step 1 gives the warning.
- **Faster prefill shifts TTFT-limited cells upward.** The TTFT SLO is fixed by `slo.py`, so the native prefill kernel's 7–9% gain
  goes straight into those crossings, and the frozen 28/s chat test gained even more from shorter queues. Most should still land inside the 1.2× rung;
  round 2 covers the rest.
- **Long-cell selection carried over.** Cells were picked for long runs from `gqa` 60 s data: steady-state decode batch ≥ 0.85 × 64, or
  output length ≥ 450. Most of that depends on output length, so `flash2` should select the same cells. A 60 s cell with a late-run decode batch of
  ≥ 54 under `flash2` (`decode_mean_batch_late` in `serving.csv`) breaks this assumption. List such cells in `results.md` instead of rerunning them.
- **Never overwrite raw results.** `run.py` writes `_vN` instead of overwriting (fix from the 02 log, 03:21). Keep it that way.
- **Run until done.** In 02 the host was killed for idleness mid-run. Run under `stage.py`'s detached launcher and check that results resume.
