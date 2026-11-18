# Experiment 4: workload split on the frozen engine (`flash2`)

**Goal:** reproduce `goodput_abs_causes_logosl.png` from experiment 2 (`86e0106`,
`experiments/02-workload-split/`) with the frozen GPU engine of `gabe/frozen-engines` (`6968ee9`)
in place of `gqa`. Same 52 cells (13 workloads with `ISL + OSL = 2048` × colocated, 1P3D, 2P2D, 3P1D), same
per-cell run lengths, seed 1234, TPOT SLO 97.2 ms. Nothing else from experiment 2 is redone (see
"Out of scope").

Budget: about **6.5 h of exclusive 4×A100 time** (7.5 h if many cells need round 2), plus about 1 h of setup and checks.

## 1. What must match the frozen engine

Source of truth: `experiments/03-frozen-baseline/README.md` on this branch. Every result header must show
the values in the right column. Change them in the restored code, never in `system/`, `scripts/`, `transfer.py` or `constants.py`.

| Setting | Experiment 2 | This run (frozen) | Where to change |
|---|---|---|---|
| Engine | `gqa` | `flash2` | `run.py` (`DISAGG_ENGINE` and `engine=` in config), `calibrate.py` (same two), `stage.py` (`engine=` in `pending`) |
| NCCL P2P channels | 1 | **4** | `stage.py` `env()` hardcodes `"1"`; `run.py` `setdefault("…", "1")`. Both become `"4"`. Assert `os.environ["NCCL_MAX_P2P_NCHANNELS"] == "4"` in `run.py` after setup. |
| Engine source | branch `experiments/02-workload-split` | `system/` at `6968ee9`, unmodified | Run from this branch. `source_sha256` in each header pins it. |
| Model | Qwen3-8B @ `b968826d…` | same, BF16 weights and BF16 KV | Assert `config.model_revision == constants.MODEL_REVISION` in `run.py`. |
| Software stack | as recorded in 02 | PyTorch 2.13.0+cu132, Triton 3.7.1, vLLM 0.30.0 FA2 wrapper, **Transformers 4.51.3** | See §2. |
| Decode kernel choice | grouped GQA always | frozen rule: grouped while padded rows × 8 KV heads ≤ 4 × SMs (≤ 54 rows on A100), paged FA2 above | Automatic in `system/fast.py`; nothing to set. With 64 slots the KV is allocated paged (256-token pages), the same 18 GiB as before. |

Kept from experiment 2 on purpose. These define the experiment, not the engine, and stay identical:
64 decode slots per GPU, whole-prompt prefill with batch 1, no chunking, `max_seq` 2048, round-robin
routing, `MAX_PENDING_SENDS = 16` (unchanged in `constants.py`), `traces/s2048_i*.jsonl` (400 identical
requests), `slo.py` (TTFT = 3× staff quadratic, TPOT 97.2 ms), `n = max(150, ⌈rate · run_seconds⌉)`,
Poisson seed 1234, early stop at more than 10% known failures, and the ladder stop below 90% joint attainment.
The frozen baseline used 16 slots for the assignment traces. The 64-slot cap is experiment 2's policy and is kept, which is why the memory check in step 1 is required.

## 2. Environment

- `/home/team/kvplace/.venv` matches the frozen PyTorch, Triton and vLLM versions, but has Transformers 5.21.0.
  Don't modify it, since another team uses it.
- The frozen setup is `source /home/team2/gabe/gpu_env.sh`, which adds a Transformers 4.51.3 overlay.
  It isn't readable from `/home/team`. Ask Gabe for a copy, or rebuild the overlay:
  `pip install --no-deps --target $OVERLAY transformers==4.51.3` (plus `tokenizers`/`huggingface_hub`
  if its import fails), then `PYTHONPATH=$OVERLAY:$ROOT`. `stage.py env()` sets `PYTHONPATH=ROOT`,
  so add the overlay there too.
- `../dynamic-disagg-realistic/.venv` (torch 2.14, vLLM 0.33) is the vLLM reference env. **Don't use it for this run.**
- `export OMP_NUM_THREADS=1 NCCL_NET=Socket HF_HUB_OFFLINE=1`.
- **The GPUs are shared.** team2 (`kvplace`) runs `flash2` jobs on all four A100s, about 17 GiB each. This
  experiment needs about 34 of the 39.5 GiB per GPU, so book a window. Before every launch, check
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader` is empty.

## 3. Steps

**Step 0. Restore and port (no GPU).**
1. Copy the code and inputs from `86e0106:experiments/02-workload-split/` into this folder:
   `*.py`, `qwen3_8b_config.json`, `traces/`, `workloads.json`, `workloads_refit.json`, `refit.json`.
   Do **not** copy `calibration*.json`, the CSVs, the figures, `plans/` or `raw/`.
   `plans/repro_cells.json` is already here.
2. Make the §1 edits. Change `HERE`-relative paths only if needed; the folder name changes, the layout doesn't.
3. Add a stage `repro` to `stage.py` that reads `plans/repro_cells.json` and launches one torchrun per
   layout. Each cell becomes one entry `dict(trace=…, rates=cell["rates"], run_seconds=cell["run_seconds"])`
   (`run.py` already honours per-entry `run_seconds`). Use `stage="repro"`, `ladder_stop=True`, ascending rates.
   Round 2, run once after round 1 with `--round 2`: for a cell whose lowest rate fails, use
   `{0.7, 0.75}× g_gqa`. For a cell whose every rate passes, use `{1.25, 1.35}× g_gqa`. Write the round 2 plan to
   `plans/repro_round2.json` before launching. If a cell is still unbracketed, stop and report it. Don't widen further.
4. Dry check: `python stage.py repro --dry` should list 52 entries, 26 of them longer than 60 s.

**Step 1. Gates (about 20 min of GPU time).**
1. `python -m scripts.check_engine --engine flash2` passes in the §2 environment.
2. `python calibrate.py` (1 GPU) writes `calibration.json`. Required: the 64-slot and ISL-2000 prefill memory
   check fits (02 recorded a peak of 33.74 of 39.49 GiB). Then `calibrate_extra`. Compare against `86e0106`'s
   calibration: decode step at B=64 should be within about 10% of 22.1–28.3 ms, prefill within about 5% of 39.5–142.3 ms.
   A bigger shift means the round 1 ladders may miss. Report it before step 2.
3. Smoke: one 2P2D launch at ISL 1728, rates {7, 14}, 30 s. Check that the result header shows `engine=flash2` and
   `nccl_max_p2p_nchannels=4`, and that every request completes at 7 rps.

**Step 2. Round 1 (about 5.5 h).** `python stage.py repro` covers 52 cells with up to 4 rates each, and the ladder stop
usually ends a cell after 3 rates. Order: 1p3d, 2p2d, coloc, 3p1d (3P1D has the 240–300 s cells, so it goes last).
Resumable: an interrupted launch reruns only missing results. Log each launch to `PROGRESS.md`.

**Step 3. Round 2 (about 0.5–1 h).** `python stage.py repro --round 2` for the unbracketed cells only.

**Step 4. Analyze.** `python analyze.py`, then `goodput_abs_causes_logosl.png`. The figure reads only the seed-1234 and
97.2 ms crossings and each cell's first-fail cause from `goodput.csv`. The model columns (`rho_refit`, `predicted_*`)
combine the new calibration with experiment 2's refit factors in `workloads_refit.json`. They are not used
in this figure. Label them as such if they're reported.

**Step 5. Write-up.** `results.md` with the new figure next to `86e0106`'s and a per-cell table
(`g_gqa`, `g_flash2`, ratio, fail cause before and after). Flag any cell whose fail cause flipped or whose goodput moved by more than 10%.

## 4. Done when

- 52 cells bracketed at 97.2 ms (`goodput_kind == "~"`), 0 crashes, 0 incomplete runs that weren't early-stopped.
- Every result header shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, the frozen `model_revision` and one `source_sha256`.
- `goodput_abs_causes_logosl.{png,pdf}`, `goodput.csv`, `serving.csv`, `results.md` and `PROGRESS.md` are committed. `raw/` stays gitignored, so record its host path in `results.md`.

## 5. Out of scope, and what that costs

Experiment 2 took about 14.5 h of GPU time and 419 runs. This run skips:

| Skipped | Experiment 2 time | Why it can be skipped here | What is lost |
|---|---|---|---|
| Discovery chain: `smoke` ladders, `core`, `refit`, `edge`, `extend`, `refine*`, 60 s runs for long cells | ~5 h | The 13 ISLs, each cell's run length and a rate near its crossing are already known from 02 (`plans/repro_cells.json`). Ladders start at 0.85–1.15× the old goodput instead of a model prediction. | No model-predicted vs measured check for `flash2`. No independent choice of ISLs or of the long cells (§6). No 60 s goodput column (`goodput_60s_rps` equals goodput for the 26 cells longer than 60 s). |
| Repeated `long` rounds and rule changes | ~6 h → ~4 h kept | The final run lengths are applied once. | Nothing for this figure. |
| `confirm` (seeds 2345/3456) | ~20 min | Not in this figure | No seed error bars. |
| `bracket26` and the 26 ms re-scored figure set | ~1 h | Not in this figure | `tpot_rescore/tpot26/` isn't reproduced. Re-scoring is possible, but cells unbracketed at 26 ms stay bounds. |
| `pareto`, `fixed_rate` | ~3.3 h | Latency figures only | `latency_pareto*`, `latency_fixed_5rps`. |
| 1-channel control | — | Not chosen | The figure changes both the engine and the channel count compared with 02. |

## 6. Known risks

- **Long-cell selection carried over.** Cells were picked for long runs from `gqa` 60 s data: steady-state decode batch
  ≥ 0.85 × 64, or output length ≥ 450. Most of that depends on output length, so `flash2` should select the same cells. A 60 s cell with
  a decode batch late in the run of ≥ 54 under `flash2` (`decode_mean_batch_late` in `serving.csv`) breaks this
  assumption. List such cells in `results.md` instead of rerunning them.
- **Ladder miss.** If `flash2` capacity moves by more than about 15%, round 2 is needed. The step 1 calibration comparison predicts this.
- **Never overwrite raw results.** `run.py` writes `_vN` instead of overwriting (fix from the 02 log, 03:21). Keep it that way.
- **Run until done.** In 02 the host was killed for idleness mid-run. Run under `stage.py`'s detached launcher and check that results resume.
