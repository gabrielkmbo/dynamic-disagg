# Experiment 2: workload phase split vs. fixed P/D split

Question: with FLOPs per request held constant (`ISL + OSL = 2048`), does SLO
goodput for a fixed four-GPU split (1P3D, 2P2D, 3P1D) peak when the workload's
phase demand ratio `ρ = T_p / T_d` matches the split's `ρ* = nP / nD`?
The plan is in [HANDOFF.md](HANDOFF.md), the results are in [results.md](results.md), and
the run log is in [PROGRESS.md](PROGRESS.md).

## Design

- **Engine and serving policy, fixed in every cell:** `gqa` engine; whole-prompt
  prefill with batch 1; 64 decode slots per GPU; `max_seq` 2048;
  `NCCL_MAX_P2P_NCHANNELS=1`; round-robin routing; `MAX_PENDING_SENDS=16`.
  Shared code in `system/`, `scripts/`, `transfer.py` and `constants.py` is
  imported, never modified.
- **Traces:** `traces/s2048_i{ISL}.jsonl`, each 400 identical requests.
- **SLOs (`slo.py`):**
  - TTFT SLO = 3 × the exact quadratic through the staff HF prefill p50s in
    `constants.TRACES`; the code asserts the fitted coefficients.
  - TPOT SLO = 97.2 ms.
- **Calibration (`calibrate.py`, 1 GPU):**
  - prefill p50 at 13 lengths;
  - decode step p50 on a grid of batch {16, 32, 48, 64} × ctx {512, 1024, 1536, 1984};
  - peak memory with 64 slots plus an ISL-2000 prefill.
- **Model (`model.py`):**
  - `T_p = prefill_p50 / U_P`, with `U_P = 0.85`.
  - `T_d = (OSL − 1) · step(64, ISL + OSL/2) / 64`.
  - Predicted capacity is `min(nP/T_p, nD/T_d)`; the fungible bound is `4/(T_p + T_d)`.
  - Workloads are chosen by inverting target ρ ∈ {1/6, 1/3, 0.6, 1, 1.7, 3, 6} to an ISL.
  - The rate ladder is {0.7, 0.85, 1, 1.15, 1.3} × predicted.
- **Runner (`run.py`):** one torchrun launch per layout runs every trace and
  rate. Each run's `n = max(150, ⌈60 · rate⌉)`, at Poisson seed 1234.
  - **Ladder stop:** after a run below 90% joint attainment, the remaining rates for that trace are skipped.
  - **Early stop:** once known failures exceed 10% of n, the controller stops
    dispatching new requests and drains the ones already in flight.
    Attainment counts undispatched requests as failures.
  - **Busy-time meters:** wrappers on the engine instance record prefill and
    decode busy time and the decode batch per step, in per-second bins.
  - **Resume:** a result whose recorded config matches is skipped on rerun.
- **Analysis (`analyze.py`, `plots.py`):**
  - `serving.csv` has one row per run.
  - `goodput.csv` has the 90% crossing for each (layout, ISL): linear
    interpolation between the last passing and the first failing rate, or
    `≥`/`<` when the crossing isn't bracketed.
  - Busy fractions are measured over the arrival window after the first 10 s.
  - **Analytic MFU/MBU (`mfu_mbu.py`):** no hardware counters were recorded. Each prefill call and
    decode step is charged its model FLOPs and minimum HBM bytes (Qwen3-8B shape, `roofline.py`) and divided
    by A100 peak (312 TFLOP/s, 1.555 TB/s) × GPUs × wall time, over the same window. Reported per pool
    (prefill GPUs, decode GPUs, all 4; colocated: each phase's share of the 4), both time-averaged and per
    busy second. Columns `mfu_*`, `mbu_*`, `busy_*` in `serving.csv`, `top_pass_mfu_*`/`top_pass_mbu_*` in
    `goodput.csv`, long format in `mfu_mbu.csv`, figures `mfu_mbu.png` (time-averaged) and `mfu_mbu_busy.png` (in-call), plus the pools' busy fractions in `busy.png`. `utilization_isl.png` is `utilization.png` on the same ISL axis. See the docstring and `results.md`
    for what it does not count.

## Reproduce

```bash
cd /home/jstrz/project/dynamic-disagg && source .venv/bin/activate
export OMP_NUM_THREADS=1 NCCL_NET=Socket PYTHONPATH=$PWD
E=experiments/02-workload-split
python $E/stage.py all --dry        # print what would run (no GPU work)
python $E/stage.py all              # every stage below, in order (detaches; log raw/all.log)
```

`all` runs these stages in order. Every one is resumable: it skips runs whose result file
already matches its config, and it skips a whole torchrun launch when nothing is left to do.
`calibrate` and `calibrate_extra` never re-measure when their JSON already exists. Rerunning
`all` after adding a workload therefore runs only the new points.

| stage | what it does |
|---|---|
| `calibrate` | 1 GPU: prefill p50, decode-step grid, 64-slot memory → `calibration.json` |
| `predict` | `workloads.json` (the 7-point grid and its ladders) and its traces |
| `smoke` | 2P2D near ρ = 1, at 0.5×/2×/2.5× plus a follow-on run |
| `core` | 1P3D, 2P2D, 3P1D × 7 grid workloads × ladder |
| `calibrate_extra` | 1 GPU: prefill only, at `model.EXTRA_PREFILL_LENS` → `calibration_extra.json` (merged only outside [512, 2000]) |
| `refit` | §7 refit from core cells → `refit.json`, `workloads_refit.json` (grid + `model.EXTRA_ISLS`), traces |
| `edge` | §7 grid-edge workload ISL 576 on the three splits (refit ladders) |
| `extend` | ISLs 320, 1136, 1648, 1888, 2016 on the three splits (refit ladders) |
| `coloc` | colocated × every workload in `workloads_refit.json` |
| `refine` ×4 | unbracketed cells: grid (calibration factors), edge, and extend (refit factors). Extend gets a second step |
| `confirm` | 2P2D core peak ± 1 workload, seeds 2345/3456, 120 s runs (chosen from core runs only) |
| `bracket` | brackets every cell re-scored at `model.BRACKET_TPOT_SLOS_MS` (26 ms), at the cell's own run length |
| `long` | reruns decode-bound cells whose 60 s runs never reach steady state, at 60–300 s (cells chosen from the 60 s data; `plans/long_cells.json`) |
| `analyze` | `serving.csv`, `goodput.csv`, `peaks.csv`, `mfu_mbu.csv`, figures |

To add more workloads, append ISLs to `EXTRA_ISLS` in `model.py`, for example as a new key with a
matching stage added to `stage.py`. If any are outside [512, 2000], add their lengths to
`EXTRA_PREFILL_LENS` and delete `calibration_extra.json` so it is re-measured. Then run `all`.

Within a cell, only its longest runs count toward goodput, so the `long` reruns supersede the 60 s
runs (`goodput.csv` keeps the 60 s value as `goodput_60s_rps`). An existing result file whose
config differs is never overwritten: the new run gets the next `_vN` tag.

Single stages can be run as `python $E/stage.py <stage> [--fg]`.
`--workloads` selects which prediction file sets rate ladders and refine factors.
`analyze.py` reports every cell under both the calibration model
(`rho`, `eta`, `predicted_rps`) and the refit model (`*_refit`).
`phase_balance.png` uses the refit model, and `phase_balance_calibration.png` uses the calibration model.
Smoke runs are excluded from goodput.

GPU stages detach and log to `raw/<stage>.log`, plus one log per layout launch.
Plans are written to `plans/`, and raw runs go to `raw/<stage>/<layout>_i<ISL>_r<rate>[_s<seed>][_vN].jsonl`.
PROGRESS.md records each §7 correction and why it was made.

`python $E/mfu_mbu.py` prints `mfu_mbu.csv` as a table. `roofline.py` reads the model shape from the HF cache
and falls back to `qwen3_8b_config.json` (the same shape fields) on machines without it.

### Post-hoc TPOT re-scoring

The runs were made under the staff TPOT SLO (97.2 ms). The course rule applied to this
engine (2 × its 13.0 ms batch-1 decode step, `calibration_decode_small.json`) gives about 26 ms.
These commands re-score the recorded runs under a different TPOT SLO. They change no run and
don't touch the main outputs:

```bash
python $E/rescore_tpot.py                                          # tpot_rescore/: 26/40/60/97.2 ms panels
python $E/analyze.py --tpot-slo-ms 26 --out-dir $E/tpot_rescore/tpot26   # every main figure + CSV at 26 ms
```

The ladders were chosen for 97.2 ms. A cell whose lowest tested rate fails at the tighter SLO
is therefore reported as a bound and drawn hollow.
