# Experiment 4: workload split at TPOT 26 ms on the frozen `flash2` engine

Reproduces experiment 2's `tpot_rescore/tpot26/goodput_abs_causes_logosl.png` (`86e0106`) with the frozen GPU engine
(`flash2`, native CUDA prefill QKV kernel, `system/` at `6fa1b75`) instead of `gqa`, and 4 NCCL P2P channels instead of 1.
Same 52 cells (13 workloads with ISL + OSL = 2048 × coloc / 1P3D / 2P2D / 3P1D), per-cell run lengths, seed 1234,
TTFT SLO from `slo.py`, 64 decode slots, recorded TPOT SLO 97.2 ms, re-scored at **TPOT 26 ms**. Method: `HANDOFF.md`; log: `PROGRESS.md`.

**Result.** Every cell is bracketed at 26 ms (`goodput_kind == "~"` for 52/52). `flash2` raises goodput in all 52 cells,
by 1.02–1.30× (median 1.13×). The figure keeps 02's shape: coloc leads at long outputs (1P3D ties it at ISL 1136–1280),
2P2D leads from ISL 1728 to 1888, 2P2D and 3P1D tie at 1920, and 3P1D leads at ISL 1984–2016. 3 of 52 fail causes flipped (all TPOT → TTFT). 41 of 52 cells moved by more than 10%.

| `flash2` (this run) | `gqa` (`86e0106`) |
|---|---|
| ![flash2](tpot26/goodput_abs_causes_logosl.png) | ![gqa](tpot26/goodput_abs_causes_logosl_gqa_86e0106.png) |

`tpot26/goodput_abs_causes_logosl.{png,pdf}`, `tpot26/goodput.csv`. The right-hand image is a copy of
`86e0106:experiments/02-workload-split/tpot_rescore/tpot26/goodput_abs_causes_logosl.png`.

## Deviation from the handoff

- **Shifted ladders for coloc and 3P1D (approved, 22:00 UTC).** coloc/3p1d round 1 used 0.9–1.35× after 1p3d passed every
  0.8×/0.9× rung; 1p3d/2p2d used 0.8–1.2×. Rates are `sorted({sig2(f · g26_gqa)})`, so the 1.35× tags are the ones round 2
  would have made. Recorded in `plans/repro_cells.json` (`note_round1_shift`; original at `c38453a`). The stop was a SIGTERM
  to the `stage.py` parent only, and the running 2P2D torchrun finished untouched. No `*.py` changed, so all results share one `source_sha256`.
- **10 h GPU budget lifted by the user.** It wasn't reached anyway: about 8.1 h from the first check to the end of round 2.
- **Environment additions.** Transformers 4.51.3 refuses the kvplace venv's tokenizers 0.23.3 and huggingface_hub 2.3.0, so the
  `--no-deps --target` overlay also holds tokenizers 0.21.4 and huggingface_hub 0.36.2. The kvplace venv has no matplotlib, so
  plotting used a second `--no-deps` overlay (matplotlib 3.11.2) for `analyze.py` only. Both are under
  `/home/team/.claude-jan/jobs/e0cd4fee/` and the venv is unmodified.

## Runs

- Round 1: 229 runs (1P3D 19:40–21:36, 2P2D 21:36–23:39, coloc 23:40–01:12, 3P1D 01:12–03:29 UTC). Round 2 (`plans/repro_round2.json`):
  14 cells, all on the high side (8 1P3D: ISL 1136, 1648–2016; 6 2P2D: ISL 1136, 1840–2016). Each failed its 1.35× rung
  (2.6–50.7%; the TTFT-limited cells drop from about 91% at 1.2× to under 13%), so the 1.5× rungs were skipped. 03:31–03:39.
- 243 repro runs, 141,434 requests, all dispatched requests completed. 26 runs early-stopped (more than 10% failures at 97.2 ms).
  0 crashes, 0 drain timeouts, 0 incomplete runs that weren't early-stopped, no `_vN` versions.
- Every header: `engine=flash2`, `nccl_max_p2p_nchannels=4`, `tpot_slo_s=0.0972`, `model_revision=b968826d9c46…`,
  `source_sha256=5f3499aa…` (one value).
- Raw results (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/04-workload-split-flash2/raw/`
  (`raw/repro/*.jsonl`, `raw/smoke/`, launch logs).
- `serving.csv` (plain `analyze.py`) is committed. Its 97.2 ms crossings aren't reported: the ladders stop below most of them.

## Step 1 gates: `flash2` vs `gqa` calibration (one A100, p50)

| | ctx 512 | ctx 1024 | ctx 1536 | ctx 1984 |
|---|---:|---:|---:|---:|
| Decode step B48, ms | 19.03 → 16.63 (−12.6%) | 20.74 → 19.10 (−7.9%) | 22.37 → 21.57 (−3.6%) | 23.87 → 23.72 (−0.6%) |
| Decode step B64, ms | 22.13 → 18.33 (−17.2%) | 24.02 → 21.76 (−9.4%) | 26.04 → 25.27 (−3.0%) | 28.30 → 28.35 (+0.2%) |
| Decode step B1, ms | 12.91 → 13.48 | 12.95 → 12.91 | 12.98 → 12.95 | 13.02 → 13.00 |

- Decode B48/B64 moved by more than 5% at ctx ≤ 1024, which flagged round 2 as likely (it was needed for 14 cells).
- The batch-1 step is 12.9–13.5 ms, so the course rule (2 × step) still gives about 26 ms. The SLO stayed fixed at 26 ms.
- Prefill is 5.8–9.3% faster on the 512–2000 grid (512: 39.5 → 35.8 ms; 2000: 142.3 → 133.2 ms). Short extra lengths are much
  faster (256: 36.3 → 20.4 ms), where `gqa` sat at a flat ~36 ms floor. The native path ran (`variant=flash2`, `head_dim=128`).
  `check_engine --engine flash2` passed.
- Memory with 64 slots and an ISL 2000 prefill: peak 33.74 of 39.49 GiB (02: 33.74).
- Smoke (2P2D, ISL 1728, 7 and 14 rps, 30 s): 210/210 completed at 7 rps.

## What moved

- **TPOT-limited cells moved more than the decode step.** As `HANDOFF.md` §6 expected, the B≈64 step sits close to 26 ms, so a
  0–17% faster step gave 1.03–1.30× goodput (31 cells now fail TPOT first, median 1.13×). The largest gains are in 3P1D at ISL 1136–1648 (1.23–1.30×), where one decoder
  runs near 64 rows at short contexts.
- **TTFT-limited cells gained about 2–3× the prefill speedup.** 1P3D ISL 1648–2016 and 2P2D ISL 1840–2016 rose 1.17–1.21× from a
  6–7% faster prefill (21 cells now fail TTFT first, 1.02–1.22×). That's the queueing effect seen in the frozen 28/s chat test. These cells sit at about 91% attainment at
  1.2× and collapse below 13% at 1.35×, so their crossings are tight.
- **Smallest changes:** 3P1D ISL 1984/2016 (1.02×, TTFT-bound on three prefill GPUs) and 2P2D ISL 1648 (1.03×).
- **Fail causes flipped (TPOT → TTFT):** coloc ISL 576, 1P3D ISL 576, 1P3D ISL 1136. With faster decode these cells now fail
  TTFT first. At 1P3D ISL 1136 the 1.35× run early-stopped on TTFT.
- **Long-cell selection (§6) holds.** At its top passing rate, no 60 s cell reaches a late-run decode batch of 54 or more. The
  largest is 2P2D ISL 1728 at 42.9. The highest on any non-early-stopped run is 53.0 (2P2D ISL 1648 at its failing 11 rps rung).
  No cells are listed.
- Not measured here (§5): seed error bars, 60 s goodput, the 97.2 ms figures, and a 1-channel control. The figure changes the
  engine and the channel count together.

## Per cell (seed 1234, TPOT 26 ms)

Flag: fail cause flipped, or goodput moved by more than 10%.

| Layout | ISL | OSL | Run s | g26_gqa | g26_flash2 | Ratio | Fail cause gqa → flash2 | Flag |
|---|---:|---:|---:|---:|---:|---:|---|---|
| coloc | 320 | 1728 | 210 | 5.50 | 5.78 | 1.05 | TTFT → TTFT |  |
| coloc | 576 | 1472 | 180 | 5.44 | 6.64 | 1.22 | TPOT → TTFT | cause flipped, +22% |
| coloc | 896 | 1152 | 150 | 6.14 | 6.95 | 1.13 | TPOT → TPOT | +13% |
| coloc | 1136 | 912 | 120 | 6.89 | 7.78 | 1.13 | TPOT → TPOT | +13% |
| coloc | 1280 | 768 | 120 | 7.53 | 8.23 | 1.09 | TPOT → TPOT |  |
| coloc | 1568 | 480 | 120 | 7.92 | 8.98 | 1.13 | TPOT → TPOT | +13% |
| coloc | 1648 | 400 | 60 | 8.93 | 9.91 | 1.11 | TPOT → TPOT | +11% |
| coloc | 1728 | 320 | 60 | 8.43 | 9.50 | 1.13 | TPOT → TPOT | +13% |
| coloc | 1840 | 208 | 60 | 9.20 | 10.25 | 1.11 | TPOT → TPOT | +11% |
| coloc | 1888 | 160 | 60 | 9.87 | 10.54 | 1.07 | TPOT → TPOT |  |
| coloc | 1920 | 128 | 60 | 9.92 | 11.00 | 1.11 | TPOT → TPOT | +11% |
| coloc | 1984 | 64 | 60 | 10.00 | 10.68 | 1.07 | TPOT → TPOT |  |
| coloc | 2016 | 32 | 60 | 9.24 | 10.29 | 1.11 | TPOT → TPOT | +11% |
| 1p3d | 320 | 1728 | 210 | 4.54 | 4.87 | 1.07 | TTFT → TTFT |  |
| 1p3d | 576 | 1472 | 180 | 4.99 | 5.59 | 1.12 | TPOT → TTFT | cause flipped, +12% |
| 1p3d | 896 | 1152 | 150 | 5.87 | 6.63 | 1.13 | TPOT → TPOT | +13% |
| 1p3d | 1136 | 912 | 120 | 6.67 | 8.08 | 1.21 | TPOT → TTFT | cause flipped, +21% |
| 1p3d | 1280 | 768 | 120 | 7.25 | 8.22 | 1.13 | TTFT → TTFT | +13% |
| 1p3d | 1568 | 480 | 120 | 5.76 | 6.39 | 1.11 | TTFT → TTFT | +11% |
| 1p3d | 1648 | 400 | 60 | 5.74 | 6.91 | 1.21 | TTFT → TTFT | +21% |
| 1p3d | 1728 | 320 | 60 | 4.91 | 5.91 | 1.20 | TTFT → TTFT | +20% |
| 1p3d | 1840 | 208 | 60 | 4.55 | 5.51 | 1.21 | TTFT → TTFT | +21% |
| 1p3d | 1888 | 160 | 60 | 4.70 | 5.61 | 1.19 | TTFT → TTFT | +19% |
| 1p3d | 1920 | 128 | 60 | 4.48 | 5.42 | 1.21 | TTFT → TTFT | +21% |
| 1p3d | 1984 | 64 | 60 | 4.26 | 5.12 | 1.20 | TTFT → TTFT | +20% |
| 1p3d | 2016 | 32 | 60 | 4.41 | 5.31 | 1.20 | TTFT → TTFT | +20% |
| 2p2d | 320 | 1728 | 240 | 2.99 | 3.33 | 1.12 | TPOT → TPOT | +12% |
| 2p2d | 576 | 1472 | 180 | 3.45 | 3.84 | 1.11 | TPOT → TPOT | +11% |
| 2p2d | 896 | 1152 | 150 | 4.07 | 4.55 | 1.12 | TPOT → TPOT | +12% |
| 2p2d | 1136 | 912 | 120 | 4.53 | 5.49 | 1.21 | TPOT → TPOT | +21% |
| 2p2d | 1280 | 768 | 120 | 5.14 | 5.92 | 1.15 | TPOT → TPOT | +15% |
| 2p2d | 1568 | 480 | 120 | 8.05 | 8.65 | 1.08 | TPOT → TPOT |  |
| 2p2d | 1648 | 400 | 60 | 9.60 | 9.93 | 1.03 | TPOT → TPOT |  |
| 2p2d | 1728 | 320 | 60 | 10.62 | 12.23 | 1.15 | TPOT → TPOT | +15% |
| 2p2d | 1840 | 208 | 60 | 11.14 | 13.03 | 1.17 | TTFT → TTFT | +17% |
| 2p2d | 1888 | 160 | 60 | 11.12 | 13.03 | 1.17 | TTFT → TTFT | +17% |
| 2p2d | 1920 | 128 | 60 | 11.15 | 13.05 | 1.17 | TTFT → TTFT | +17% |
| 2p2d | 1984 | 64 | 60 | 10.21 | 12.11 | 1.19 | TTFT → TTFT | +19% |
| 2p2d | 2016 | 32 | 60 | 10.20 | 12.11 | 1.19 | TTFT → TTFT | +19% |
| 3p1d | 320 | 1728 | 300 | 1.42 | 1.60 | 1.13 | TPOT → TPOT | +13% |
| 3p1d | 576 | 1472 | 270 | 1.59 | 1.74 | 1.10 | TPOT → TPOT |  |
| 3p1d | 896 | 1152 | 240 | 1.87 | 2.14 | 1.14 | TPOT → TPOT | +14% |
| 3p1d | 1136 | 912 | 180 | 1.94 | 2.47 | 1.27 | TPOT → TPOT | +27% |
| 3p1d | 1280 | 768 | 180 | 2.18 | 2.84 | 1.30 | TPOT → TPOT | +30% |
| 3p1d | 1568 | 480 | 120 | 3.37 | 4.15 | 1.23 | TPOT → TPOT | +23% |
| 3p1d | 1648 | 400 | 90 | 3.96 | 4.95 | 1.25 | TPOT → TPOT | +25% |
| 3p1d | 1728 | 320 | 90 | 5.00 | 5.76 | 1.15 | TPOT → TPOT | +15% |
| 3p1d | 1840 | 208 | 60 | 8.01 | 8.97 | 1.12 | TPOT → TPOT | +12% |
| 3p1d | 1888 | 160 | 60 | 10.02 | 11.18 | 1.12 | TPOT → TPOT | +12% |
| 3p1d | 1920 | 128 | 60 | 12.50 | 12.98 | 1.04 | TPOT → TPOT |  |
| 3p1d | 1984 | 64 | 60 | 18.00 | 18.32 | 1.02 | TTFT → TTFT |  |
| 3p1d | 2016 | 32 | 60 | 17.95 | 18.32 | 1.02 | TTFT → TTFT |  |
