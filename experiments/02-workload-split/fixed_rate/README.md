# Latency at one fixed rate (5 rps)

Every workload (13 ISL/OSL splits, S = 2048) and every config (4 colocated, 1P/3D, 2P/2D, 3P/1D)
is run at the same arrival rate, **5 rps**, and its p90 TTFT and p90 TPOT are plotted
(`latency_fixed_5rps.png`).

Rule, per (config, workload), using the run at 5 rps itself (no interpolation):

- **omitted**: misses the experiment's original SLO (TTFT SLO, TPOT 97.2 ms) at 5 rps. At 97.2 ms
  essentially every failure is TTFT, i.e. requests queue up: the config is overloaded at this rate.
- **filled**: meets the strict 26 ms TPOT SLO (same TTFT SLO).
- **hollow**: meets 97.2 ms but not 26 ms: stable, but TPOT too high.

"Meets" = at least 90% of planned requests meet both TTFT and TPOT (the goodput rule).
Lines join each workload's Pareto front among the filled points.

Runs: `stage.py fixed_rate` (one run per cell at the cell's usual run length, 60–300 s, seed 1234).
Cells whose 97.2 ms goodput is below 0.9 × 5 rps were not run (they would be omitted anyway);
the borderline cells between 0.9× and 1× were run. Which cells ran is recorded in
`plans/fixed_rate_cells.json`. These runs are excluded from the goodput tables (like smoke runs),
so goodput.csv and the other figures are unchanged.

Why 5 rps: it's below the colocated goodput at every workload (lowest 5.44 rps at ISL 576, 26 ms),
leaving colocated at least ~10% headroom, and few split cells sit right at their capacity at this rate.

Files: `fixed_rate.csv` (one row per cell: status, attainments at both SLOs, p50/p90 TTFT/TPOT),
`latency_fixed_5rps.png/.pdf`. Rebuild with `.venv/bin/python experiments/02-workload-split/fixed_rate.py`.

## Result (42 runs, 2026-11-03 23:02 – 11-04 00:16 UTC)

37 filled, 3 hollow, 12 omitted (10 not run, 2 run and overloaded).

| config | meets 26 ms | 97.2 ms only (hollow) | omitted (overloaded) |
|---|---|---|---|
| 4 colocated | all 13 | – | – |
| 1P / 3D | ISL 576–1888 | – | 320 (run: 50% attainment, early-stopped), 1920–2016 |
| 2P / 2D | ISL 1280–2016 | 1136 (TPOT p90 26.4 ms) | 320–896 (896 run: 61%, p90 TTFT 2.8 s) |
| 3P / 1D | ISL 1728–2016 | 1568, 1648 (TPOT p90 34 / 28 ms) | 320–1280 |

Borderline: 1P/3D at ISL 1728, 1840, 1888 pass at exactly 90.0% attainment. All three runs fail the
same 30 of 300 requests (the arrival trace is the same seed at every ISL, so the same bursts), and TTFT
does not grow over the run, so they are stable, but on the pass line: a different arrival seed could flip them.
