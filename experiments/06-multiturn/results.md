# Experiment 6: multi-turn conversations, KV policies R / BF / PK × 4 layouts (INTERIM)

Spec: `workload-experiments.md`, "Experiment 6". Log: `PROGRESS.md`. **Status: round 1 is 10 of 11 series done; 3P1D PK
has 1 of up to 5 rates; round 2 not run.** The session was stopped early on request (see "To resume"). All numbers below
are round 1 only, from `figures/mt.csv`; the grid's step is the 0.6/0.8/1.0/1.2/1.4 × predicted ladder, so each goodput is
the last passing rung, not an interpolated crossing.

## Goodput (conversations/s, highest round 1 rate with ≥ 90% of scored turns meeting both SLOs)

| Layout | R | BF | PK |
|---|---:|---:|---:|
| Colocated | 3.9 | 6.0 (local) | 6.0 (local, same series) |
| 1P3D | 1.7 | 4.8 | 5.5 |
| 2P2D | 4.6 | 5.8 | 5.8 |
| 3P1D | 2.9 | 2.9 | ≥ 2.2 (incomplete) |

First failing rung: coloc R 5.2, local 8.0; 1P3D R 2.3, BF 6.5, PK 6.8; 2P2D R 5.8, BF 7.3, PK 7.3; 3P1D R 3.6, BF 3.6.

**Reading (preliminary).** Keeping KV between turns (BF/PK) helps wherever prefill is the bottleneck. The largest gain is
on 1P3D, where the single P GPU goes from 1.7 (R) to 4.8 (BF) and 5.5 (PK) conv/s. Colocated local cache goes from 3.9 to
6.0 conv/s, the best result overall, although its store misses 7% of lookups at 6.0 conv/s (313 evictions; only about
15 conversations of up to 0.23 GB fit in each 3.4 GB store). On 2P2D both caching policies give 5.8 vs 4.6 for R. On 3P1D, with one decode
GPU, caching doesn't help: decode is the limit (R and BF both 2.9). PK beat BF on 1P3D (5.5 vs 4.8). A likely cause, not yet checked against the meters: BF's
return transfers all land on the single P GPU and add a receive step between its prefills. BF and PK tie on 2P2D.

Figures (round 1): `figures/goodput_grid.png`, `figures/attainment_vs_rate.png`, `figures/kv_memory.png`,
`figures/kv_traffic.png`; one row per run: `figures/mt.csv`. The paragraph per layout, memory/traffic table and store
statistics asked for in the spec's step 4 are still to be written once 3P1D PK and any round 2 rates are in.

## Gates (all passed)

- check_engine PASS. Bitwise round trip PASS (transferred KV identical; decode-written KV vs reference prefill 19.6%
  bitwise, max |Δ| 1.75, expected). Delta prefill: 129 tokens on 831/1151/1471 cached = 26.6/26.1/26.2 ms vs full
  68.6/83.2/104.2 ms (0.25–0.39×); 320 tokens 29.0–30.1 ms. Stress (BF 2P2D 11 conv/s, 120 s): 5,280/5,280 turns, no hang.
  Smoke: 11/11 series.
- The stress gate needed three fixes (see deviations).

## Deviations

- **Store budget = free memory after setup, warmup and NCCL setup − the warmup's activation peak − 2 GiB** (user
  decision). "Free − 2 GiB" OOM'd: prefill activations and fragmentation don't fit in 2 GiB. P budgets 21.1–21.9 GB,
  coloc 3.4 GB, D 2.4 GB.
- **One budget covers stored and in-flight KV** on every rank (evict LRU to make room; a P rank waits if even an empty
  store can't fit a buffer; D skips a return extraction if it can't reserve it, counted as `returns_skipped`).
- In-flight entries are removed by identity (`list.remove` compared dicts holding tensors and crashed on out-of-order
  completion).
- Subagent interpretations (PROGRESS.md): coloc R also sticks to one GPU; coloc PK = coloc local, run once; "stop rule from
  exp. 4" = early stop + ladder stop; GPU poll every 30 s (user decision).
- Code lived in worktree `jan/06-multiturn`, merged into `jan/workload-experiments` (7361ddf) after the gates; worktree
  removed.

## To resume

```bash
cd /home/team/jan/dynamic-disagg
export EXP_PY=/home/team/kvplace/.venv/bin/python EXP_TORCHRUN=/home/team/kvplace/.venv/bin/torchrun \
       EXP_OVERLAY=/home/team/jan/overlays/transformers MT_CONTROL_PORT=29610 MT_MASTER_PORT=29620 EXP_GPU_POLL_S=30
$EXP_PY experiments/06-multiturn/stage.py round1 --dry   # should list only 3p1d_PK r2.9..r5.1 (finished runs are skipped)
$EXP_PY experiments/06-multiturn/stage.py round1         # detached; ~25 min
$EXP_PY experiments/06-multiturn/stage.py round2 --dry   # then round 2 for any unbracketed series
PYTHONPATH=$PWD:/home/team/jan/overlays/plot $EXP_PY experiments/06-multiturn/analyze.py
```

Raw data (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/06-multiturn/raw/` (`round1/`,
`gates/`, `smoke/`, `stress/`, launch logs). GPU time so far ≈ 2.6 h (gates ≈ 0.9 h incl. three stress attempts,
round 1 19:14–20:57 UTC).
