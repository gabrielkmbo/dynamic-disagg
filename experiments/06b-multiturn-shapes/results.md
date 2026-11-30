# Experiment 6b: multi-turn shapes matched to workloads A, B and C

Spec: `workload-experiments.md`, "Experiment 6b" (on top of "Experiment 6"). Handoff: `HANDOFF-6b.md`. Log: `PROGRESS.md`.
Same setup as experiment 6 (Qwen3-8B on 4 A100s, `flash2`, 64 slots, 4 NCCL channels, policies R / BF / PK, store
budget rule, TTFT SLO `slo.slos(history)`, TPOT 26 ms, scoring window [30 s, 240 s]). Three conversation shapes, each
holding exactly one request of workload A, B or C (final context 2048):

| Shape | First prompt / user message / output per turn | Prompt lengths | BF / PK prefill on turns 2–4 |
|---|---|---|---|
| `mtA` | 384 / 64 / 368 | 384, 816, 1248, 1680 | 65 / 432 |
| `mtB` | 1536 / 64 / 80 | 1536, 1680, 1824, 1968 | 65 / 144 |
| `mtC` | 1792 / 64 / 16 | 1792, 1872, 1952, 2032 | 65 / 80 |

Each series is one launch: a ladder from 1.0 × center in 0.2 × steps until bracketed, then two bisections (resolution
0.05 × center, rates to 2 significant figures).

**Result.** Keeping KV between turns pays off wherever prefill limits the layout. It does nothing where decode does.
Which policy wins depends on the shape:
- **`mtA`** (decode-heavy): BF beats PK only on 1P3D (5.3 vs 4.8 conv/s), where PK's 432-token recompute loads the
  single P GPU. On 2P2D and 3P1D all three policies tie (decode-bound).
- **`mtB`** (middle): 2P2D is best (BF 9.6, PK 9.2, R 3.4). BF and PK are within one step of each other on every layout.
- **`mtC`** (prefill-heavy): 3P1D is best, and PK beats BF there (12.0 vs 11.0). That's because BF's returns all land
  on the single decode GPU, whose small memory budget makes it skip about 2.5% of them. BF ≈ PK elsewhere. R pays
  about 4× the prefill, and BF/PK reach 2.4–3.3× R's goodput.
- **Against single-turn:** on split layouts, BF and PK reach 0.60–1.03× of experiment 4's single-turn goodput at the
  same ISL (median about 0.78). Colocated local cache reaches 0.80× on `mtA` but only 0.47× / 0.38× on `mtB` / `mtC`,
  where its 3–4 GB store evicts heavily.

![goodput vs shape](figures/goodput_vs_shape.png)

The x axis is each shape's input share: unique input tokens over all unique tokens of a conversation (mtA 28%,
mtB 84%, mtC 97%). Lines join only `mtA`–`mtC`, which share a final context of 2048 and 64-token user messages. The
hollow markers are `orig`, experiment 6's 640/128/192 conversation refined here (input share 57%). It isn't on that
family. Its conversations are also shorter (1792 final context, so less work each), which is part of why it often sits
above the lines.

**GPU time:** about 10.7 h in total: gates 0.2 h, the three shapes 9.05 h (153 runs), `orig` 1.45 h (22 runs).

## Goodput per shape (conversations/s)

Each cell is the highest passing rate (≥ 90% of scored turns meet both SLOs), with the linearly interpolated 90%
crossing in parentheses. Colocated has two series: R, and local cache (run as BF), which fills both the BF and PK
columns. All values are in `figures/goodput.csv`.

### mtA

| Layout | R | BF | PK |
|---|---:|---:|---:|
| Coloc | 3.4 (3.42) | 5.3 (5.30) local | 5.3 (5.30) local |
| 1P3D | 2 (2.02) | 5.3 (5.36) | 4.8 (4.81) |
| 2P2D | 3.6 (3.60) | 3.5 (3.53) | 3.6 (3.61) |
| 3P1D | 1.8 (1.80) | 1.7 (1.71) | 1.8 (1.80) |

### mtB

| Layout | R | BF | PK |
|---|---:|---:|---:|
| Coloc | 2.7 (2.72) | 4.5 (4.64) local | 4.5 (4.64) local |
| 1P3D | 1.4 (1.40) | 4.4 (4.47) | 4.5 (4.51) |
| 2P2D | 3.4 (3.41) | 9.6 (9.61) | 9.2 (9.24) |
| 3P1D | 5.4 (5.42) | 5.2 (5.21) | 5.2 (5.27) |

### mtC

| Layout | R | BF | PK |
|---|---:|---:|---:|
| Coloc | 1.6 (1.61) | 4 (4.01) local | 4 (4.01) local |
| 1P3D | 1.2 (1.21) | 3.9 (3.90) | 3.8 (3.81) |
| 2P2D | 3.2 (3.21) | 8.2 (8.22) | 8.2 (8.21) |
| 3P1D | 4.9 (4.95) | 11 (11.12) | 12 (12.79) |

Per-shape figures: `figures/<shape>/goodput_grid.png`, `attainment_vs_rate.png`, `kv_memory.png`, `kv_traffic.png`.

| `mtA` | `mtB` | `mtC` |
|---|---|---|
| ![](figures/mtA/goodput_grid.png) | ![](figures/mtB/goodput_grid.png) | ![](figures/mtC/goodput_grid.png) |
| ![](figures/mtA/attainment_vs_rate.png) | ![](figures/mtB/attainment_vs_rate.png) | ![](figures/mtC/attainment_vs_rate.png) |
| ![](figures/mtA/kv_memory.png) | ![](figures/mtB/kv_memory.png) | ![](figures/mtC/kv_memory.png) |
| ![](figures/mtA/kv_traffic.png) | ![](figures/mtB/kv_traffic.png) | ![](figures/mtC/kv_traffic.png) |

## Memory, traffic and store statistics (at each series' highest passing rate)

Peak KV is the largest sampled total (decode-active + stored + in-flight) on any rank of that role; colocated GPUs
include their decode slots. P store budgets are 21.0–21.9 GB, colocated 3.4 GB, D (accounting only) about 2–4 GB.
A BF miss is a late return (the next turn arrived before its KV was back) or a return D skipped for lack of budget;
a colocated or PK miss is an eviction.

| Shape | Series | Rate | Attainment | All 4 pass | Turns/s | Peak KV P / GPU (GB) | Peak KV D (GB) | P→D GB/turn | D→P GB/turn | Hits / misses | Evictions | Late returns |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mtA | Coloc R | 3.4 | 93.6% | 77.5% | 11.4 | 7.9 | — | 0.000 | 0.000 | — | 0 | 0 |
| mtA | Coloc local | 5.3 | 90.5% | 67.0% | 17.8 | 13.0 | — | 0.000 | 0.000 | 3670 / 146 | 146 | 0 |
| mtA | 1P3D R | 2.0 | 90.8% | 66.9% | 6.8 | 0.2 | 4.3 | 0.152 | 0.000 | — | 0 | 0 |
| mtA | 1P3D BF | 5.3 | 98.8% | 95.1% | 17.9 | 11.8 | 13.0 | 0.152 | 0.131 | 3811 / 5 | 0 | 5 |
| mtA | 1P3D PK | 4.8 | 92.3% | 71.2% | 16.3 | 21.0 | 11.6 | 0.152 | 0.000 | 3375 / 81 | 81 | 0 |
| mtA | 2P2D R | 3.6 | 91.0% | 71.4% | 12.0 | 2.2 | 13.2 | 0.152 | 0.000 | — | 0 | 0 |
| mtA | 2P2D BF | 3.5 | 97.0% | 89.0% | 11.5 | 5.1 | 13.0 | 0.152 | 0.131 | 2518 / 2 | 0 | 2 |
| mtA | 2P2D PK | 3.6 | 92.7% | 77.6% | 12.0 | 10.6 | 13.0 | 0.152 | 0.000 | 2592 / 0 | 0 | 0 |
| mtA | 3P1D R | 1.8 | 91.9% | 73.9% | 6.1 | 1.1 | 12.7 | 0.152 | 0.000 | — | 0 | 0 |
| mtA | 3P1D BF | 1.7 | 99.9% | 99.4% | 5.7 | 2.7 | 12.6 | 0.152 | 0.131 | 1224 / 0 | 0 | 0 |
| mtA | 3P1D PK | 1.8 | 91.9% | 74.8% | 6.1 | 4.0 | 12.7 | 0.152 | 0.000 | 1296 / 0 | 0 | 0 |
| mtB | Coloc R | 2.7 | 92.1% | 73.4% | 9.8 | 3.7 | — | 0.000 | 0.000 | — | 0 | 0 |
| mtB | Coloc local | 4.5 | 95.9% | 85.9% | 16.2 | 6.4 | — | 0.000 | 0.000 | 2572 / 668 | 668 | 0 |
| mtB | 1P3D R | 1.4 | 90.4% | 67.6% | 5.0 | 0.3 | 1.1 | 0.258 | 0.000 | — | 0 | 0 |
| mtB | 1P3D BF | 4.4 | 94.9% | 82.9% | 15.6 | 15.3 | 3.3 | 0.258 | 0.195 | 3160 / 8 | 0 | 8 |
| mtB | 1P3D PK | 4.5 | 90.5% | 73.1% | 16.2 | 20.3 | 3.1 | 0.258 | 0.000 | 3239 / 1 | 1 | 0 |
| mtB | 2P2D R | 3.4 | 92.0% | 74.5% | 12.4 | 0.3 | 3.0 | 0.258 | 0.000 | — | 0 | 0 |
| mtB | 2P2D BF | 9.6 | 90.9% | 71.1% | 34.1 | 15.9 | 13.2 | 0.258 | 0.195 | 6902 / 10 | 0 | 10 |
| mtB | 2P2D PK | 9.2 | 96.0% | 86.0% | 32.1 | 21.0 | 11.7 | 0.258 | 0.000 | 6623 / 1 | 1 | 0 |
| mtB | 3P1D R | 5.4 | 92.6% | 74.6% | 18.9 | 0.3 | 13.4 | 0.258 | 0.000 | — | 0 | 0 |
| mtB | 3P1D BF | 5.2 | 91.6% | 74.3% | 18.7 | 7.3 | 17.3 | 0.258 | 0.194 | 3727 / 17 | 0 | 16 |
| mtB | 3P1D PK | 5.2 | 97.2% | 89.4% | 18.7 | 9.4 | 17.2 | 0.258 | 0.000 | 3744 / 0 | 0 | 0 |
| mtC | Coloc R | 1.6 | 90.8% | 67.2% | 6.1 | 1.4 | — | 0.000 | 0.000 | — | 0 | 0 |
| mtC | Coloc local | 4.0 | 90.9% | 69.7% | 14.7 | 4.0 | — | 0.000 | 0.000 | 2437 / 443 | 443 | 0 |
| mtC | 1P3D R | 1.2 | 91.0% | 71.6% | 4.7 | 0.3 | 0.3 | 0.282 | 0.000 | — | 0 | 0 |
| mtC | 1P3D BF | 3.9 | 90.6% | 73.8% | 14.2 | 15.3 | 1.2 | 0.282 | 0.209 | 2804 / 4 | 0 | 4 |
| mtC | 1P3D PK | 3.8 | 92.8% | 78.7% | 13.5 | 15.4 | 0.9 | 0.282 | 0.000 | 2736 / 0 | 0 | 0 |
| mtC | 2P2D R | 3.2 | 91.5% | 73.5% | 11.7 | 0.3 | 0.6 | 0.282 | 0.000 | — | 0 | 0 |
| mtC | 2P2D BF | 8.2 | 91.7% | 76.5% | 29.8 | 15.9 | 2.9 | 0.282 | 0.209 | 5891 / 13 | 0 | 13 |
| mtC | 2P2D PK | 8.2 | 90.6% | 74.3% | 29.8 | 16.6 | 3.2 | 0.282 | 0.000 | 5904 / 0 | 0 | 0 |
| mtC | 3P1D R | 4.9 | 95.1% | 83.1% | 18.0 | 0.3 | 2.0 | 0.282 | 0.000 | — | 0 | 0 |
| mtC | 3P1D BF | 11.0 | 97.3% | 90.1% | 39.4 | 12.3 | 8.1 | 0.282 | 0.203 | 7685 / 235 | 0 | 34 |
| mtC | 3P1D PK | 12.0 | 98.2% | 93.3% | 43.4 | 15.0 | 8.0 | 0.282 | 0.000 | 8640 / 0 | 0 | 0 |


- **Bytes per turn:** forward traffic is about 0.15 / 0.26 / 0.28 GB per turn on `mtA` / `mtB` / `mtC`. BF adds 0.13 /
  0.19–0.20 / 0.20–0.21 GB on the way back, 74–86% more in total.
- **PK costs P memory:** on 1P3D `mtA` its single P GPU peaks at 21.0 GB, at its budget (81 evictions at 4.8 conv/s).
  On 2P2D `mtB` it reaches 21.0 GB against BF's 15.9.
- **Colocated stores evict:** 146 / 668 / 443 evictions at the passing rate on `mtA` / `mtB` / `mtC`, a 4–21% miss
  rate. This is the real cost of colocation that experiment 6 already showed, and it grows with the history length.
- **BF on 3P1D `mtC`** at 11.0 conv/s: 235 misses, of which 34 are late returns and 201 are returns the single D GPU
  skipped because it couldn't reserve memory (budget 2.06 GB, peak reserved 2.54 GB because forward receives are
  forced). This is what holds BF below PK on that layout, and it's the same pressure that caused the one crash (see
  Decisions).

## Single-turn comparison with experiment 4

Under BF and PK, a conversation does about the work of one single-turn request of the matching workload. The ratio is
multi-turn goodput (conv/s) over experiment 4's goodput (req/s) at the same ISL and layout, both at TPOT 26 ms.

| Shape (ISL) | Layout | Policy | Multi-turn goodput (conv/s) | Crossing | Exp. 4 single-turn (req/s) | Ratio |
|---|---|---|---:|---:|---:|---:|
| mtA (576) | Coloc | local | 5.3 | 5.302 | 6.64 | 0.798 |
| mtA (576) | 1P3D | BF | 5.3 | 5.358 | 5.59 | 0.948 |
| mtA (576) | 1P3D | PK | 4.8 | 4.808 | 5.59 | 0.859 |
| mtA (576) | 2P2D | BF | 3.5 | 3.529 | 3.84 | 0.911 |
| mtA (576) | 2P2D | PK | 3.6 | 3.614 | 3.84 | 0.938 |
| mtA (576) | 3P1D | BF | 1.7 | 1.713 | 1.74 | 0.977 |
| mtA (576) | 3P1D | PK | 1.8 | 1.802 | 1.74 | 1.034 |
| mtB (1728) | Coloc | local | 4.5 | 4.637 | 9.5 | 0.474 |
| mtB (1728) | 1P3D | BF | 4.4 | 4.473 | 5.91 | 0.745 |
| mtB (1728) | 1P3D | PK | 4.5 | 4.506 | 5.91 | 0.761 |
| mtB (1728) | 2P2D | BF | 9.6 | 9.606 | 12.23 | 0.785 |
| mtB (1728) | 2P2D | PK | 9.2 | 9.245 | 12.23 | 0.752 |
| mtB (1728) | 3P1D | BF | 5.2 | 5.214 | 5.76 | 0.903 |
| mtB (1728) | 3P1D | PK | 5.2 | 5.268 | 5.76 | 0.903 |
| mtC (1984) | Coloc | local | 4.0 | 4.01 | 10.68 | 0.375 |
| mtC (1984) | 1P3D | BF | 3.9 | 3.902 | 5.12 | 0.762 |
| mtC (1984) | 1P3D | PK | 3.8 | 3.815 | 5.12 | 0.742 |
| mtC (1984) | 2P2D | BF | 8.2 | 8.216 | 12.11 | 0.677 |
| mtC (1984) | 2P2D | PK | 8.2 | 8.206 | 12.11 | 0.677 |
| mtC (1984) | 3P1D | BF | 11.0 | 11.12 | 18.32 | 0.6 |
| mtC (1984) | 3P1D | PK | 12.0 | 12.792 | 18.32 | 0.655 |

- **Decode-bound cells, with KV kept, come close to single-turn.** On `mtA`, every split layout reaches 0.86–1.03×.
  The extra cost of multi-turn there is small: the think time between turns and a 65–432-token delta prefill per turn.
- **The gap widens with prefill weight:** 0.75–0.90× on `mtB`, 0.60–0.76× on `mtC`. Every turn still has a TTFT SLO
  set by its whole history, even though only the delta is prefilled. It also queues behind other conversations'
  first-turn prefills of 1536–1792 tokens, which single-turn workloads spread evenly.
- **Colocated** falls furthest behind (0.47× / 0.38× on `mtB` / `mtC`): its small store misses, and prefill
  interruptions hurt TPOT.

## Which policy wins, per shape

**`mtA`.**
- **1P3D:** the only layout where the policies separate. BF 5.3 (crossing 5.36) beats PK 4.8 (4.81), as designed: PK
  recomputes 432 tokens per turn on the single P GPU, and its store sits at the budget. R reaches 2.0.
- **2P2D and 3P1D:** decode-bound with 1,472 output tokens per conversation, so R, BF and PK all land within one step
  (3.5–3.6 and 1.7–1.8).
- **Colocated:** local cache gives 5.3 against 3.4 for R.

**`mtB`.**
- **2P2D:** best overall, and keeping KV nearly triples goodput (R 3.4, BF 9.6, PK 9.2). BF leads PK by one step
  (crossings 9.61 vs 9.24), the modest gap the design expected.
- **1P3D:** BF and PK tie (4.4 vs 4.5; crossings 4.47 vs 4.51), about 3.2× R.
- **3P1D:** decode-bound, with every policy at 5.2–5.4.
- **Colocated:** local 4.5 vs R 2.7.

**`mtC`.**
- **3P1D:** best, as for single-turn workload C. R 4.9, BF 11.0 (crossing 11.12), PK 12.0 (12.79). PK wins because
  BF's returns all go to the one decode GPU, whose budget is the smallest of any rank, and it skips about 2.5% of them.
- **2P2D:** BF = PK = 8.2, as designed (BF ≈ PK when PK recomputes only 80 tokens).
- **1P3D:** BF 3.9, PK 3.8.
- **R** pays about 4× the prefill. BF/PK reach 2.4× (3P1D), 2.6× (2P2D) and 3.3× (1P3D) of R's goodput, and coloc local
  2.5×.

**Across shapes** (cross-shape figure above):
- **R falls as prompts lengthen,** on every layout.
- **BF and PK follow the layout's single-turn ranking:** 1P3D and coloc fall from `mtA` to `mtC`; 2P2D peaks at `mtB`;
  3P1D rises steeply to `mtC`.
- **BF vs PK** separates only where the per-turn recompute (`mtA`'s 432 tokens) or the return path (3P1D `mtC`) hits the
  bottleneck resource.

## Optional `orig` refinement: experiment 6's shape, bisected

Shape `orig` (640 / 128 / 192) uses experiment 6's conversation exactly. Each series started from experiment 6's round 1
bracket (its last pass and first fail, read from experiment 6's results, which weren't modified) and ran only the two
bisections: 22 runs, 18:14–19:41 UTC. Goodput is in conv/s, with the 90% crossing in parentheses.

| Series | Experiment 6 bracket (pass / fail) | 6b refined (pass / fail) | Crossing |
|---|---|---|---:|
| Coloc R | 3.9 / 5.2 | 3.9 / 4.2 | 4.05 |
| Coloc local | 6.0 / 8.0 | **6.5** / 7.0 | 6.51 |
| 1P3D R | 1.7 / 2.3 | 2.1 / 2.3 | 2.12 |
| 1P3D BF | 4.8 / 6.5 | **6.1** / 6.5 | 6.12 |
| 1P3D PK | 5.5 / 6.8 | 5.5 / 5.8 | 5.52 |
| 2P2D R | 4.6 / 5.8 | 4.9 / 5.2 | 4.97 |
| 2P2D BF | 5.8 / 7.3 | 6.5 / 6.9 | 6.51 |
| 2P2D PK | 5.8 / 7.3 | 6.5 / 6.9 | 6.54 |
| 3P1D R | 2.9 / 3.6 | 3.2 / 3.4 | 3.22 |
| 3P1D BF | 2.9 / 3.6 | 3.2 / 3.4 | 3.21 |
| 3P1D PK | 2.9 / 3.6 | 3.2 / 3.4 | 3.22 |

This settles the two questions experiment 6 left open:
- **1P3D: BF beats PK** (6.1 vs 5.5; crossings 6.12 vs 5.52). Experiment 6's "PK > BF" (5.5 vs 4.8) came from the coarse
  ladder: BF's last coarse rung was 4.8, and the bisection finds it passing up to 6.1. This matches `mtA` (BF > PK on
  1P3D), and the cause is the same, PK's longer recompute on the single P GPU (320 vs 129 tokens here).
- **2P2D: BF = PK** within the resolution (6.5 both; crossings 6.51 vs 6.54).

The refined values are 0–27% above experiment 6's rung values (1P3D BF the most). Per-shape figures are in
`figures/orig/`.

## Gates

- **check_engine `--engine flash2`:** PASS.
- **BF round trip** at `mtA`'s lengths, 2 GPUs, D with 64 slots (paged layout):
  - last turn, prompt 1680 + 368 outputs = **2048 final context**: extracted length 2047 as expected, checksums match,
    prompt region bitwise identical;
  - first turn (384 → 751): the same checks pass, and the BF 65-token delta gives the same first token as a full prefill;
  - decode-written columns against a reference prefill: 19–22% bitwise equal, max |Δ| 4–6. That's expected, because
    decode and prefill kernels differ in bf16.
- **Smoke,** 1P3D BF and PK per shape, 60 s, 6 of 6 ok:
  - headers carry the shape;
  - per-turn prefill lengths match the table (0 mismatches);
  - every turn completed, the last turns at 2048 context;
  - 0 evictions;
  - the only misses are 2 late BF returns (`mtB`, `mtC`).
- **CPU tests** (`test_cpu.py`) pass for all four shapes:
  - the ladder;
  - prefill counts against the design table;
  - controller;
  - 4-process gloo protocol with exact KV round trips.

## Decisions made autonomously

1. **Ladder ceiling 2.0 × center** (setup default). The design gives no upper limit. No series reached it.
2. **Smoke "no store misses"** is read as experiment 6's rule: misses ≤ late returns. A BF turn may arrive before its KV
   is back, which by design is a miss, never a wait. Two smoke runs had one late return each.
3. **`source_sha256` covers only the code that runs** (`system/*`, `transfer.py`, `constants.py`, `run.py`,
   `worker_mt.py`, `controller_mt.py`, `kvstore.py`, `conversations.py`, `ladder.py`, `slo.py`), not the analysis
   scripts, so analysis edits keep one hash. Every ladder run shares one hash; the smoke runs carry the earlier one.
4. **Order:** a requested two-pass reorder (bracket everything first) was cancelled by the user before anything ran
   under it. The code was restored byte for byte, so the hash is unchanged.
5. **Crash, `mtC` 3P1D BF at r14:** D rank 3 hit CUDA OOM in a forward-receive buffer. Per the handoff it was retried
   once with no code change, and the retry completed (early stop at 0.9%). The fallback I had prepared (count a rate that
   crashed twice as a failed rung, with no result file) was never needed. I didn't bound D's forward receives by its
   budget: that would change D's admission under overload and the source hash for one series.
6. **Optional `orig` refinement run:** about 9.1 h had been used at that point, and 2.2 h fitted inside the 14 h cutoff.
   It took 1.45 h.

## Runs

- **33 ladder series:** `mtA` 09:11–12:33, `mtB` 12:33–15:32, `mtC` 15:32–18:14 UTC. That is 9.05 h for 153 runs,
  16–19 min per series.
- **`orig` refinement:** 11 series, 22 runs, 18:14–19:41 UTC (1.45 h).
- **Headers:** all 175 ladder runs share one `source_sha256` (`22dcb689…`), and every one shows `engine=flash2`, `nccl_max_p2p_nchannels=4`, `model_revision=b968826d…`, the shape and
  `shape_tokens`.
- **Raw data** (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/06b-multiturn-shapes/raw/`
  (`ladder/`, `smoke/`, `gates/`, launch logs). One row per run is in `figures/mt6b.csv`.
