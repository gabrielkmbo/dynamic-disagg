# Experiment 6: multi-turn conversations, KV policies R / BF / PK × 4 layouts

Spec: `workload-experiments.md`, "Experiment 6". Log: `PROGRESS.md`. 4-turn conversations (prompts 640/960/1280/1600,
192 output tokens per turn), Poisson conversation arrivals for 240 s, 3 s mean think time, scored conversations start in
[30 s, 240 s]; Qwen3-8B on 4 A100s, `flash2`, 64 slots, 4 NCCL channels; TTFT SLO `slo.slos(history)`, TPOT 26 ms.

**Result.** Keeping a conversation's KV between turns pays off wherever prefill is the bottleneck, and doesn't matter where
decode is. Colocated local cache has the highest goodput (6.0 conv/s, against 3.9 for colocated R). Among split layouts,
2P2D BF and PK tie at 5.8 (R 4.6), and on 1P3D caching more than triples goodput (R 1.7, BF 4.8, PK 5.5). On 3P1D every
policy reaches 2.9: its single decode GPU is the limit. PK holds more KV on P than BF but sends nothing back; BF
moves 77% more bytes per turn.

## Goodput (conversations/s)

Highest round 1 rate with ≥ 90% of scored turns meeting both SLOs. Round 1 rates are 0.6/0.8/1.0/1.2/1.4 × the
predicted rate. Every series is bracketed, so round 2 added nothing. Each value is the last passing rung, not an
interpolated crossing.

| Layout | R | BF | PK |
|---|---:|---:|---:|
| Colocated | 3.9 | 6.0 (local) | 6.0 (local, the same series) |
| 1P3D | 1.7 | 4.8 | 5.5 |
| 2P2D | 4.6 | 5.8 | 5.8 |
| 3P1D | 2.9 | 2.9 | 2.9 |

First failing rung (attainment): coloc R 5.2 (6.0%), local 8.0 (4.5%); 1P3D R 2.3 (72.8%), BF 6.5 (45.7%), PK 6.8 (15.1%);
2P2D R 5.8 (22.2%), BF 7.3 (19.7%), PK 7.3 (20.1%); 3P1D R 3.6 (3.9%), BF 3.6 (1.5%), PK 3.6 (3.6%).

![goodput grid](figures/goodput_grid.png)

![attainment vs rate](figures/attainment_vs_rate.png)

## At each series' highest passing rate: throughput, memory, traffic, store

| Series | Rate | Attainment | All 4 turns pass | Turns/s | Output tok/s | Peak KV P (GB) | Peak KV D (GB) | P→D GB/turn | D→P GB/turn | Store hits / misses | Evictions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coloc R | 3.9 | 95.7% | 83.7% | 13.6 | 2,603 | 5.8 (per GPU) | — | 0 | 0 | — | — |
| coloc local | 6.0 | 98.4% | 93.7% | 20.7 | 3,981 | 9.1 (per GPU) | — | 0 | 0 | 4,007 / 313 | 313 |
| 1P3D R | 1.7 | 96.6% | 87.6% | 6.0 | 1,158 | 0.2 | 2.1 | 0.165 | 0 | — | — |
| 1P3D BF | 4.8 | 99.5% | 98.1% | 17.3 | 3,320 | 10.8 | 5.9 | 0.165 | 0.127 | 3,447 / 9 | 0 |
| 1P3D PK | 5.5 | 91.8% | 72.5% | 19.2 | 3,688 | 19.1 | 6.2 | 0.165 | 0 | 3,960 / 0 | 0 |
| 2P2D R | 4.6 | 94.4% | 78.7% | 16.2 | 3,112 | 0.2 | 8.6 | 0.165 | 0 | — | — |
| 2P2D BF | 5.8 | 100.0% | 100.0% | 20.2 | 3,881 | 7.2 | 12.0 | 0.165 | 0.127 | 4,168 / 8 | 0 |
| 2P2D PK | 5.8 | 100.0% | 99.9% | 20.2 | 3,881 | 11.3 | 11.9 | 0.165 | 0 | 4,176 / 0 | 0 |
| 3P1D R | 2.9 | 100.0% | 100.0% | 10.2 | 1,968 | 0.4 | 12.1 | 0.165 | 0 | — | — |
| 3P1D BF | 2.9 | 99.9% | 99.7% | 10.3 | 1,968 | 3.2 | 12.4 | 0.165 | 0.127 | 2,086 / 2 | 0 |
| 3P1D PK | 2.9 | 100.0% | 99.8% | 10.3 | 1,969 | 4.2 | 12.1 | 0.165 | 0 | 2,088 / 0 | 0 |

How to read the table:
- **Peak KV** is the largest sampled total (decode-active + stored + in-flight) on any rank of that role, from the
  100 ms samples. On colocated GPUs it includes the decode slots' KV.
- **Store budgets** are 21.1 / 21.5 / 21.9 GB per P rank on 1P3D / 2P2D / 3P1D, and 3.4 GB per colocated GPU.
- **BF misses** at these rates are all late returns: the KV hadn't come back yet when the next turn was prefilled.
  The colocated misses are evictions: about 15 conversations of up to 0.23 GB fit in each 3.4 GB store.

![KV memory](figures/kv_memory.png)

![KV traffic](figures/kv_traffic.png)

## Which policy wins, per layout

**Colocated.** Local cache raises goodput from 3.9 to 6.0 conv/s (+54%), even though the store is small (3.4 GB per GPU)
and misses 7% of lookups at 6.0 conv/s (313 evictions). Every hit replaces a 960–1600-token prefill with a 129-token
delta, which also shortens the prefill interruptions that hurt colocated TPOT. Prefill busy time per GPU falls from
about 70 s to about 49 s per run, even at the higher rate. Of the two policies it is the only one: with no remote side,
BF and PK are the same thing here.

**1P3D.** The single P GPU is the bottleneck, so caching matters most: R 1.7, BF 4.8, PK 5.5 conv/s (2.8× and 3.2×).
- **R** prefills the whole history every turn and fails TTFT at 2.3.
- **PK beats BF by one rung** (5.5 vs 4.8; BF failed at 6.5 with 45.7%). PK prefills 320 tokens instead of 129, but
  BF's return transfers all land on the one P GPU, which has to post a receive for each between its prefills. We didn't
  separate those costs, so read the ordering as indicative at this rung spacing.
- **PK's price is memory:** 19.1 GB peak on P against 10.8 GB for BF, because P keeps a copy while D decodes. At 5.5 that
  is close to its 21.1 GB budget.

**2P2D.** BF and PK tie at 5.8 (R 4.6, +26%). Both fail at the next rung, 7.3, at the same attainment (19.7% and 20.1%).
With two P GPUs, prefill is no longer the dominant limit, so the 129- vs 320-token difference doesn't separate them.
- **BF** costs 77% more link traffic (0.165 + 0.127 GB per turn) but holds less on P (7.2 vs 11.3 GB peak).
- **PK** costs memory and sends nothing back.
- Either works: pick PK where the link is shared, BF where P memory is tight.

**3P1D.** All three policies reach 2.9 and fail at 3.6. The single decode GPU limits goodput: p90 TPOT is 23 ms at 2.9,
and decode saturates above that. Caching only cuts prefill work, about 69 s to 29–33 s of busy time per P GPU, so on this
layout the policy is irrelevant to goodput.

## Store statistics

- **No store pressure** on split layouts at their passing rates: 0 evictions, 0 returns skipped. The BF misses
  (9 / 8 / 2) are late returns, under 0.3% of lookups.
- **Pressure appears above the passing rates:** at 1P3D PK 6.8, 62 evictions and a 3% miss rate. In the stress gate
  (BF 2P2D 11 conv/s), the P stores sat at their 21.5 GB budget with 62% misses.
- **Colocated** stores evict from about 6 conv/s: 313 evictions and a 7% miss rate at 6.0, 15% at 8.0. As the spec
  expected, this is a real limit of colocation (18 GiB per GPU go to the 64 decode slots).

## Prediction vs measurement

`plans/predicted.json` is throughput-only: prefill time at each policy's lengths, and the decode step at batch 64. It is
optimistic for every series: each goodput is at or below its prediction.
- **First fail at the 0.8× rung:** coloc R (predicted 6.4, last pass 3.9), coloc local (10.0 → 6.0), 1P3D R (2.9 → 1.7)
  and 1P3D BF (8.1 → 4.8).
- **First fail at the 1.0× rung:** 1P3D PK (6.8 → 5.5), 2P2D R / BF / PK (5.8 / 7.3 / 7.3 → 4.6 / 5.8 / 5.8) and all of
  3P1D (3.6 → 2.9).
- **What the model leaves out:** TTFT queueing, which matters most with one P GPU; prefill interruptions of the decode
  batch on colocated GPUs; the colocated store's misses; and BF's return receives. Every series still landed inside
  the 0.6–1.4× ladder.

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

## To reproduce or extend

```bash
cd /home/team/jan/dynamic-disagg
export EXP_PY=/home/team/kvplace/.venv/bin/python EXP_TORCHRUN=/home/team/kvplace/.venv/bin/torchrun \
       EXP_OVERLAY=/home/team/jan/overlays/transformers MT_CONTROL_PORT=29610 MT_MASTER_PORT=29620 EXP_GPU_POLL_S=30
$EXP_PY experiments/06-multiturn/stage.py round1 --dry   # lists nothing: every run is done
PYTHONPATH=$PWD:/home/team/jan/overlays/plot $EXP_PY experiments/06-multiturn/analyze.py
```

The session was stopped at the user's request on 2026-11-29 at 20:57 UTC, during 3P1D PK. That launch was ended between
runs: r2.9 was in progress and wrote no file. It was resumed on 2026-11-30 at 02:06 UTC; r2.9 and r3.6 completed, and
the ladder stopped there. Round 2 added nothing.

Raw data (gitignored): `ee339-team-wu-yu-sun:/home/team/jan/dynamic-disagg/experiments/06-multiturn/raw/` (`round1/`,
`gates/`, `smoke/`, `stress/`, launch logs). GPU time ≈ 2.7 h: gates ≈ 0.9 h including three stress attempts, round 1
19:14–20:57 UTC plus 02:06–02:12 UTC.
