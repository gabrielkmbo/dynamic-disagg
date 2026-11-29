# Workloads for follow-up experiments

Three workloads, one per regime of experiment 4's workload-split result
(`experiments/04-workload-split-flash2/tpot26/goodput_abs_causes_logosl_picks.pdf`).

| | ISL | OSL | Rate (req/s) | Duration | Requests | TTFT SLO | Regime | Best layout |
|---|---|---|---|---|---|---|---|---|
| A | 576 | 1472 | 5.0 | 180 s | 900 | 171 ms | decode-heavy, TPOT-bound | coloc |
| B | 1728 | 320 | 8.5 | 60 s | 510 | 443 ms | middle (2P2D peak) | 2P2D |
| C | 1984 | 64 | 11.5 | 60 s | 690 | 509 ms | prefill-heavy, TTFT-bound | 3P1D |

TPOT SLO is 26 ms for all three.

## How the rates were picked

Largest passing rate of the second-best layout at TPOT 26 ms (`tpot26/goodput.csv`), minus a small margin:

| | Best layout (last pass) | Second-best (last pass) | Picked |
|---|---|---|---|
| A | coloc 6.5 | 1P3D 5.5 | 5.0 |
| B | 2P2D 12 | coloc 9.3 | 8.5 |
| C | 3P1D 18 | 2P2D 12 | 11.5 |

In C, coloc passes only up to 10 req/s (87.4% attainment at 11), so use 10 if coloc is needed as a baseline there.

## Trace

- All requests are identical: exactly that ISL, and exactly that OSL (EOS ignored). ISL + OSL = 2048.
- Prompts are random token ids (content does not affect timing).
- Arrivals are Poisson at the given rate, seed 1234, RNG created once:
  ```python
  rng = random.Random(1234)
  t = 0.0
  for _ in range(n):
      t += rng.expovariate(rate)
  ```
- n = ⌈rate × duration⌉.

## Scoring

- TTFT SLO = 3 × the HF-baseline p50 prefill time at that ISL (`experiments/04-workload-split-flash2/slo.py`).
- A request passes only if it meets both the TTFT and the TPOT SLO. Attainment = passing requests / all
  requests, no warmup excluded. A rate passes at ≥ 90% attainment.

## Setup used for experiment 4

Qwen/Qwen3-8B (bf16), 4 GPUs, 64 decode slots, max sequence length 2048, prefill batch 1, no chunked
prefill, `flash2` engine, `NCCL_MAX_P2P_NCHANNELS=4`. 3P1D used longer runs in A (270 s) and B (90 s);
only matters to match its numbers exactly.
