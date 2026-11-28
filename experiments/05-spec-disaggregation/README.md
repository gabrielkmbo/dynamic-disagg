# Speculative decoding across A100 and v6e

This experiment starts from the frozen engines, Jan’s committed A/B/C workloads and Andrew’s link model at [`7ffe3a6`](https://github.com/gabrielkmbo/dynamic-disagg/tree/7ffe3a6dfa8fe2170fc15fc80e092e816bca286b).

## Experiment handoff

Start with the [annotated figure gallery](figures.md) or [browse the PNGs and PDFs by topic](figures/). For methods, open the [Gimlet reproduction](guides/gimlet.md), [GPU/TPU verifier experiments](guides/native.md) or [SSD predictor experiments](guides/ssd.md).

Each gallery entry links its graph to the plotted scores, the source runs and a rebuild command. The [scored tables](results/) and [raw runs and archives](runs/) use the same topic names as the figures. [Scripts](scripts/) contains the plotters, scorers, replay tools and hardware runners. Run the commands below from this experiment directory.

```sh
python3 scripts/plot_speedups.py                     # TTFT and TPOT against same-placement greedy
python3 scripts/plot_archived.py gimlet              # Rebuild the six archive-backed paper figures
python3 -m unittest discover -s tests -t .           # CPU regression tests
```

**On four A100s, the cuBLASLt five-token verifier let both SD and SSD beat same-placement greedy on TTFT and TPOT across Jan’s A/B/C prefixes. The original four-token sweep had no repeatable latency win across 24 placements. Four v6e chips also improved TPOT on the 4,096-input, 512-output coding prompt.** In the recording, Gabe owned the frozen compute engines (25:00–29:08), whole versus split drafter placement, speculative depth, the lightweight next-round predictor and its placement (50:00–57:30). Jan supplied the committed workloads. Andrew supplied the cross-machine communication pipeline. The later multirow-verifier tuning is a separate follow-up.

### Measurement coverage

Both Gimlet studies have paper-curve reconstructions and four-chip Qwen adaptations. The placement matrix covers 24 GPU/TPU layouts on each of A/B/C, with ordinary SD, next-round SSD and a same-placement greedy control. Each run uses Jan’s first ten arrivals. Predictor trials on selected placements compare host CPU, A100 and v6e. [Gimlet methods](guides/gimlet.md) · [Predictor placement](guides/ssd.md) · [Measured matrix](results/serving/placement-greedy-speedups.csv)

The separate prefill/decode comparison uses all 900/510/690 requests over direct TCP and SSH. The 16-stream end-to-end repeat covers A. The same-zone and 100 Gb/s scenarios model the link. Mixed-system board power and original Corsair hardware were unavailable. [Full-trace transport comparison](#same-zone-versus-cross-region-tcp-and-ssh) · [16-stream A result](#workload-a-with-16-serving-connections)

### Four-chip serving results

The table holds placement fixed at two target-prefill chips, one whole-drafter chip and one target-verifier chip. Greedy reserves the same chips with drafting disabled. Each cell is **TTFT in seconds / TPOT in ms** for the same nine of ten offered requests within that run. SD uses four draft tokens per round. SSD overlaps a prediction of the next draft with current verification. All 18 groups matched frozen greedy on 10/10 outputs and met Jan’s fixed limits on 1/10. Waiting for the single decode lane dominates TTFT here. [Per-request scores](results/serving/matched-baselines.csv) · [Separate serving-engine baselines](figures/serving/measured-baselines.png)

| Jan workload · input/output · req/s | Accelerator | Frozen greedy | SD | SSD |
|---|---|---:|---:|---:|
| A · 576/1,472 · 5 | 4 A100 | 114.53 / 39.52 | 139.25 / 48.54 | 125.75 / 45.17 |
| A | 4 v6e | 133.95 / 46.14 | 161.93 / 57.35 | 148.07 / 55.27 |
| B · 1,728/320 · 8.5 | 4 A100 | 24.48 / 39.27 | 30.29 / 49.85 | 27.13 / 48.26 |
| B | 4 v6e | 28.52 / 46.05 | 34.67 / 55.82 | 31.30 / 51.47 |
| C · 1,984/64 · 11.5 | 4 A100 | 4.49 / 37.92 | 5.92 / 52.07 | 5.63 / 52.47 |
| C | 4 v6e | 5.19 / 45.31 | 6.56 / 59.67 | 6.21 / 59.78 |

Across all 24 placements, three workloads and both speculative modes, **1,440/1,440** requests matched greedy with the same target-prefill and verifier hardware. **1,068/1,440** also matched the verifier’s standalone greedy output. Moving target prefill between BF16 backends can change the KV values that greedy decoding receives. The measured heatmaps flag the affected placements. [TTFT heatmap](figures/token-audits/measured-placement-ttft.png) · [TPOT heatmap](figures/token-audits/measured-placement-tpot.png) · [Frozen-native comparison](figures/token-audits/measured-full-tpot.png)

### Paper reconstruction and earlier verifier results

- **Gimlet.** March’s reported latency goes from 24.80 s for GPU P/D to 4.94 s for GPU SD and 1.89 s with Corsair drafting near 60k output tokens/s/kW. November’s model gives 60.78 and 136.52 tokens/s/user at depths 8 and 15. We recovered 126 March markers and 448 November interactivity values. On our 16 exact two-chip runs at the article prompt lengths, greedy had the highest rate after first release on both A100 and v6e. At 4,096/512 on A100, K=8 SD released its first verified batch at 330 ms and then delivered 57.4 tokens/s, versus 75.2 for greedy. Our target/drafter are Qwen3-8B/0.6B. On the four-v6e coding comparison below, K=8 improved time per token with both drafter placements. The March four-A100 P/D control matched all 13 repeated outputs. Its isolated request took 14.88 s. On the same four A100s, grouped K=5 SD diverged at output index 883 in all 13 repeats. The singleton-projection fallback restored all 13 outputs. Its isolated request took 20.44 s versus 14.89 s for same-placement greedy (0.73×). Both SD policies emitted 4.74 tokens per round. Checking a round took 15.14 ms with grouped projections and 73.39 ms with the exact fallback. Even before drafting, the fallback spent 15.50 ms of verifier compute per emitted token versus 13.82 ms for greedy. TPU board joules were unavailable for a mixed-system power match. [Paper curves and assumptions](guides/gimlet.md#published-operating-points-and-measured-release-times) · [Measured first-token and first-verified releases](figures/gimlet/paper-release.png)
- **Predictor and link.** The verifier-host CPU returned all B/C lookups before verification finished. With the whole drafter on v6e, the remote CPU and v6e each missed 291/895 B deadlines and 111/201 C deadlines. The real system hands off target KV once per request and exchanges proposals and corrections each round. Actual cross-VM proposal calls took about 34–35 ms per round. Combining resolve with the next call on A reduced whole-drafter SSD from 210.92 s / 78.11 ms to 169.36 s / 66.64 ms. Replaying separately measured compute with calibrated link costs predicted both joint latencies within 20% in 40/40 A, 37/40 B and 38/40 C mixed configurations. The 100 Gb/s RoCE scenario is simulated. [CPU/GPU/TPU predictor trials](guides/ssd.md) · [Physical KV transfers](results/communication/serving-handoffs.csv) · [Control-call measurements](results/communication/coalesced-results.csv) · [Simulation against the real link](figures/communication/replay-validation.png)
- **Verifier tuning.** The first exact block verifier improved TTFT in 3/48 matched comparisons and TPOT in 0/48. A later v6e kernel reduced six-row device time from 75.52 to 69.60 ms. On Jan B with split drafting across four v6e chips, the new kernel increased SD TPOT from 38.52 to 47.40 ms and SSD TPOT from 35.93 to 44.77 ms. All 50 outputs in that comparison matched frozen greedy. Running each A100 policy in a fresh CUDA process allowed both to complete. The grouped candidate matched all 19,094 tokens on 33 prompts. On isolated A prompts it reduced median TPOT from 13.01 ms for greedy to 11.35 ms. B and C remained slower than greedy. [A100 profiler traces, source and token audit](runs/verification/a100-verifier.zip) [Verifier measurements and code](guides/native.md#grouping-token-rows-on-v6e) · [Depth sweep on A/B/C](figures/verification/depth-sweep.png)

### Greedy speedups by placement

Frozen greedy runs the target alone and releases its highest-scoring token at every step. The drafter slots stay reserved. Twelve placements already had timed controls in the ablation or block-serving archives. The supplemental runs fill the other twelve separately on A, B and C. Greedy has effective draft depth zero in every source. Each comparison uses the same target-prefill assignments, verifier chip, ten prompts, arrival times, decode scheduler and first-token release rule. The two heatmaps use the same joint-90 threshold pair per run. Among threshold pairs covering at least nine offered requests on both metrics, we choose the pair with the smallest worst multiple of Jan’s two SLO limits. The CSV identifies these requests and records Jan’s fixed SLO counts. An asterisk marks a difference from standalone verifier greedy. A double dagger marks an initial win that reversed in both paired repeats. A dash marks a missing timing control. [TTFT speedup](figures/serving/placement-speedup-ttft.png) · [TPOT speedup](figures/serving/placement-speedup-tpot.png) · [Ratios, thresholds and token matches](results/serving/placement-greedy-speedups.csv) · [New frozen runs and hardware receipts](runs/serving/placement-greedy.zip)

All 36 missing controls are now measured, giving 24 four-chip placements per workload. Every one of the 1,440 speculative outputs matched greedy on its own placement. Of these, 1,068 also matched standalone greedy on the verifier hardware. Each comparison’s balanced thresholds covered the same nine request IDs in both arms.

| Jan workload | Measured SD/SSD comparisons | TTFT wins | TPOT wins | Highest TTFT speedup | Highest TPOT speedup |
|---|---:|---:|---:|---:|---:|
| A · 576 in / 1,472 out | 48 | 0 | 0 | 0.921× | 0.879× |
| B · 1,728 in / 320 out | 48 | 1 | 0 | 1.011× | 0.935× |
| C · 1,984 in / 64 out | 48 | 0 | 0 | 0.982× | 0.952× |

The highest ratios are reported separately for each metric. The only TTFT win came from B with split-drafter SSD, TPU target prefill and the other three roles on A100 (T/G/G/G). TTFT fell from 74.46 to 73.67 s while TPOT rose from 44.29 to 47.38 ms. Both arms passed Jan’s fixed SLO on 0/10 requests. Across all workloads, speculation tied greedy’s fixed-SLO pass count in 107 comparisons and passed fewer requests in 37. The 1.1% TTFT win reversed in both paired repeats. Greedy → SSD gave 70.78 → 73.34 s TTFT (0.965×) and 42.88 → 47.22 ms TPOT (0.908×). With SSD first, TTFT was 73.20 s for SSD versus 70.72 s for greedy (0.966×), and TPOT was 47.02 versus 42.80 ms (0.910×). All 40 repeat outputs matched same-placement greedy. No K=4 placement produced a repeatable measured latency win on these ten-request traces.

For Jan’s ten-request traces, frozen greedy is the observed choice over K=4 SD or SSD on the same placement. On four A100s with one active decode worker, two target-prefill replicas gave earlier first tokens on A, B and C. With one prefill replica, less decode waiting fell inside the measured TPOT interval. Each pair below is TTFT in seconds / TPOT in milliseconds at 90% joint attainment.

| Frozen greedy | Two target-prefill replicas | One target-prefill replica | Jan fixed SLO passes, two / one |
|---|---:|---:|---:|
| A · long output | 114.53 / 39.52 | 133.62 / 26.26 | 1/10 / 1/10 |
| B · middle split | 24.48 / 39.27 | 28.74 / 26.12 | 1/10 / 1/10 |
| C · short output | 4.49 / 37.92 | 5.34 / 24.65 | 1/10 / 2/10 |

All four chips stayed reserved, with the drafter slots idle in greedy mode. These results use the frozen batch-one scheduler. On the isolated 4K coding prompt below, four-v6e K=8 SD instead improves inter-token latency. [Per-placement results](results/serving/placement-greedy-speedups.csv)

### Four-A100 cuBLASLt results on Jan’s workloads

The target checked up to five proposals together using fixed cuBLASLt plans for QKV and MLP gate/up. Two A100s served target prefill, one held the whole drafter, and one verified. Each latency pair gives TTFT in seconds / TPOT in milliseconds met jointly by nine of ten offered requests. Fixed-SLO counts use Jan’s original thresholds. All **160/160** streams across the fresh greedy controls, sequential verification, cuBLASLt SD/SSD and the additional B control matched frozen greedy.

| Workload | Frozen greedy | cuBLASLt SD | cuBLASLt SSD | Fixed-SLO passes, greedy / SD / SSD |
|---|---:|---:|---:|---:|
| A · 576 in / 1,472 out | 114.71 / 39.57 | 50.67 / 19.64 | 39.05 / 16.83 | 1 / 3 / 3 of 10 |
| B · 1,728 in / 320 out | 24.55 / 39.37 | 11.54 / 23.65 | 8.78 / 22.39 | 1 / 3 / 3 of 10 |
| C · 1,984 in / 64 out | 4.51 / 38.03 | 2.46 / 33.69 | 2.21 / 33.86 | 1 / 4 / 4 of 10 |

SSD delivered the lowest first-token latency on all three traces and the lowest time per output token on A and B. On C, ordinary SD had slightly lower TPOT than SSD. These comparisons used one guarded four-A100 allocation and one ten-request prefix per workload. Each arm includes its real queueing, KV handoff, proposal and verification costs. [Speedup heatmap](figures/serving/jan-lt-greedy.png) · [Kernel details](guides/native.md#grouping-qkv-and-mlp-gateup-on-a100) · [Raw traces, matched controls and full token audits](runs/verification/a100-verifier.zip)

### Five-token verifier results across A100 and v6e placements

This placement sweep used the earlier grouped A100 policy, which kept QKV and gate/up on single-row streams, and the v6e policy, which grouped the vocabulary projection. Each comparison uses ten matched arrivals and the same four-chip placement for greedy, sequential verification and the grouped candidate. A win is a lower latency threshold at 90% joint attainment. The two win counts in each column compare the candidate with sequential verification and with greedy, respectively.

| Jan trace | Exact comparisons | TTFT wins vs sequential / greedy | TPOT wins vs sequential / greedy | More fixed-SLO passes than greedy |
|---|---:|---:|---:|---:|
| A | 18/18 | 10 / 4 | 5 / 0 | 5 |
| B | 16/16 | 6 / 1 | 0 / 0 | 0 |
| C | 16/16 | 4 / 0 | 0 / 0 | 0 |

On four A100s, the original B run with whole-drafter SSD had a TTFT speedup of 1.052× over greedy. Run first in a fresh allocation, SSD also beat greedy on TTFT (1.054×). The corresponding TPOT ratios were 0.753× and 0.754×. [Speedup over frozen greedy](figures/verification/jan-verifier-vs-greedy.png) · [Speedup over sequential verification](figures/verification/jan-verifier-comparison.png) · [Thresholds and Jan’s fixed SLO counts](results/verification/jan-verifier-comparison.csv) · [Raw repeat clocks and token IDs](runs/verification/a100-verifier.zip)

### Four v6e chips on the November coding shape

Each layout reserves four chips. Times below are for one isolated request. The token audit covers that request and a four-request burst of the same prompt. All 30 outputs across the six runs matched the independent frozen greedy tokens. The split layout puts draft prefill and draft decode on separate chips.

| Drafter | Proposed tokens | First token (ms) | First verified batch (ms) | TPOT (ms) | TPOT speedup |
|---|---:|---:|---:|---:|---:|
| Whole-layout greedy | 0 | 155.86 | 155.86 | 16.71 | 1.00× |
| Whole SD | 8 | 156.50 | 218.74 | 8.66 | 1.93× |
| Whole SD | 15 | 156.40 | 246.37 | 10.45 | 1.60× |
| Split-layout greedy | 0 | 155.61 | 155.61 | 16.71 | 1.00× |
| Split SD | 8 | 156.48 | 220.25 | 8.67 | 1.93× |
| Split SD | 15 | 156.36 | 247.98 | 10.44 | 1.60× |

With the whole drafter, K=8 emitted 5.68 tokens per verification round and spent 3.05 ms of verifier compute per emitted token. K=15 emitted 7.30 per round, but drafting rose from 31.36 to 56.66 ms per round. The isolated end-to-end speedup fell from 1.90× to 1.58×. One code prompt establishes this operating point. [Full token streams, stage timings, and placement-matched controls](runs/gimlet/paper-comparison.zip)

### What moving the whole drafter cost on March’s coding prompt

With the cuBLASLt verifier, four-A100 ordinary SD took **7.47 s** for the isolated March prompt versus **14.89 s** for same-placement greedy. Moving the whole drafter to v6e took **18.23 s** versus **14.86 s** for its matched greedy control. All ten SD outputs across both layouts matched, including the four-request bursts. At 205.41 versus 205.69 measured output tokens/kJ, all-A100 SD delivered 148.86 versus 69.87 tokens/s/user for target-only 1P/3D (2.13×). [March latency, energy and proposal costs](guides/gimlet.md#march-k5-with-the-cublaslt-verifier)

With the earlier singleton-projection verifier on A100 at K=5, exact all-A100 SD took 20.44 s for one request. Moving the whole drafter to v6e took 30.60 s. The verifier spent 15.50 and 15.58 ms per emitted token respectively. With the drafter on v6e, the 217 proposal calls incurred a median 33.53 ms beyond the remote worker’s compute, adding 7.11 ms per emitted token across the isolated request. Target KV stayed on the GPU host. Its one-time handoff took 10.96 ms. All five offloaded outputs matched the full A100 greedy reference with the singleton-projection fallback. The grouped version diverged at output index 883 in all five. [Measured per-token costs](figures/gimlet/paper-token-costs.png) · [Full requests and per-call timings](runs/gimlet/paper-comparison.zip)

At matched four-A100 efficiency, target-only P/D delivered 71.52 tokens/s/user and exact K=5 SD delivered 51.64. Their measured efficiencies were 111.96 and 111.92 output tokens/kJ, with overlapping counter-sampling bounds. On November’s shorter coding shape, whole-drafter K=8 SD on four A100s took 24.07 ms/token with the exact fallback versus 13.49 ms for greedy. On four v6e chips the corresponding pair was 8.66 versus 16.71 ms. [Power-matched four-chip comparison](guides/gimlet.md#four-a100-comparison-at-matched-measured-efficiency) · [Loaded K=5 verifier comparisons](figures/verification/jan-verifier-comparison.png)

The [paper comparison archive](runs/gimlet/paper-comparison.zip) contains the per-case receipts, attempt table, and as-run sources. The paper-size runner is pinned at `3b38397`.

<a id="measured-four-tpu-placements"></a>

## Measured four-chip serving

We replay the first ten Poisson arrivals of Jan’s committed A, B and C traces (seed 1234) with ordinary speculative decoding (SD) and next-round speculative decoding (SSD). In the together layout, two target-prefill replicas alternate requests and the draft chip handles both prefill and decode. The split layout gives target prefill, draft prefill, draft decode and verification one chip each.

All 240 homogeneous executions (30 distinct prompts, 148,480 generated tokens) matched the frozen greedy output for their verifier hardware. Every run met both fixed SLOs on one of ten requests. A single pinned decode lane queues requests at these arrival rates. With ten arrivals, one request changes measured attainment by ten percentage points.

All 890,880 generated token IDs across 1,440 requests matched greedy decoding with the same prefill and verifier placement, and 1,068/1,440 requests and 72/144 complete ten-request groups also matched the verifier’s standalone frozen greedy output.

We repeated depth-four SD and SSD with their execution order reversed on three selected placements per workload. All 18 ten-request repeats reproduced the frozen tokens and original fixed-SLO counts. The median absolute change in the balanced joint-90 pair was **0.19% for TTFT and 0.21% for TPOT**. The largest change was 4.24% in TPOT on B with a whole v6e drafter and an A100 target. The physical-matrix rows and the `ssd,sd-4-default` repeat rows share the same arrival and prompt IDs. [Measured repeats](results/serving/matched-baselines.csv)

With SSD and a dedicated draft-prefill chip, the following TTFT/TPOT pairs cover the same nine requests. Each pair minimizes the larger latency relative to Jan’s two limits. TTFT is in seconds and TPOT in ms/token.

| Workload | Four A100s | Four v6e | Jan’s fixed SLOs met (A100 / v6e) |
|---|---:|---:|---:|
| A | 145.54 / 31.96 | 176.69 / 38.58 | 1/10 · 1/10 |
| B | 32.50 / 33.55 | 36.22 / 35.20 | 1/10 · 1/10 |
| C | 6.60 / 34.01 | 7.42 / 39.40 | 1/10 · 1/10 |

The complete mixed and homogeneous [TTFT matrix](figures/token-audits/measured-placement-ttft.png) and [TPOT matrix](figures/token-audits/measured-placement-tpot.png) show every timed placement. A dagger marks a full-output difference from the verifier’s standalone frozen greedy reference.

TTFT starts at the scheduled arrival and ends when target prefill returns the first token. TPOT includes the time from that first token through the last token, divided by the remaining output length. Prefill can run ahead by one KV buffer per worker. A single first-come, first-served lane holds the drafter and verifier until that request finishes. KV transfers copy real BF16 data between chips.

With drafting disabled, autoregressive decoding (AR) achieved lower balanced joint-90 TTFT **and** TPOT than both SD and SSD in all 12 homogeneous comparisons (three workloads, two layouts and two hardware types). All 120 AR outputs matched frozen greedy. On A with dedicated draft prefill, four-A100 AR reached 133.62 s / 26.26 ms, versus 145.54 s / 31.96 ms with SSD. Four-v6e AR reached 156.80 s / 30.80 ms, versus 176.69 s / 38.58 ms with SSD. The exact verifier advances one target decode step per emitted token. SSD can overlap work on the drafter, while each committed token still takes a serial target step. [Matched AR, SD and SSD scores](results/serving/matched-baselines.csv)

![Measured joint-90 time to first token on four identical chips](figures/token-audits/measured-ttft.png)

![Measured joint-90 time per output token on four identical chips](figures/token-audits/measured-tpot.png)

Each cell shows one mode and placement. It minimizes the named metric subject to a companion threshold that lets the same nine of ten requests meet both. The two charts can select different pairs. Use the companion threshold in the results table when quoting a pair. These are short-trace results at 5, 8.5 and 11.5 requests/s. The full-trace simulations below use 900, 510 and 690 requests, respectively. [Per-mode results and Jan’s fixed-SLO counts](results/token-audits/measured-serving.csv) · [Joint frontiers](results/token-audits/measured-frontiers.csv.gz) · [Timed requests and output token IDs](runs/token-audits/measured-requests.jsonl.gz)

Run `python3 scripts/physical_serving.py --target "$TARGET" --draft "$DRAFT" --out serving.jsonl` on the four-chip TPU VM with the repository on `PYTHONPATH`. On the four-A100 VM, add `--hardware a100` and use the local pinned checkpoints. The runner selects the frozen greedy controls for the chosen hardware. Use `python3 scripts/plot_measured.py` from this directory to reproduce both figures from the saved requests. The recorded runs used target revision `b968826` and draft revision `c1899de`. [Exact runner used on the TPU](https://github.com/gabrielkmbo/dynamic-disagg/blob/ed31691/experiments/05-spec-disaggregation/physical_serving.py)

### Native P/D and pinned decoding

![Native and pinned four-chip methods across all three workloads](figures/serving/measured-baselines.png)

The native schedulers ran these same ten arrivals with four colocated replicas, 1P/3D, 2P/2D and 3P/1D. With 64 decode slots per A100, 119/120 executions met Jan’s fixed timing limits. All 51 executions that matched frozen batch-one greedy also met those limits. All 69 differing streams had the same first token and shared at least one decode step with another request before or at the first differing token. With one slot per decoder, all 30 selected-placement outputs matched the frozen control, and 12/30 met both fixed SLOs. The v6e native scheduler uses batch-one queues and matched 120/120 frozen outputs. Its fixed SLOs held for 33/120. Each workload reuses ten distinct prompts across placements.

Four colocated A100s ran vLLM 0.30.0 and the frozen Flash2 engine with the same BF16 weights, 64 slots per replica and the same ten timed requests. The latency pair in each column covers at least nine requests by timing. Counts give fixed timing passes and then the subset that also reproduced every frozen greedy token. vLLM timestamps host-streamed tokens. Flash2 timestamps worker token readiness. Both runs exclude HTTP.

| Workload | vLLM TTFT / TPOT (ms) | Frozen TTFT / TPOT (ms) | vLLM timing / exact passes | Frozen timing / exact passes |
|---|---:|---:|---:|---:|
| A | 72.69 / 13.52 | 56.67 / 13.59 | 10 / 3 | 10 / 3 |
| B | 156.89 / 14.29 | 128.69 / 14.31 | 10 / 4 | 10 / 4 |
| C | 160.37 / 17.13 | 142.28 / 17.55 | 10 / 4 | 10 / 5 |

The four A100s replayed the same prompts in vLLM with one active sequence per replica and retained the same 18 GiB of KV memory per A100. Ten of 30 output streams changed when the cap fell from 64 to one. All 11 previously frozen-exact streams stayed exact, and one additional C stream matched. Of the 18 streams that still differed from frozen greedy, nine were identical at both vLLM caps. Serving one sequence at a time increased waiting times and left most output discrepancies in place.

| Workload | vLLM one active sequence TTFT / TPOT (ms) | Jan timing / exact passes | Frozen matches (1 / 64 sequences) | Identical across vLLM caps |
|---|---:|---:|---:|---:|
| A | 37,165.38 / 13.25 | 4 / 1 | 3 / 3 | 3/10 |
| B | 7,739.65 / 13.31 | 4 / 3 | 4 / 4 | 9/10 |
| C | 1,269.92 / 13.33 | 5 / 3 | 5 / 4 | 8/10 |

The figure selects one jointly attainable TTFT/TPOT pair per mode and workload. Filled dots require nine frozen-matching outputs. Open dots show timing for nine requests in configurations with fewer than nine matches to frozen greedy. The one-slot A100 controls repeat the selected 64-slot placement. The results table contains all placements, the selected rows and both timing-only and token-qualified scores. [Scores and SLO counts](results/serving/measured-baselines.csv) · [Per-request clocks, A100 token IDs and v6e output digests](runs/serving/native-pd-requests.jsonl.gz)

From this directory, run `python3 scripts/plot_baselines.py --export-traces /tmp/jan-prefix` to rebuild the figure and write the three JSONL inputs with their original Poisson arrival offsets. Use one file with the [native A100 runner](../../scripts/run_experiment.py) or [v6e scheduler](../../backends/tpu/replay.py), ten requests and seed 1234. The native A100 runs use Flash2, one prompt per prefill, 2,048 sequence capacity and four NCCL P2P channels. To repeat the colocated vLLM comparison, run `python -m scripts.bench_vllm --trace /tmp/jan-prefix/A.jsonl --n-requests 10 --max-slots 64 --seed 1234 --out vllm-A.jsonl` from the repository root under vLLM 0.30.0. For the one-sequence control, use `--max-slots 1 --kv-cache-slots 64`. Substitute the B or C trace for its corresponding run. [vLLM reference runner](../../scripts/bench_vllm.py)

### Compute and reserved capacity

The per-mode table reports four reserved chip-seconds per wall second, from the first scheduled arrival to the last token. `decode_lane_busy_pct` measures the fraction of that interval spent between decode admission and the last token, including waits for the peer. A reserved prefill worker can sit idle while this lane runs. [Per-mode results](results/token-audits/measured-serving.csv)

The measured tables report completions/s and output tokens/s from the first scheduled arrival through the final token, including the drain after all ten arrivals. Fixed-SLO goodput counts the requests that met both Jan limits per second of that same interval. Timing-only and exact-output goodput are shown separately. For mixed placements, `rps_vs_homogeneous` divides the measured completion rate by that of the same workload, layout and mode on four chips of the verifier’s hardware. Matched ablations additionally hold depth and predictor configuration fixed. The exact ratio requires ten matching outputs in each run. These short-trace rates describe this replay; Jan’s configured rate describes the offered traffic. [Placement throughput and goodput](results/token-audits/measured-serving.csv) · [Matched controls](results/serving/matched-baselines.csv) · [Native scheduler comparisons](results/serving/measured-baselines.csv)

The four `*_linear_tflops` fields estimate useful projection work per measured second. The pinned Qwen3-8B target uses 13.892 GFLOPs per token and its 0.6B drafter uses 0.881 GFLOPs per token across Q/K/V/O and gate/up/down, counting multiply-adds as two FLOPs. Prefill divides actual input-token work by the summed per-worker prefill times. Decode divides emitted target-token work (after the first token) or consumed draft-proposal work by the summed decode intervals. This lower bound excludes attention score/value products, vocabulary projection, rejected lookahead branches and cache management. The SSD n-gram lookup uses integer token comparisons and contributes zero to these neural FLOP counts. [Calculation](scripts/spec_replay.py) · [Serving clocks and scoring](scripts/plot_measured.py)

In the four-A100 A split-draft SSD trace from the original matrix, sampled kernel activity by slot averaged target prefill 0.4% · draft prefill 0.1% · draft decode 20.1% · verify 91.3%. The native four-replica A100 P/D scheduler averaged 98.1–99.0% kernel activity per GPU on the same workload A prefix. The activity archive contains trace windows, per-slot samples and coverage. GPU activity is the sampled fraction of time a kernel ran. TPU duty cycle is time executing HLO programs. Both are distinct from model FLOP utilization. [Hardware samples and per-role means](runs/verification/measured-activity.zip) · [NVIDIA sensor definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [Google TPU monitoring](https://docs.cloud.google.com/tpu/docs/tpu-monitoring-library)

For workload C, the table below integrates sampled power on the two assigned A100 boards over the complete ten-request interval, including idle power. The v6e runtime exposed 12 metrics, with no board-power or energy reading. Total four-chip joules and tokens per joule remain unknown for these mixed runs.

| Split placement | AR (GPU kJ) | SD (GPU kJ) | SSD (GPU kJ) |
|---|---:|---:|---:|
| GTGT | 9.67 | 12.55 | 11.97 |
| TGTG | 10.78 | 11.85 | 11.33 |

On four A100s, the workload C SSD controls produced 640 exact tokens each. The CPU n-gram predictor used 4.50 kJ across the four GPU boards (0.142 output tokens/J). Sharing the target-prefill GPU for prediction used 5.90 kJ (0.109 tokens/J). Each placement ran once. Host power is outside this measurement.

### Matched AR, SD and SSD

With two target/draft pairs on workload A, every one of the 120 outputs across the four placements and three modes matched frozen greedy. Alternating requests across two verification lanes gave four-A100 SSD a balanced nine-request pair of 79.85 s / 16.44 ms. Matched AR on the same two lanes reached 77.32 s / 13.43 ms. Both met Jan’s fixed SLO on 2/10 requests. On four v6e chips, paired AR reached 89.05 s / 15.65 ms and SSD 98.84 s / 19.80 ms. These paired runs are a separate scheduling control. The four-role matrix used a single verification lane and reached at most 1/10 fixed-SLO passes. [Paired controls](results/serving/matched-baselines.csv)

Both serving runners accept `--modes ar sd ssd --depth 4 --light-device cpu`. AR uses the same arrivals, target prefill, KV handoff and pinned verifier as SD and SSD. Each row records the full output and its equality to the verifier host’s frozen greedy reference. Running AR first also compares each later output to greedy decoding with the same prefill hardware, verifier hardware, workload, request ID, seed, revision and token lengths. Use `--placement-ar controls.jsonl` to require these matches in a later run. A remote prefill can change greedy tokens through numerical differences; the two parity fields expose that case.

With drafting disabled, the two layouts produced identical greedy tokens for all 60 combinations of prompt and cross-host prefill direction. Comparing those outputs to greedy with both target stages on the verifier host gives the following full-sequence match counts. They provide independent controls for evaluating speculation after moving prefill. [Greedy timings](results/serving/matched-baselines.csv) · [Request outputs](runs/verification/ablations.jsonl.gz)

| Target prefill → verifier | A (10 requests) | B (10 requests) | C (10 requests) |
|---|---:|---:|---:|
| A100 → v6e | 2 | 5 | 6 |
| v6e → A100 | 2 | 6 | 8 |

In a separate four-chip control, two resident target/drafter pairs served alternating C requests with no target or draft KV handoff. All 60 A100 and v6e outputs matched frozen greedy. On A100 the two pairs completed 2.05, 1.63 and 1.62 requests/s for AR, SD and SSD. On v6e the rates were 1.87, 1.53 and 1.53. Every group met both Jan limits on two of ten requests. [Paired timings, throughput and exact-output counts](results/serving/matched-baselines.csv)

On workload B, a one-token draft gave the lowest balanced joint latency on both four-A100 layouts. Moving the whole drafter to v6e favored eight tokens per proposal. All ten requests reproduced frozen greedy in every arm. Each TTFT (s) / TPOT (ms) pair covers at least nine of the same ten requests.

| Draft depth | Four A100s, whole drafter | Four A100s, split drafter | A100 target, whole v6e drafter |
|---:|---:|---:|---:|
| 1 | **29.51 / 47.15** | **34.45 / 31.24** | 65.26 / 108.19 |
| 2 | 29.69 / 47.73 | 34.66 / 31.68 | 57.67 / 95.66 |
| 4 | 30.29 / 49.85 | 35.66 / 33.31 | 49.87 / 86.97 |
| 5 | 30.65 / 51.16 | 36.23 / 34.48 | 48.37 / 86.29 |
| 8 | 31.57 / 55.20 | 37.68 / 38.17 | **45.38 / 85.81** |
| 15 | 34.48 / 65.01 | 41.99 / 46.37 | 47.52 / 99.81 |

On the four-A100 whole-drafter placement, the longer horizons K=10, 20 and 40 yielded 32.32 / 57.62, 36.71 / 72.91, 45.40 / 102.98 respectively. The best homogeneous and mixed depths each met Jan’s fixed SLO on one of ten requests. The mixed K=1 and K=2 runs met it on zero. [Matched timings, token counts and throughput](results/serving/matched-baselines.csv)

Across A/B/C, each selected SD parent was tested at K = 1, 2, 4, 5, 8 and 15. All 540 executions matched frozen greedy. Each entry gives the best balanced K and the TTFT (s) / TPOT (ms) pair that covered at least nine of ten requests.

| Workload | Four A100s, whole draft | Four A100s, split draft | Selected mixed parent |
|---|---|---|---|
| A | K=1 · 136.64 / 47.05 | K=1 · 159.67 / 31.37 | GTGG split · K=2 · 169.51 / 33.54 |
| B | K=1 · 29.51 / 47.15 | K=1 · 34.45 / 31.24 | GGTG whole · K=8 · 45.38 / 85.81 |
| C | K=1 · 5.64 / 46.81 | K=1 · 6.53 / 29.89 | GGTG whole · K=8 · 10.12 / 108.76 |

The four-A100 A whole-drafter run slowed at each longer horizon (K=10 · 146.66 s / 52.35 ms, K=20 · 162.80 s / 60.53 ms, K=40 · 196.43 s / 77.76 ms). Each arm matched all ten reference outputs and met both fixed SLOs on one request. [Per-run scores](results/serving/matched-baselines.csv)

Repeat `--modes ssd` at the same depth and offer with `--light-device gpu --light-chip I` and `--light-device tpu --light-chip J`. The CPU, CUDA and JAX/XLA implementations predict the same accepted prefix and correction or bonus from committed history and the current proposal. Lookup runs concurrently with verification. Only predictions ready before verification can launch the following draft round. Records count ready, late and busy lookups, executed forecasts and correct forecasts. Choosing an assigned prefill slot shares the four-chip inventory. An unassigned accelerator is recorded as a fifth chip. A mixed placement uses the existing role stream for remote prediction. An auxiliary remote predictor for a homogeneous placement accepts a persistent command ending in `light_predictor.py` via `--light-peer`.

On A, placing the SSD lookup on the coordinator CPU, peer CPU, shared A100 or shared v6e on GTGG produced balanced nine-request pairs spanning 155.49–155.63 s TTFT and 33.88–33.97 ms TPOT. Each device reproduced every frozen token. [Predictor results](guides/ssd.md) · [Matched timings](results/serving/matched-baselines.csv)

Use `light_predictor.py --check --device gpu --chip 0 --capacity 2048 --depth 4` (or `tpu`) to verify physical outcomes before timing. The original four-chip matrix uses its pinned synchronous CPU lookup; for a matched device comparison, rerun the CPU arm with explicit `--light-device cpu`.

For SSD with the neural drafter and verifier on different hosts, run the same mixed placement with `--modes ssd --drafter-rpc separate` and `--modes ssd --drafter-rpc coalesced`. The second arm sends each forecast’s commit or rollback with the next proposal, forecast or eviction for that request. Each row counts the actual drafter role RPCs by method. KV handoffs and light predictor queries use separate operations. Run `python scripts/rpc_results.py` from this directory to regenerate the paired A/B/C table from the ten-request archive. The archive retains each arm's exact request lines, parent SD checksum, allocation verdict and wall-clock bounds. The joint-90 pair requires every output in both arms to equal frozen greedy. An SLO success requires that request to be correct in both arms. The two-request C smoke is a separate check.

On C with a split drafter and four A100s, the CPU predictor reached **6.606 s TTFT / 34.10 ms TPOT** at joint 90%, versus **6.615 s / 33.99 ms** on the shared A100 prefill chip. Both launched 27 forecasts, all correct. With four v6e chips the same comparison was **7.454 s / 39.66 ms** on CPU and **7.461 s / 39.79 ms** on the shared TPU, with 28/28 correct forecasts in both arms. All 40 request outputs matched frozen greedy. Moving the lookup changed each latency by less than 0.4% in these single-trace comparisons. [Per-trial counters and matched controls](results/serving/matched-baselines.csv)

### Full placement matrices

Each [TTFT](figures/token-audits/measured-full-ttft.png) and [TPOT](figures/token-audits/measured-full-tpot.png) matrix has 24 placements per workload. Each cell reports SD and SSD separately. 144 of 144 placement/workload/mode combinations have ten completed requests, and 72 matched the verifier’s independent greedy control on all ten. For a mismatching mode, the cell reports its exact-output count. Darker shading ranks the lowest eligible latency within each workload. Run `python3 scripts/plot_measured.py --full` to regenerate both matrices. [Results and parity by placement](results/token-audits/measured-serving.csv)

This table selects the frozen-exact mode and placement with the smallest worst normalized joint latency. Each listed pair covers at least nine of ten requests. TTFT is in seconds and TPOT in ms/token.

| Workload | Tested placements | Best overall | Best mixed | Highest fixed-SLO count |
|---|---:|---|---|---:|
| A | 24/24 | GGGG together SSD · 125.75 / 45.17 | GTGG split SSD · 155.09 / 33.78 | 1/10 |
| B | 24/24 | GGGG together SSD · 27.13 / 48.26 | GGTG together SSD · 47.05 / 87.19 | 1/10 |
| C | 24/24 | GGGG together SSD · 5.63 / 52.47 | GGTG together SSD · 9.86 / 101.04 | 1/10 |

For the long-output A workload, GTGG puts only draft prefill on v6e and runs both draft decode and target verification on A100. Its mean draft KV handoff took 1.38 s per request, versus 2.01 ms with four A100s. Both decode roles stayed on A100 for the remaining 1,471 output tokens per request. On the shorter-output B and C workloads, moving the whole drafter to v6e gave the best mixed balanced pair.

Splitting draft prefill from draft decode on four A100s gave the lowest frozen-exact TPOT on all three workloads. The companion TTFT below bounds the same nine requests.

| Workload | Mode | Lowest TPOT (ms) | Companion TTFT (s) |
|---|---|---:|---:|
| A | SSD | 29.45 | 165.17 |
| B | SSD | 31.30 | 37.82 |
| C | SD | 33.79 | 6.89 |

The [placement-greedy TTFT matrix](figures/token-audits/measured-placement-ttft.png) and [TPOT matrix](figures/token-audits/measured-placement-tpot.png) score against an independent autoregressive run on the same target-prefill and verifier chips. A dagger marks equality with placement AR and a divergence from the verifier’s standalone greedy output. 144 of 144 measured modes matched all ten placement-greedy streams. Against standalone greedy, the two crossed target directions (A100 prefill → v6e verify, then the reverse) matched A: 2/10 and 2/10 · B: 5/10 and 6/10 · C: 6/10 and 8/10. The same divergence also occurred with drafting disabled. Reproduce with `python3 scripts/plot_measured.py --placement-ar runs/verification/ablations.jsonl.gz`. [Scores and parity counts](results/token-audits/measured-placement-serving.csv) · [Joint threshold pairs](results/token-audits/measured-placement-frontiers.csv.gz)

Across all eight whole-drafter mappings on A, the fastest mixed TTFT with ten frozen-exact outputs came from GGTG SD (215.40 s TTFT / 76.71 ms TPOT). SSD on that mapping reached 219.74 s / 81.51 ms. Under the placement-greedy control, TTGG SSD reached 141.32 s / 47.59 ms. It matched all ten placement-greedy streams and 2/10 standalone frozen streams. The latter mapping moves target prefill to v6e and keeps the drafter and verifier on A100.

### Mixed GPU/TPU serving

The verifier host schedules the trace and writes `--out`. To run a two-A100/two-v6e split-drafter placement, start in this directory on the GPU VM with its repository on `PYTHONPATH`. Set the checkpoint, repository and Python variables below to absolute paths on their respective VMs. `TPU_HOST` is the existing SSH destination.

```sh
python3 scripts/mixed_serving.py --hardware a100 --slots GTGT --layout split-draft \
  --target "$GPU_TARGET" --draft "$GPU_DRAFT" \
  --peer ssh -T "$TPU_HOST" env "PYTHONPATH=$TPU_REPO" "$TPU_PYTHON" \
  "$TPU_REPO/experiments/05-spec-disaggregation/scripts/mixed_serving.py" \
  --hardware v6e --slots GTGT --layout split-draft --stdio \
  --target "$TPU_TARGET" --draft "$TPU_DRAFT" --workloads C --out "$TPU_OUT"
```

Slots in `split-draft` are target prefill, draft prefill, draft decode and verification. In `direct`, slot two serves as a second target-prefill replica. Specify the same placement on both ends. When the verifier is on GPU, place `--out`, `--workloads` and other trace options before `--peer`. Cross-host handoffs carry valid BF16 KV bits and the first token on the SSH stream, with shape, model revision, byte count and SHA-256 checked before device admission. Same-host KV stays on-device. Mixed token parity uses the frozen verifier-hardware output; changing target prefill hardware can change the first token. CPU pipe tests exercise both coordinator directions and the pinned scheduler. Accelerator measurements require an available mixed allocation.

In the split GTGT and TGTG layouts, `--bulk-order export import import export` repeats a measured trace on the same warmed workers. Both KV transfers wait for the same request at the wire. Export sends the small target-KV request first, while import sends the draft-KV payload first. Each row records gate wait, frame and checked-reply times on the coordinator clock, plus both payload sizes and SHA-256 values. All waits count toward serving latency.

On Jan C, both frame orders delivered the same output as greedy on each placement for all 80 requests. Export-first reduced median KV exchange time by 42–43% in both directions against forced import-first. Across the two repetitions per placement, joint-90 TTFT fell 36–38% and TPOT fell 29–31%. Against the original ungated scheduler, export-first improved mean TTFT on GTGT (73.27 to 68.63 s) and increased it on TGTG (61.91 to 65.76 s). The default remains ungated. Each ten-request trace matched verifier-native greedy on 6/10 GTGT or 8/10 TGTG prompts. [Per-trial measurements](results/communication/link-crossover.csv)

Moving the SSD lookup to the peer CPU missed 115 of 205 lookup deadlines on GTGT and 107 of 197 on TGTG in both repetitions. The coordinator CPU met every lookup deadline. Each trial launched the same 27 forecasts. After reversing trial order, remote/local joint-90 TPOT was 170.36/170.38 ms on GTGT and 165.95/165.06 ms on TGTG. All 80 requests matched placement greedy. Run `python3 scripts/crossover_results.py` to verify the original request bytes, output tokens, frame checksums and trial order and regenerate both comparisons. [Raw traces, clocks and allocation receipts](runs/communication/link-crossover.zip)

All three workloads selected direct GGTG among exact SD parents with a remote neural drafter. Combining forecast resolution with the next drafter request removed one RPC per forecast. Every arm matched all ten frozen outputs and met Jan's fixed SLO on one request. Each arm ran once. [Scores and source checksums](results/communication/coalesced-results.csv)

| Workload | Drafter RPCs, separate → combined | Joint-90 TTFT (s) | Joint-90 TPOT (ms) |
|---|---:|---:|---:|
| A | 6,219 → 3,757 | 210.92 → 169.36 | 78.11 → 66.64 |
| B | 1,308 → 962 | 45.14 → 35.90 | 83.57 → 77.78 |
| C | 283 → 256 | 9.89 → 9.00 | 101.16 → 101.36 |

## Exact greedy decoding and four-chip placements

Qwen3-8B verifies a Qwen3-0.6B draft of up to four tokens. On v6e, verification now calls the frozen one-token decode inside a compiled loop and exits at the first rejection. On A100 it advances the serving engine’s Flash2 decode graph. Both retain the target KV for the accepted prefix and emit the target’s correction or bonus token. SSD adds a CPU predictor that can start the next draft on a second chip during verification. A wrong prediction restores the draft KV before retrying.

We reproduced all seven historical v6e first disagreements. On C seed 1239, the five-input block tied token IDs 16 and 17 at 12.875 immediately after prefill. Frozen decode scored 17 at 12.9375. On B seed 1243, even frozen decode picked a different token when given KV from historical block verification. On A100, the historical Hugging Face control and its speculator agreed on token 3460 for C seed 1236 at output index 12. Frozen Flash2 produced 6514. Full-length output is checked against the frozen greedy engine on the verifier’s hardware. [TPU logits and KV controls](runs/token-audits/exact-tpu-diagnosis.jsonl)

Both native modes matched all 30 independent frozen outputs per accelerator (10 seeds per workload). Isolated requests used a single target and, for SD/SSD, a separate draft chip. The final two columns replay those v6e wall times with two target/draft pairs at Jan’s offered rates.

| Jan | Measured A100 TPOT, AR / SD / SSD (ms) | Measured v6e TPOT, AR / SD / SSD (ms) | Four-v6e TTFT, SD → SSD (s) | Fixed SLO passes, SD / SSD |
|---|---:|---:|---:|---:|
| A | 12.97 / 16.35 / 15.53 | 15.43 / 19.53 / 18.92 | 11,076.8 → 10,140.9 | 2/900 · 2/900 |
| B | 13.02 / 17.22 / 17.33 | 17.07 / 19.62 / 19.63 | 1,313.0 → 1,200.3 | 2/510 · 2/510 |
| C | 13.04 / 18.27 / 18.45 | 15.45 / 20.11 / 20.17 | 344.3 → 333.5 | 2/690 · 2/690 |

Each entry in the table comes from the balanced joint-90 point for its configuration. The heatmaps below optimize one coordinate at a time. Early completion of target prefill releases the first token, so a request waiting for the verifier after that point accrues TPOT. The four-chip stage splits reserve one verifier, which queues heavily at Jan’s rates. The continuous-batching frozen service remains the reference for throughput at load.

Across the two frozen engines themselves, full greedy streams agreed on 2/10 A, 6/10 B and 5/10 C prompts. Mixed placements are checked against the verifier’s own frozen engine. A change to target prefill hardware can also change its KV. A transplanted target-prefill result stays conditional until verified on that mapping.

**Reading the matrices.** Rows assign target prefill, draft decode and target verification to A100s or v6e chips. The first column keeps draft prefill and decode together and uses chip four as a second target-prefill replica. The other columns dedicate chip four to draft prefill and move its KV to the drafter once. Target prefill always sends its own KV to verification. Proposals and feedback cross between drafter and verifier each round. Both designs use exactly four accelerator chips. The GPU/TPU/GPU row, read from “Together” to “Split to GPU,” is the closest four-chip adaptation of the two articles. [Gimlet’s whole-drafter study](https://gimletlabs.ai/blog/low-latency-spec-decode-corsair) · [Gimlet’s split-drafter study, Figure 9](https://gimletlabs.ai/blog/draft-model-disaggregation)

The lowest predicted TTFT and TPOT for all three workloads came from SSD with A100 target prefill, A100 draft prefill, v6e draft decode and A100 verification. Its lowest TTFT was 16,246.84 s on A, 2,091.55 s on B and 582.23 s on C. Its lowest TPOT was 28.38, 30.52 and 31.97 ms/token. Only one request per workload met Jan’s original fixed limits. The mixed split used three native token-checked prompts per workload; the whole mixed drafter used ten. Several placements are close enough that this sample cannot establish a hardware advantage.

![Best TTFT by four-chip placement](figures/communication/gimlet-ttft.png)

![Best TPOT by four-chip placement](figures/communication/gimlet-tpot.png)

Each cell selects the lowest named metric anywhere on the depth-four SD and SSD **joint** frontiers at Jan’s fixed rates. Its companion threshold covers the same 90% of offered requests. The TTFT and TPOT heatmaps can select different points or modes. Within each workload, darker shades indicate faster placements. Each distinct displayed latency gets one step along the color gradient, and ties share a shade. Use the printed values to compare the size of timing differences within or across workloads. An asterisk marks a placement that borrows acceptance from a different mapping. All serving cells replay measured worker timings with finite queues, an assumed 674 Gb/s intra-node link and a 100 Gb/s inter-node link with 50 µs one-way startup. The source prompt count is the number of native greedy comparisons, distinct from the 900/510/690 replayed arrivals. [Cell values, companion bounds and modes](results/communication/gimlet-matrix.csv) · [Balanced joint bounds and fixed-SLO counts](results/communication/exact-serving.csv) · [Full frontiers](results/communication/exact-frontiers.csv.gz)

We also ran both whole-drafter and split-drafter SD on four physical A100s and four physical v6es for seeds 1234 and 1235 of each workload. These 24 isolated requests moved the actual BF16 KV. On C the target cache was 279 MiB and the draft cache was 217 MiB. Median target handoff took 3.00 ms on A100 and 7.04 ms on v6e across both layouts. Median draft handoff in the split layout took 3.68 ms and 46.11 ms respectively, including packing and receiver admission. The source and destination can overlap with another prefill. [Physical four-chip records](runs/token-audits/exact-native.jsonl.gz)

The [comparison plot](figures/communication/joint-attainment.png) shows frozen continuous batching alongside corrected batch-one speculative serving. The [figure PDF](figures/communication/joint-attainment.pdf) includes native isolated requests and both placement matrices. From this directory run `python3 scripts/exact_replay.py` to rebuild the serving results and `python3 scripts/plot_joint.py` to regenerate the figures. [Raw native requests and token IDs](runs/token-audits/exact-native.jsonl.gz) · [Native joint bounds and parity counts](results/token-audits/exact-native-scores.csv)

To rerun hardware trials, set `PYTHONPATH` to the repo root and use the pinned target and draft directories from the [native setup](guides/native.md). From this experiment directory:

```sh
# A100, on two visible GPUs
python scripts/exact_gpu.py --model "$TARGET" --draft "$DRAFT" --out a100.jsonl

# v6e, using separate local target and draft processes
(
  export TPU_VISIBLE_CHIPS=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1
  export TPU_PROCESS_PORT=8900 TPU_PROCESS_ADDRESSES=localhost:8900
  python scripts/exact_tpu.py --mode ar --model "$TARGET" --out greedy.jsonl
  python scripts/exact_tpu.py --mode pair --model "$TARGET" --draft "$DRAFT" --draft-chip 1 --out pair.jsonl
)

# Four visible chips, on either the a100 or v6e host
python scripts/four_chip.py --hardware v6e --target "$TARGET" --draft "$DRAFT" --rids 0 1 --out four.jsonl
```

## Experiment list

The 76m35s project recording assigns workload characterization at 10:51–20:43, communication at 29:08–49:56 and the two Gimlet reproductions plus SSD at 50:00–57:30. The group chose the fixed-rate joint-90 metric at 68:50–70:28.

1. Reproduce Gimlet’s autoregressive, GPU draft/verify and accelerator-draft comparisons across proposal widths. Then split the drafter’s prefill from its decode. Report paper calculations and Qwen hardware runs separately.
2. Measure the native target prefill and block verification, drafter prefill and autoregressive proposal costs, accepted prefix and output correctness. Compare local and separate devices. The target and drafter each maintain their own KV cache.
3. Compare ordinary SD placements on Jan’s fixed shapes, arrival rates and request counts. Use the strongest latency tradeoffs to test an additional n-gram speculator on CPU, GPU and TPU with SSD off/on. Track round-trip token traffic and one-time KV transfers separately; include cloud and synthetic link controls and utilization where measurable.
4. Preserve the earlier workload and communication controls. The recording also proposes input/output split, burstiness, total length, multi-turn workloads, KV-transfer initiators and intra/inter-node link sweeps. These are Jan’s and Andrew’s workstreams. The 1P/3D burst-idle observation motivates the workloads.

## Gimlet and Qwen results

The [paper reproduction](guides/gimlet.md) recovers Gimlet’s modeled November peak of **60.78 → 136.52 output tokens/s/request** when an accelerator takes over drafting. The optimal depth moved from 8 to 15 tokens. For March, the published latency points yield improvements of 5.02× for GPU speculation and a further 2.61× for Corsair drafting. The public March data support recomputing those ratios. Hardware-level inputs for an independent absolute reconstruction are proprietary. [March study](https://gimletlabs.ai/blog/low-latency-spec-decode-corsair) · [November study](https://gimletlabs.ai/blog/draft-model-disaggregation)

In the historical implementation, v6e natural block verification lowered isolated latency at some depths, but only 7/10 B and 8/10 C requests produced the same full output as the greedy reference. On two full A prompts, a stricter K=4 verifier recovered every token while increasing TPOT to 18.61–18.90 ms from 15.37–15.71 ms. The frozen engine stays the correctness reference.

The [native measurements](guides/native.md) use Qwen3-8B plus a Qwen3-0.6B drafter on the available hardware. They include exact output comparisons, A100/v6e role reversal, real draft KV migration and eligible CPU/GPU/TPU proposer placements. In the physical Gimlet-style split, a 217 MiB C draft cache moved from A100 prefill to v6e draft decode in 5.02–6.45 seconds through the private SSH path, including packing, checksums and device admission. All three outputs matched the corresponding token-only split control. Two matched single-token A100 greedy decoding. The predicted 100 Gb/s transport component for that payload is 18.25 ms. [Per-request evidence](runs/verification/native.jsonl.gz) · [Native joint scores and greedy parity](results/verification/native-scores.csv)

### Historical loaded speculative decoding

The following archived SD/SSD projections used the earlier block verifier. The exact-token results and updated figures are above.

At the fixed Jan rates, the best batch-one ordinary SD placements met the original limits on 4/900 A, 4/510 B and 9/690 C requests. The best SSD-on placements reached 2/900, 2/510 and 5/690. The lane queue dominates TTFT. These results explain why an isolated request can generate tokens faster and still serve fewer requests within the fixed limits. The frozen continuous-batching control remains the practical serving baseline.

[SD scores](results/verification/spec-scores.csv) and [90% frontiers](results/verification/spec-frontiers.csv.gz) replay Jan’s exact offered requests over at most four chips. Each lane reserves its model workers for one request until it finishes. This represents the batch-one speculative prototype. The continuous-batch frozen engine uses a separate calculator below. The four identifiers in each layout are target prefill / verifier / draft prefill / drafter. Repeated identifiers share a chip. The same-host distinct-chip scenario uses the project’s 674 Gb/s and 0.145 ms settings. Ordinary SD sends target or draft KV once when those stages split, then sends proposal IDs and verifier feedback once per round. Large transfers serialize on each directional route. Small control messages use an independent priority channel. Startup and serialization are synthetic outside the native measurements.

Service times combine measured [phase medians](results/verification/spec-costs.csv) with observed [round counts](results/verification/spec-rounds.json). Equal-shape native prompts are replayed cyclically across the offered trace; the acceptance sample size is reported per configuration. For missing hardware pairs, the model reuses an observed acceptance distribution and labels the assumption. The first token comes from target prefill. Linear-layer MFU divides the Q/K/V/O and gate/up/down matrix FLOPs by stage duration and dense BF16 peak. It excludes the vocabulary head and attention core. Lane occupancy includes communication waits. [A100 specification](https://www.nvidia.com/en-us/data-center/a100/) · [v6e specification](https://docs.cloud.google.com/tpu/docs/v6e)

For each verifier, workload, study and link, an SD placement qualifies when at least one of its exact joint threshold pairs survives the combined frontier. The table also lists a separately screened frontier that requires a matching device pair, same-device prefill for each model and complete native greedy parity on every sampled prompt. Repeated trials on one or a few distinct prompts give limited acceptance coverage. The [SSD replay](guides/ssd.md) tests those parents with and without a speculative next-round branch on matched resource budgets. It reserves separate draft and verifier executors, and an extra chip for an accelerator predictor. Each prompt receives its own measured-hit-based timing adjustment, with fallback on a missed prediction. [SSD on/off scores](results/verification/ssd-serving.csv) · [SSD joint frontiers](results/verification/ssd-frontiers.csv.gz)

Run `python3 scripts/spec_replay.py` for the loaded SD/SSD tables. The independent Gimlet model, the native batch-one runs and the loaded serving replays answer different questions. Only the last uses all 900, 510 and 690 arrivals. In all of the loaded tables, `joint90` uses the exact joint rank; the frozen engine’s marginal p90 columns retain its historical zero-based `int(0.9*n)` convention.

## Saved baseline landings

The [earlier frozen-engine archive](runs/serving/frozen-serving.zip) preserves the original 47 serving rows, 51 saved frontier entries and 10 vLLM/comparison rows from the first baseline study. Its source column names the original benchmark files. The [comparison charts](figures/serving/baseline-comparison.pdf) include Jan’s published four-A100 measurements. [Per-request latencies](runs/serving/landings.csv.gz) preserve ten earlier runs on `main`, including reduced-replica controls and the exact-rate C repeat. [Source hashes](results/serving/landings-sources.csv) identify the original logs. Mixed runs used native model compute and a simulated KV payload link. The [physical handoff check](runs/communication/physical-kv.jsonl) separately verified the transmitted bytes and greedy continuation on the receiver. Jan’s [original sweep](../04-workload-split-flash2/tpot26/serving.csv) remains the workload reference. Jan’s archived C row runs at 12/s; the exact-rate control on this branch runs at 11.5/s.

Each point in the [90% frontier](results/serving/landings-frontiers.csv.gz) covers at least `ceil(0.9 × offered)` of the **same requests** on both metrics. Among feasible pairs we report the one minimizing the larger of TTFT/Jan’s TTFT limit and TPOT/26 ms, breaking ties by lower TTFT. [Scores](results/serving/landings-scores.csv) also give the original fixed limits, joint passes and denominator. An unfinished request misses both metrics. Regenerate from this directory with `python3 scripts/score.py runs/serving/landings.csv.gz`.

## Isolating communication from prefill and decode

### Workload A with 16 serving connections

**The 16-stream mixed run fell short of the matched all-A100 split at 90% joint attainment.** 46/900 requests beat both all-A100 latency bounds. The frozen three-stream run achieved this for 22/900.

| Measured 1P/3D system | Joint-90 TTFT (ms) | Joint-90 TPOT (ms/token) | Strictly below both all-A100 bounds | Jan SLO passes | Full outputs matching all-A100 |
|---|---:|---:|---:|---:|---:|
| All-A100 | 143.20 | 23.174 | Reference | 900/900 | 900/900 |
| TPU prefill, 3 streams | 238,467.14 | 33.049 | 22/900 | 22/900 | 380/900 |
| TPU prefill, 16 streams | 3,165.24 | 30.098 | 46/900 | 109/900 | 379/900 |

The receiver verified all 900 caches against the frozen mixed run. All 16 sockets carried requests. Up to 14 cache payloads overlapped at the receivers, with a time average of 6.22. Full serving delivered 3.26 Gb/s of verified KV, compared with 1.29 Gb/s at three streams. Complete greedy outputs matched the frozen mixed run on 410/900 requests.

Median wait to start prefill fell from 120.77 s at three streams to 17.77 ms at 16. That raised the number beating the all-A100 TTFT bound from 22 to 609. The number beating its TPOT bound fell from 613 to 87. At 16 streams the median first-to-second token gap was 1.47 s, compared with 58 ms on all-A100. Even after that handoff, the median per-request average gap between later tokens was 25.93 ms at 16 streams, versus 16.31 ms at three streams and 22.11 ms on all-A100.

![Workload A on all-A100 and on TPU prefill with three or sixteen real TCP connections](figures/communication/a16-serving.png)

[Exact joint scores, companion bounds and output parity](results/communication/a16-serving.csv) · [Requests, receiver-side transfer times and checksums](runs/communication/a16-serving.zip)

This experiment changes the physical KV transport on Jan’s 900-request A trace. One TPU handles prefill and three A100s handle decode. The decoders retain their original ports, with 6, 5 and 5 persistent connections opened before arrivals. Each request sends its entire 81 MiB cache over one connection. The prefill worker keeps the frozen cap of 16 pending sends and each decoder keeps 64 slots. The comparison uses the saved direct-TCP three-stream run and the matched four-A100 control.

A mixed win requires at least 810 of the 900 requests to fall strictly below both all-A100 bounds, 143.205 ms TTFT and 23.174 ms/token TPOT. The frozen three-stream run achieved this for 22 requests. Rebuild the published comparison with `python3 scripts/a16_serving.py`. To score a new run, use `python3 scripts/a16_serving.py --pack RUN_DIR` from this directory. The scorer verifies the 900 caches against the three-stream receipts, checks which sockets actually carried each request, and compares every output token with both controls. [Transport](scripts/physical_pd.py) · [Scorer](scripts/a16_serving.py)

### Concurrent KV transfers on the real TCP ports

**Sixteen connections delivered 4.10–4.56 Gb/s of verified KV in aggregate. The frozen mixed engine lost to the matched all-A100 split on all three real traces.** Going from the frozen connection counts to 16 raised total throughput and increased the average time to deliver one cache.

| Workload | Frozen connections | Probe at frozen count (Gb/s total) | 16-stream probe (Gb/s total / per busy stream) | Actual serving (Gb/s total) | Real requests beating both A100 bounds | First winning simulated Gb/s per transfer |
|---|---:|---:|---:|---:|---:|---:|
| A · 81 MiB | 3 | 1.46 | 4.56 / 0.31 | 1.29 | 22/900 (2.4%) | 15 |
| B · 243 MiB | 2 | 1.07 | 4.10 / 0.30 | 0.94 | 0/510 | 70 |
| C · 279 MiB | 2 | 1.01 | 4.20 / 0.31 | 1.01 | 0/690 | None through 200 |

We sent real Qwen3-8B BF16 caches from the TPU host in `us-east1-d` to the A100 host in `us-central1-c`. Each persistent TCP connection carried one complete cache at a time. We overlapped 1, 2, 3, 4, 8 or 16 connections across the workload’s existing private serving ports. A used ports 34603–34605. B and C used 34604 and 34609. The frozen scheduler uses one connection per active prefill/decode rank pair, giving A three connections and B/C two each.

![Measured aggregate KV payload bandwidth and bandwidth per active connection by workload](figures/communication/parallel-ports.png)

The receiver verified 1,004 frames (157.41 GiB) across all 18 cases. Each connection warmed up with one frame, then sent complete frames for three eight-second windows. Timing starts before the sender hashes the frame and ends at the receiver’s verified acknowledgement. The aggregate includes the time for the last in-flight frames to finish. The rate per busy connection divides the same verified bits by the sum of the individual frame durations. Each workload reused the first request’s cache, checked against its original serving digest. The figures show useful payload bandwidth including both hosts’ checksum work.

Jan’s arrival rates offer 3.40, 17.33 and 26.91 Gb/s of KV on A, B and C. Only A’s average demand fits inside its 16-stream measurement. B’s average time to send and acknowledge a cache grew from 3.8 s at two streams to 6.8 s at 16. These larger-stream tests measured transport only. The end-to-end measurements below retain the frozen scheduler’s connection counts.

![Fraction of requests strictly beating both all-A100 latency bounds on real TCP and in the live bandwidth sweep](figures/communication/real-vs-sim-ports.png)

The physical points reuse all 2,100 requests from the frozen four-chip direct-TCP runs. The line chart uses Andrew’s 72 live compute runs with a modeled KV handoff at 50 µs one-way startup. The earlier one-byte direct-TCP probe measured a 36.8 ms round trip on the physical route. It grants the specified bandwidth to **each active transfer**. Each mixed request must beat both the TTFT and TPOT bounds of its workload’s measured all-A100 split. Full GPU-reference output matches on real direct TCP were 380/900 (A), 209/510 (B), and 434/690 (C). The simulator uses synthetic KV. [Physical TTFT, TPOT and joint scores](results/communication/zone-transport.csv) · [Request logs and checksums](runs/communication/zone-transport.zip) · [All-A100 controls](runs/communication/physical-pd.zip) · [Simulated sweep](results/communication/live-bandwidth.csv)

Run `python3 scripts/plot_parallel_kv.py` from this directory to audit the archives and regenerate both plots and the bandwidth table. To repeat a probe, expose one TPU chip to the frozen engine and run `python3 scripts/parallel_kv.py export CACHE_DIR WEIGHTS_DIR` in its Python environment. Start `python3 scripts/parallel_kv.py receive B 16 GPU_PRIVATE_IP --peer TPU_PRIVATE_IP` on the GPU host, then `python3 scripts/parallel_kv.py send B 16 GPU_PRIVATE_IP --folder CACHE_DIR` on the TPU host. Substitute a workload and stream count from the grid. [Probe](scripts/parallel_kv.py) · [Scoring and plotting](scripts/plot_parallel_kv.py) · [Per-frame timings and receipts](runs/communication/parallel-ports.json.gz) · [Bandwidth by workload and stream count](results/communication/parallel-ports.csv)

### Bandwidth sweep in Andrew’s live simulator

**TPU prefill + A100 decode beat the matched all-A100 split at every tested speed from 15 through 200 Gb/s on A (13/24 speeds), at 70, 100 and 200 Gb/s on B (3/24), and at no tested speed on C (0/24).** At 10 Gb/s, A missed by two requests (808/900). B reached 428/510 at 50 Gb/s and 470/510 at 70 Gb/s. C peaked at 601/690 (87.1%) at 200 Gb/s. These are observed wins on the sampled grid. All 72 traces and 50,400 offered requests completed.

![TTFT and TPOT speedups with per-request joint attainment across the complete live bandwidth sweep](figures/communication/live-bandwidth.png)

The sweep uses Andrew’s clock-adjusted TPU prefill and A100 decode workers on Jan’s full traces. It covers the original 24 bandwidth values from 0.5 to 200 Gb/s, including 100 Gb/s, at 50 µs one-way startup. Each active KV handoff receives the specified bandwidth. The [shared-link calculator sweep](results/communication/zone-bandwidth.csv) instead serializes bytes across all transfers. Hardware compute and queueing are live in the simulator. KV payload contents and link delays are synthetic.

A mixed win requires at least 810/900 A, 459/510 B or 621/690 C requests to fall strictly below **both** latency bounds from the [matched four-A100 controls](results/communication/physical-pd-scores.csv). The scorer checks the workload, engine source, model revision, arrival sequence, output lengths and token timestamps. It retains the raw-log SHA-256 and clock-lateness counters for each run. [Sweep launcher and scoring code](scripts/live_bandwidth.py)

**At 100 Gb/s per transfer, mixed won on A and B and fell short on C.** Every request on all three traces beat the all-A100 first-token bound. TPOT determined the pass count. All 2,100 requests met Jan’s original SLOs.

| Workload | All-A100 TTFT / TPOT (ms) | Mixed TTFT / TPOT (ms) | Mixed below both bounds |
|---|---:|---:|---:|
| A · 1P/3D | 143.20 / 23.174 | 58.52 / 23.145 | 822/900 (91.3%) |
| B · 2P/2D | 305.05 / 19.950 | 125.84 / 19.914 | 479/510 (93.9%) |
| C · 2P/2D | 360.75 / 15.438 | 158.24 / 15.706 | 546/690 (79.1%) |

![Per-request TTFT and TPOT at 100 Gb/s](figures/communication/live-bandwidth-100.png)

For Jan’s original SLOs, the first sampled bandwidth reaching 90% was 0.5 Gb/s for A (900/900), 2 Gb/s for B (510/510) and 3.6 Gb/s for C (682/690). The CSV includes these counts alongside joint wins against all-A100 and each mixed run’s fastest TTFT and TPOT with their companion bounds. [Joint-90 scores and counts](results/communication/live-bandwidth.csv) · [Per-request timing archive and source hashes](runs/communication/live-bandwidth.zip)

On C, the first-to-second-token gap averaged 54.80 ms with mixed serving and 40.35 ms on all-A100. It spans KV handoff, admission and the first decode step. Later gaps averaged 14.56 ms on both placements. Dividing that 14.45 ms extra first gap over C’s 63 output gaps adds about 0.23 ms/token. This accounts for the difference in **mean** TPOT (15.20 vs 14.97 ms). The table reports the joint-90 bounds.

At 100 Gb/s, the simulator reported two late forward handoff messages on A and zero on B/C. All three runs reported late return acknowledgements for every request. The default 40 ms decode-clock lag can delay a prefill worker learning that a transfer finished, which matters if its pending-send slots fill. The table retains the observed end-to-end timings. Each bandwidth uses one replay of the same arrivals, and the A/B TPOT margins at 100 Gb/s are under 0.04 ms/token. [Andrew’s clock and backpressure model](../../docs/kv-sim/DESIGN.md#the-trade-off-made-by-the-decode-lag-d8)

To regenerate the figures, run `python3 scripts/live_bandwidth.py --score runs/communication/live-bandwidth.zip` in this directory. Add `--partial` for an incomplete archive. The [zonal archive](runs/communication/zone-transport.zip) retains the original host-specific launch configuration for provenance. To run on your own hosts, use the [cross-host launcher](../../docs/kv-sim/DESIGN.md#across-hosts-2026-11-22) with `--workload A`, `B` or `C`, `--max-slots 64` and `--sim-inter GBPS 0.05`. Use three GPU decode workers and one TPU prefill worker for A, or two of each for B/C. Each trace uses the frozen engine at `d0afe9c`, seed 1234, and 64 slots per A100 decoder.

### Same-zone versus cross-region TCP and SSH

**All-A100 won the measured cross-region comparison on A, B and C.** Direct TCP cut mixed TTFT by 66%, 41% and 46% relative to SSH. With Andrew’s concurrent simulator, same-zone TCP gave mixed serving a faster first token on every workload. Subsequent tokens were slower than all-A100 on all three. A came closest to a joint win.

Each run uses Jan’s arrivals and the same four-chip split with Qwen3-8B. The paired numbers below are TTFT / TPOT in milliseconds, met simultaneously by at least 90% of the offered requests in that run. The final column counts requests in the same-zone TCP simulator that beat **both** corresponding all-A100 bounds.

| Workload, input → output | All-A100, measured | Mixed same-zone TCP, simulated | Below both all-A100 bounds |
|---|---:|---:|---:|
| A · 576 → 1,472 · 1P/3D | 143.20 / 23.17 | 58.42 / 23.24 | 785/900 (87.2%) |
| B · 1,728 → 320 · 2P/2D | 305.05 / 19.95 | 125.88 / 20.97 | 290/510 (56.9%) |
| C · 1,984 → 64 · 2P/2D | 360.75 / 15.44 | 159.47 / 21.61 | 0/690 |

The heatmap outlines a win when at least 810/900, 459/510 or 621/690 mixed requests beat both bounds. Jan’s published SLOs are a separate, looser target. On same-zone TCP, the concurrent simulator passed those SLOs on 899/900, 510/510 and 690/690 requests.

![Fraction of requests meeting the measured all-A100 joint bounds](figures/communication/zone-transport.png)

![Balanced joint-90 TTFT and TPOT by workload, geography and transport](figures/communication/zone-latencies.png)

The assigned v6e slice is in `us-east1-d` and the A100s are in `us-central1-c`. The project account used for inventory could not list additional instances. Google lists both accelerator types in `us-central1-b`; physical same-zone serving requires a separate allocation. The same-zone scenarios here use **TPU-host loopback** measurements plus an assumed **50 µs** of one-way network startup. Both host endpoints, encryption for SSH, and the payload checksums are included in the calibration. Actual intra-zone throughput remains unmeasured. [TPU locations](https://cloud.google.com/tpu/docs/regions-zones) · [GPU locations](https://cloud.google.com/compute/docs/regions-zones/gpu-regions-zones)

| Link input | Direct TCP | OpenSSH forwarding |
|---|---:|---:|
| Cross-region, measured single-stream effective bandwidth | 0.52–0.53 Gb/s | 0.41 Gb/s |
| Same-zone proxy, measured on host loopback | 5.94–6.01 Gb/s | 2.70–2.73 Gb/s |

Each group used five timed frames per KV size (81, 243 and 279 MiB) after warmup. The sender hashes each frame, waits for the receiver to verify it and records time to acknowledgement. Effective bandwidth excludes the median one-byte round trip. The simulator charges half that round trip as a one-way startup, plus the assumed 50 µs only for the same-zone proxy. Separate probe passes estimate effective transport on this route; the numbers include application processing.

Andrew’s concurrent simulator runs real prefill and decode workers with clock correction and synthetic KV on the receiving side. His calculator merges the archived isolated TPU-prefill and GPU-decode profiles in virtual time. Both give each concurrent transfer its specified bandwidth. The shared-link column keeps the same calculator and serializes payload bytes over one common bandwidth budget. A win visible only with independent handoffs depends on parallel bandwidth that the deployment must sustain. The actual direct-TCP experiment keeps the SSH control channel and sends the real KV frames directly over private TCP. [Simulator design](../../docs/kv-sim/DESIGN.md) · [Calculator design](../../docs/kv-sim/CALCULATOR.md)

**Measured cross-region.** Direct TCP put 22/900, 0/510 and 0/690 requests below both all-A100 bounds, compared with 12/900, 0/510 and 0/690 for SSH. The real serving pipeline sustained 1.29, 0.94 and 1.01 Gb/s of checksummed KV in aggregate over direct TCP. The workloads offered 3.40, 17.33 and 26.91 Gb/s. While earlier requests held the bounded send slots, later arrivals waited to begin prefill. For C the median wait fell from 20.5 minutes on SSH to 11.4 minutes on direct TCP. Median TPU prefill compute was 66 ms on both. These measurements cover the entire host-to-host path, including staging and checksums. They cannot isolate geography alone.

**Modeled same-zone.** Andrew’s profile calculator predicted 900/900 A requests under both all-A100 bounds on TCP with either link-sharing rule. The concurrent simulator reached 785/900. Its TPOT was 23.24 ms against the all-A100 bound of 23.17 ms. On SSH the predictions for A ranged from 900/900 with independent bandwidth per handoff to 39/900 with one shared link. The concurrent simulator reached 742/900. These single runs use the same arrival seed. All eight B/C simulator runs had zero late control messages. Across the four A runs, five handoff messages and one dispatch message arrived late, by up to 191 ms. A’s narrow TPOT difference merits a physical same-zone repeat.

**Output checks.** On each real path the receiver verified all 2,100 KV frames (380.21 GiB per path). Between direct TCP and SSH, all per-request cache hashes and first tokens matched. Full greedy continuations matched on 385/900 A, 272/510 B and 690/690 C. Against all-A100, the direct-TCP full-output counts were 380/900, 209/510 and 434/690. Different serving schedules can change the decode batches. This experiment did not isolate the cause of the later token differences. Simulator output uses synthetic KV and supports timing comparisons only.

At fixed 50 µs startup the first sampled shared capacity to put 90% strictly below both all-A100 bounds was **3.7 Gb/s** for A (841/900) and **48 Gb/s** for B (459/510). C reached **602/690** at 200 Gb/s and stayed below 90% across this grid. These are sampled capacities for these arrivals and compute profiles. Decode batch occupancy changes with transfer timing, so neighboring samples can change in either direction. [Bandwidth sweep plot](figures/communication/zone-bandwidth.png) · [Counts at each capacity](results/communication/zone-bandwidth.csv)

Run `python3 scripts/zone_transport.py` in this directory to regenerate the plots and tables. The score CSV gives each balanced pair, Jan’s SLO count, and the separate best TTFT and TPOT with their companion bounds. The archive contains the direct-TCP request logs, KV checksums, compact simulator timings, source-log hashes, probe samples and launchers. [Exact scores](results/communication/zone-transport.csv) · [Experiment inputs](runs/communication/zone-transport.zip) · [KV-size probe](scripts/zone_probe.py)

### TPU prefill to A100 decode on the real VM link

**All-A100 had lower TTFT and TPOT on all three measured workloads.** Both systems finished all 2,100 requests. The real mixed placement met both all-A100 thresholds on 12/900 A requests, 0/510 B requests and 0/690 C requests. The 90% targets were 810, 459 and 621.

| Workload and split | All-A100 TTFT / TPOT | Real mixed TTFT / TPOT | Simulated 100 Gb/s mixed TTFT / TPOT | Jan fixed passes, all-A100 / real mixed |
|---|---:|---:|---:|---:|
| A · 1P/3D | 143.2 ms / 23.17 ms | 699.6 s / 30.51 ms | 56.5 ms / 22.19 ms | 900 / 15 of 900 |
| B · 2P/2D | 305.1 ms / 19.95 ms | 1,442.2 s / 371.07 ms | 314.1 ms / 19.85 ms | 510 / 0 of 510 |
| C · 2P/2D | 360.7 ms / 15.44 ms | 2,360.4 s / 2,255.47 ms | 264.5 ms / 15.78 ms | 671 / 0 of 690 |

The 100 Gb/s simulation beats both all-A100 thresholds on A. On B its balanced point trades slightly higher TTFT for lower TPOT, and a second point on the same frontier meets **67.16 ms / 19.93 ms** jointly for 459 requests. On C the simulated TTFT improves while every feasible TPOT exceeds the all-A100 bound. Small differences between the simulation and a single hardware run carry uncertainty.

Median prefill compute on TPU versus A100 was **21.9 vs 44.2 ms** on A, **60.1 vs 118.4 ms** on B and **65.9 vs 132.6 ms** on C. The real route sustained **0.63/0.58/0.57 Gb/s** of verified payload over each trace’s handoff interval. The respective offered loads required **3.40/17.33/26.91 Gb/s**. On C the median request waited **20.5 minutes** before starting prefill. Full greedy outputs matched between the two placements on **371/900, 197/510 and 434/690** requests. Against the separate batch-one TPU-prefill/A100-decode reference, the first ten mixed outputs matched on **3/10, 10/10 and 10/10**. Every measured KV frame passed byte-level verification.

Jan’s full A/B/C traces use Qwen3-8B BF16, seed 1234, greedy decoding and 64 slots per A100 decoder. A uses one prefill and three decode chips. B and C each use two of each. The all-A100 controls use native NCCL transfers. The mixed system keeps the same A100 decode engine and streams each TPU-generated cache over the existing private SSH/TCP connection. Each A/B/C request transfers 81/243/279 MiB. The receiver verifies the sender’s SHA-256 digest before admitting the cache. The 100 Gb/s series replays isolated compute timings with one shared modeled link and 50 µs startup per transfer.

TTFT starts at arrival and ends when prefill produces the first token. TPOT includes the handoff and all subsequent token gaps. With 16 outstanding sends per prefill worker, a congested link also delays first tokens for later arrivals. The balanced pair minimizes the worse of TTFT and TPOT relative to Jan’s limits among thresholds covering at least 90% of offered requests on both metrics. The score table also gives the fastest TTFT at the all-A100 TPOT bound and the fastest TPOT at the all-A100 TTFT bound. Each conditional optimum has its own companion threshold.

![Joint-90 latencies with real and simulated KV transport](figures/communication/physical-pd.png)

Run `python3 scripts/plot_physical_pd.py rebuild` in this directory to verify the six measured traces and regenerate the comparison. All six ran on the frozen engine at `d0afe9c`. The archive includes per-request token IDs, timestamps, physical cache receipts and the separately identified historical C control (359.2 ms / 15.53 ms). The 100 Gb/s replay uses isolated phase profiles and a modeled fabric, while the real service includes host copies, checksums, encryption and queueing on the team VM route. [Measurements and simulation](results/communication/physical-pd-scores.csv) · [Measured request logs](runs/communication/physical-pd.zip) · [Transport implementation](scripts/physical_pd.py)

### Sensitivity to modeled link speed

We measured synchronized prefill/pack and decode/admit/evict on each accelerator without a network. The [72 replays](results/communication/pd-scores.csv) combine A100→A100, A100→v6e, v6e→A100 and v6e→v6e at the original Jan rates. They reuse seed 1234, round-robin placement, bounded in-flight sends and continuous batching (64 slots per A100 decoder, 16 per v6e). The calculator emits the first token at the end of prefill. It recomputes transfer, admission, backpressure and every later token each time the link changes. Subtracting an observed transfer from a completed request would retain the queueing from the old transport.

| C, 2P/2D at 11.5/s | Predicted KV time | A100 → v6e joint-90 TTFT / TPOT | v6e → A100 joint-90 TTFT / TPOT | v6e → A100 fixed passes |
|---|---:|---:|---:|---:|
| Zero wire time | 0 ms | 1,779 / 92.53 ms | 264 / 15.51 ms | 685/690 |
| Shared 100 Gb/s, 50 µs | 23.45 ms | 1,797 / 92.16 ms | 264 / 15.78 ms | 685/690 |
| TPU host TCP loopback | 76.71 ms | 2,164 / 93.33 ms | 399 / 24.73 ms | 657/690 |
| A100 host TCP loopback | 91.16 ms | 2,270 / 92.58 ms | 1,045 / 59.79 ms | 25/690 |
| Private SSH route fit | 4,955 ms | 2,855 s / 2,552 ms | 2,855 s / 2,520 ms | 0/690 |

At the original independent fabric setting the predicted versus live fixed-SLO pass rates were 100.00% vs 99.44% on A, 98.43% vs 100.00% on B, and 0% vs 0% on C. The model reproduced the passing/failing direction in each case. A and B have more uncertainty in the exact TTFT frontier.

The fitted private path is 0.474 Gb/s with 16.61 ms estimated one-way startup. On A, a slower link can lower per-request TPOT by throttling admissions while TTFT grows substantially. Read each pair together.

All five A100→v6e rows missed the fixed limits on every C request. C demands 3.36 GB/s of KV payload alone. The two measured loopback proxies sustain 3.81 and 3.21 GB/s on a 279 MiB payload, placing them on opposite sides of saturation. Even a zero-cost link leaves the frozen v6e decoder above its 26 ms TPOT limit. The earlier live C repeat on A100→v6e measured a joint pair of 1,804/92.29 ms with the independent fabric model. [All joint frontiers](results/communication/pd-frontiers.csv.gz)

![Communication sensitivity for Jan A, B and C](figures/communication/transport-comparison.png)

**Transport assumptions.** The [loopback probe](scripts/loopback.py) measures time from userspace send to final receive on the same host clock. Each host measured 1,000 small token messages per size and 20 full KV payloads per size after warmup. [Measured medians and p95](results/communication/links.csv). Neither VM exposed an RDMA verbs device. The 100 Gb/s case predicts 50 µs startup plus payload serialization. The cloud scenario fits bulk serialization from the two largest archived [GPU→TPU private SSH transfers](runs/communication/cloud-link.jsonl) and estimates one-way startup as half the measured control RTT. It includes host copies, encryption and checksum work; using its fitted slope in the reverse direction is an assumption. Large cloud queueing times describe how long this finite trace would take to drain. Each scenario replaces the entire transport cost. Five settings reserve one shared byte stream; the sixth, `fabric100-independent`, reproduces the original independent-transfer rule. The two TCP proxies represent different hosts’ measurements for the same counterfactual link.

**Reproduce.** `python3 scripts/pd_replay.py` rebuilds the scores and full frontiers from [recorded profile inputs](runs/communication/pd-profiles.json.gz). The bundle contains each source hash, workload signature, per-request prefill/pack durations and per-occupancy median decode costs. The existing TPU C measurement uses the repository’s full generation ramp. The remaining decode profiles use [three context lengths](scripts/profile_decode.py) and nine step samples per occupancy. Resource saturation, thermal variation and network contention outside the modeled link can change deployment results. `python3 scripts/plot_links.py` redraws the figure.
