# Speculative decoding across A100 and v6e

This experiment starts from the frozen engines, Jan’s committed A/B/C workloads and Andrew’s link model at [`7ffe3a6`](https://github.com/gabrielkmbo/dynamic-disagg/tree/7ffe3a6dfa8fe2170fc15fc80e092e816bca286b).

## Experiment list

1. Reproduce Gimlet’s autoregressive, GPU draft/verify and accelerator-draft comparisons across proposal widths. Then split the drafter’s prefill from its decode. Report paper calculations and Qwen hardware runs separately.
2. Measure the native target prefill and block verification, drafter prefill and autoregressive proposal costs, accepted prefix and output correctness. Compare local and separate devices. The target and drafter each maintain their own KV cache.
3. Compare ordinary SD placements on Jan’s fixed shapes, arrival rates and request counts. Use the strongest latency tradeoffs to test an additional n-gram speculator on CPU, GPU and TPU with SSD off/on. Track round-trip token traffic and one-time KV transfers separately; include cloud and synthetic link controls and utilization where measurable.
4. Preserve the earlier workload and communication controls. The recording also proposes input/output split, burstiness, total length, multi-turn workloads, KV-transfer initiators and intra/inter-node link sweeps. These are Jan’s and Andrew’s workstreams. The 1P/3D burst-idle observation motivates the workloads.

## Saved baseline landings

The [comparison charts](baseline-comparison.pdf) include Jan’s published four-A100 measurements. [Per-request latencies](landings.csv.gz) preserve ten earlier runs on `main`, including reduced-replica controls and the exact-rate C repeat. [Source hashes](landings-sources.csv) identify the original logs. Mixed runs used native model compute and a simulated KV payload link. The [physical handoff check](physical-kv.jsonl) separately verified the transmitted bytes and greedy continuation on the receiver. Jan’s [original sweep](../04-workload-split-flash2/tpot26/serving.csv) remains the workload reference. Jan’s archived C row runs at 12/s; the exact-rate control on this branch runs at 11.5/s.

Each point in the [90% frontier](landings-frontiers.csv.gz) covers at least `ceil(0.9 × offered)` of the **same requests** on both metrics. Among feasible pairs we report the one minimizing the larger of TTFT/Jan’s TTFT limit and TPOT/26 ms, breaking ties by lower TTFT. [Scores](landings-scores.csv) also give the original fixed limits, joint passes and denominator. An unfinished request misses both metrics. Regenerate from this directory with `python3 score.py landings.csv.gz`.

## Isolating communication from prefill and decode

We measured synchronized prefill/pack and decode/admit/evict on each accelerator without a network. The [72 replays](pd-scores.csv) combine A100→A100, A100→v6e, v6e→A100 and v6e→v6e at the original Jan rates. They reuse seed 1234, round-robin placement, bounded in-flight sends and continuous batching (64 slots per A100 decoder, 16 per v6e). The calculator emits the first token at the end of prefill. It recomputes transfer, admission, backpressure and every later token each time the link changes. Subtracting an observed transfer from a completed request would retain the queueing from the old transport.

| C, 2P/2D at 11.5/s | Predicted KV time | A100 → v6e joint-90 TTFT / TPOT | v6e → A100 joint-90 TTFT / TPOT | v6e → A100 fixed passes |
|---|---:|---:|---:|---:|
| Zero wire time | 0 ms | 1,779 / 92.53 ms | 264 / 15.51 ms | 685/690 |
| Shared 100 Gb/s, 50 µs | 23.45 ms | 1,797 / 92.16 ms | 264 / 15.78 ms | 685/690 |
| TPU host TCP loopback | 76.71 ms | 2,164 / 93.33 ms | 399 / 24.73 ms | 657/690 |
| A100 host TCP loopback | 91.16 ms | 2,270 / 92.58 ms | 1,045 / 59.79 ms | 25/690 |
| Private SSH route fit | 4,955 ms | 2,855 s / 2,552 ms | 2,855 s / 2,520 ms | 0/690 |

All five A100→v6e rows missed the fixed limits on every C request. C demands 3.36 GB/s of KV payload alone. The two measured loopback proxies sustain 3.81 and 3.21 GB/s on a 279 MiB payload, placing them on opposite sides of saturation. Even a zero-cost link leaves the frozen v6e decoder above its 26 ms TPOT limit. The earlier live C repeat on A100→v6e measured a joint pair of 1,804/92.29 ms with the independent fabric model. [All joint frontiers](pd-frontiers.csv.gz)

![Communication sensitivity for Jan A, B and C](transport-comparison.png)

**Transport assumptions.** The [loopback probe](loopback.py) measures time from userspace send to final receive on the same host clock. Each host measured 1,000 small token messages per size and 20 full KV payloads per size after warmup. [Measured medians and p95](links.csv). Neither VM exposed an RDMA verbs device. The 100 Gb/s case predicts 50 µs startup plus payload serialization. The cloud scenario fits bulk serialization from the two largest archived [GPU→TPU private SSH transfers](cloud-link.jsonl) and estimates one-way startup as half the measured control RTT. It includes host copies, encryption and checksum work; using its fitted slope in the reverse direction is an assumption. Large cloud queueing times describe how long this finite trace would take to drain. Each scenario replaces the entire transport cost. Five settings reserve one shared byte stream; the sixth, `fabric100-independent`, reproduces the original independent-transfer rule. The two TCP proxies represent different hosts’ measurements for the same counterfactual link.

**Reproduce.** `python3 pd_replay.py` rebuilds the scores and full frontiers from [recorded profile inputs](pd-profiles.json.gz). The bundle contains each source hash, workload signature, per-request prefill/pack durations and per-occupancy median decode costs. The existing TPU C measurement uses the repository’s full generation ramp. The remaining decode profiles use [three context lengths](profile_decode.py) and nine step samples per occupancy. Resource saturation, thermal variation and network contention outside the modeled link can change deployment results. `python3 plot_links.py` redraws the figure.
