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
