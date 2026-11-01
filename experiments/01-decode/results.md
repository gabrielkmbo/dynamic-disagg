# Decode and serving results

The optimized runner removes most of assignment 2's decode overhead. At batch
24, decode is **3.52× faster for chat, 5.21× for summarize, and 7.97× for extract**.
Single-prompt prefill is 17–20% faster. Both colocated and disaggregated workers
use these optimizations; disaggregation must compete against that stronger
colocated baseline.

The measurements **do not establish a P/D goodput win over tuned colocated
serving under these SLOs**. The clear P/D benefit is decode latency: at extract
9 rps, both layouts pass all three 1000-request repeats, while p90 mean TPOT is
about 16.7 ms for 3P/1D versus 94 ms colocated. Short-run peaks substantially
overstate capacity in some configurations, so the longer confirmations below
determine the supported operating points.

The experiment keeps Qwen3-8B BF16, fixed output lengths, synthetic Poisson
arrivals, and the assignment's SLO definitions. Every layout uses four A100-SXM4
40 GB GPUs and four model replicas. No quantization, prefix reuse, speculative
decoding, or shorter outputs are used. [Design and sources](README.md) describe
the implementation and measurement limits.

| Workload | Input / output tokens | TTFT SLO | Mean TPOT SLO |
|---|---:|---:|---:|
| Chat | 722 / 185 | 203.4 ms | 97.2 ms |
| Summarize | 1651 / 90 | 423.9 ms | 96.8 ms |
| Extract | 4000 / 25 | 1086.5 ms | 97.3 ms |

## Decode and prefill

Median milliseconds per decode step, with 24 active requests:

| Workload | HF reference | Fixed KV + split attention | + fusion | + CUDA graphs | + grouped attention |
|---|---:|---:|---:|---:|---:|
| Chat, 722-token prompt | 55.04 | 41.77 | 29.23 | 18.77 | **15.62** |
| Summarize, 1651 tokens | 93.72 | 42.66 | 30.19 | 23.10 | **17.99** |
| Extract, 4000 tokens | 188.25 | 42.49 | 36.16 | 34.89 | **23.62** |

![Decode ablations](decode.png)

Fixed slots remove whole-cache growth, compaction, and attention over accumulated
padding. Packed projections and fused small operations reduce launches and
intermediates. CUDA graphs remove host launch gaps. The final attention kernel
processes four query heads sharing each KV head together, uses tensor cores, and
pipelines 64-token KV tiles. It selects split size from batch and cache capacity.

At chat batch 96, Nsight reports attention falling from 544 to 222 microseconds
per layer, with effective DRAM bandwidth increasing from 0.54 to 1.30 TB/s.
DRAM bytes are similar; occupancy decreases from 36.8% to 22.7%. The useful
result is faster processing of those bytes, not higher occupancy by itself.
Across 36 layers this predicts an 11.6 ms saving; the full model improves from
36.08 to 23.70 ms. The [counter table](attention_ncu_final.csv) and
[tile sweep](attention_tuning_all.json) retain the measurements.

At extract batch 24, the ideal weight-plus-KV read bound is about 18.84 ms at
rated HBM bandwidth, before activations and synchronization. The measured
23.62 ms is about 1.25× that bound; further kernel tuning has less room than the
initial HF comparison suggests.

Single-prompt prefill changes from 67.63 to 56.20 ms for chat, 140.95 to
113.34 ms for summarize, and 362.82 to 291.00 ms for extract. The final layer
stores every prompt token's KV but computes only the last query and its MLP,
because only that position produces the next-token logits. Earlier layers still
process the full prompt. Capturing prefill in a CUDA graph saved only about
2 ms in a separate prototype, so that extra capture path was not retained.

![Prefill latency per prompt](prefill.png)

## Four-GPU serving sweep

The table gives the **largest tested arrival rate passing 90% joint attainment
in the 300-request, seed-1234 sweep**. It is not a sustained-capacity guarantee.
The next section checks longer runs and independent arrival seeds.

| Workload | 4 colocated | 1P / 3D | 2P / 2D | 3P / 1D |
|---|---:|---:|---:|---:|
| Chat | 48 rps | 12 rps¹ | 30 rps¹ | 32 rps |
| Summarize | 24 rps | 6 rps | 14 rps | 22 rps |
| Extract | 9 rps | 2.5 rps | 5 rps | 9 rps |

¹ The highest tested point passed; no higher failing point brackets it.
Exactly 90% attainment passes. Percentile conventions can put the reported p90
just above its threshold when exactly 90% of requests pass; joint request counts
determine attainment.

Selected settings: chat 2P/2D batches up to two already queued prefills; chat
3P/1D uses 128 decode slots instead of 96. Extract colocated uses 1152-token
prefill chunks; extract 3P/1D raises the NCCL P2P channel cap from one to four.
Other cells use whole prefill, batch one, and the original slot limits
(chat 96, summarize 48, extract 24). There is no deliberate wait to form a batch.
The unmodified GQA matrix and all unsuccessful candidates remain in
[serving.csv](serving.csv); [capacity.csv](capacity.csv) additionally reports
linear interpolation between adjacent measured points, not a fitted capacity
model.

![Four layouts](serving.png)

## Longer confirmations

The highest tested rates passing **all three longer repeats** are below.
Each chat run contains 2000 requests; each other run contains 1000. Attainment
is the median and observed range across seeds 1234, 2345, and 3456. Latency
columns are medians of the three per-run p90 values, not pooled percentiles.

| Workload / layout | Offered rps | Joint attainment: median [range] | p90 TTFT | p90 mean TPOT |
|---|---:|---:|---:|---:|
| Chat / 4 colocated | 38 | 99.80% [99.45–100.00] | 126.9 ms | 61.4 ms |
| Chat / 2P / 2D | 28 | 94.95% [92.75–96.80] | 171.3 ms | 21.6 ms |
| Summarize / 4 colocated | 22 | 100.00% [99.90–100.00] | 216.7 ms | 61.5 ms |
| Summarize / 3P / 1D | 22 | 97.10% [95.60–98.30] | 342.5 ms | 32.7 ms |
| Extract / 4 colocated | 9 | 96.40% [95.60–98.50] | 896.2 ms | 94.2 ms |
| Extract / 3P / 1D | 9 | 94.70% [93.50–96.90] | 946.5 ms | 16.7 ms |

Chat colocated uses 128 slots and prefill batch two; chat 2P/2D uses 96 slots
and prefill batch two. Summarize uses 48 slots and whole prefill in both
layouts. Extract uses 24 slots, 1152-token chunks colocated, and whole prefill
with four P2P channels in 3P/1D. These are measured operating points, not exact
capacity limits.

Batching improves chat's first-token tail but does not make 40 rps reliable:
its three scores are 95.4%, 93.7%, and 80.85%; a 42-rps single-seed probe reaches
59.6%. At 38 rps, batching raises the worst-seed score from 95.2% to 99.45%.
Summarize at 24 rps ranges from 79.4% to 99.1% with 48 slots. On the failing
seed, 64 slots improve p90 TTFT from 635 to 327 ms but raise p90 mean TPOT from
84.5 to 106.6 ms; joint attainment is still only 81.3%. The supported rate
remains 22 rps. Single-seed probes are shown in the figure without a seed range.

![Longer confirmations](confirmation.png)

The error bars show the observed range across seeds, not confidence intervals.
Longer runs repeat the assignment's request shapes with fresh seeded prompts
and Poisson arrivals. Startup, compilation, graph capture, and shape-specific
warmup are outside the measured arrival stream. These runs are still finite;
they improve on the short sweep without proving infinite-horizon stability.

The 3P/1D chat result at 32 rps illustrates why the longer check matters. With
128 slots, all of the first 300 requests pass, only 4/700 of the next requests
pass, and none of the final 1000 pass. Overall attainment is **15.2%**, with
p90 TTFT of 16.1 s even though p90 mean TPOT is only 43.7 ms. The measured
batch-128 decode step is 26.37 ms; even an ideal continuously full decode GPU
would sustain only `128 / (184 * 0.02637) ≈ 26.4` chat requests/s before transfer
and scheduling costs. Extra slots temporarily absorb an overloaded stream;
they do not increase capacity enough to sustain 32 rps. Colocated chat similarly
falls from 92.3% at 48 rps in the short sweep to 21.0% in the 2000-request probe.
The latter uses 128 slots instead of the short sweep's 96, so it is a longer-run
diagnostic rather than a one-variable controlled comparison.

## What changes the bottleneck

**Decode can affect TTFT through backpressure.** In a controlled chat 3P/1D
comparison at 24 rps, the scalar-attention graph engine reaches 48% joint
attainment and 3829 ms p90 TTFT. Changing only to grouped decode attention gives
100% and 79 ms. The prefill path is identical: faster decode frees slots sooner,
which releases pending KV sends and allows prefill workers to keep accepting
requests. The corresponding p90 mean TPOT falls from 62.8 to 34.0 ms.

**Prefill capacity eventually limits P/D.** In extract 3P/1D at 9 rps, scalar
graph attention and grouped attention both achieve roughly 93–95% in the short
run. Grouped attention improves TPOT, but it cannot add a fourth prefill GPU.
The extra decoding headroom does not automatically turn into more joint-SLO
goodput. In chat, assigning only one GPU to prefill leaves substantial decode
capacity unused.

**Chunk size trades first-token queueing against decode interruption.** At
9 rps, extract colocated gives:

| Prefill policy | Joint attainment | p90 TTFT | p90 mean TPOT |
|---|---:|---:|---:|
| Whole prompt | 87.3% | 456 ms | 103.1 ms |
| 896-token chunks | 36.7% | 2082 ms | 83.0 ms |
| 1024-token chunks | 91.0% | 1075 ms | 94.5 ms |
| **1152-token chunks** | **98.0%** | **938 ms** | **93.9 ms** |
| 2048-token chunks | 83.3% | 544 ms | 130.9 ms |

Small chunks increase weight reads and launches; large chunks interrupt decode
too long. The optimum is workload- and SLO-dependent. Chunking summarize at
1024 tokens makes its first-token SLO worse. Larger slot pools also need care:
at 26 rps, increasing summarize's colocated pool from 48 to 64 lowers p90 TTFT
from 749 to 316 ms but raises p90 mean TPOT from 83 to 101 ms. Joint attainment
stays poor (78.3% versus 76.3%): the waiting moved between phases.

**Batching helps only when there is something to batch.** At extract 9 rps,
the batch-two colocated policy batches just 2% of requests and barely changes
the score. The same policy batches about 51% in 3P/1D, but longer first-token
forwards offset its better compute amortization. Chat's shorter prompts benefit
more from batching. `prefill_batched_pct` records actual batching rather than
assuming every request uses the configured maximum.

**NCCL scheduling is part of the compute budget.** Waiting communication kernels
can occupy SM resources while decode has no free slot. The default caps P2P
channels at one. With extraction's large 562.5 MiB KV payload, raising the cap
to four reduces mean observed handoff from about 54 to 25 ms at 9 rps and p90
mean TPOT from 18.1 to 16.6 ms. It barely changes the goodput boundary because
prefill remains limiting. Handoff includes polling, admission, and slot waiting;
these values are not isolated NVLink transfer times or wire-bandwidth estimates.

![Scheduling ablations](scheduling.png)

For the next performance-model experiment, these results suggest retaining
arrival variability, finite KV/admission queues, the measured decode curve
`t_decode(batch, context)`, and colocated prefill interruptions. A minimal
mean-TPOT estimate is admission/handoff delay divided by `OSL - 1`, plus the
mean decode-step delay including interruptions. Changing the P/D split affects
both terms through queueing and batch size. A model that treats every decode
step as equivalent and ignores this feedback misses the observed trends.
Also, `c * [1 + max(0, (B - B0) / B)]` is bounded by `2c`; a conventional
weight-versus-compute roofline is proportional to `max(1, B / B0)` before adding
context-dependent attention and scheduling costs. Neither replaces the queue
model needed to predict SLO attainment.

## Relation to assignment 2

A fresh run of the original HF implementation at extract 4 rps reaches 74.7%
joint attainment when colocated and 2.0% with 3P/1D. The disaggregated reference
has p90 mean TPOT of 495 ms, including a 6.1 s p90 first-to-second-token gap;
even its subsequent gaps average 253 ms at p90. This is consistent with cache
churn plus admission/backpressure, rather than an intrinsic cost of separating
the phases. The optimized 3P/1D short run at 9 rps has a 50 ms p90 first gap and
15.3 ms p90 average subsequent gap.

The [historical assignment curves](serving_initial.png) are preserved, but they
are not a controlled speedup comparison: warmup and implementation differ.
The fresh reference, kernel ablations, controlled graph/GQA runs, and long
confirmations provide the stronger evidence.

## Reproducibility and limits

Final measurements use model revision `b968826d9c46dd6066d109eabc6255188de91218`.
The final kernel implementation is commit `3d98ab5`; final serving runs record
the checkpoint revision, a hash of runtime sources, engine, seed, slot cap,
chunk size, prefill batch, and NCCL channel cap. The earliest 33 exploratory
runs predate revision/hash instrumentation; those CSV fields remain empty.
[environment.json](environment.json) records versions,
GPU topology, and trace hashes. Earlier optimization milestones remain in Git.
Final cleanup pins this same checkpoint, makes `gqa` the CLI default, excludes
unfinished requests from completion/SLO summaries, and writes result files by
atomic replacement. The measured kernels are unchanged; all measured requests
completed, so the reporting fix does not change their scores.

All raw runs remain under ignored `results/`. The committed
[request measurements](requests.csv.gz), [run summaries](serving.csv), and
[raw-file hashes](raw_sha256.json) preserve successful and failed candidates.
`python -m scripts.plot --from-csv` rebuilds the figures without those raw logs.
Use a fresh `--label` when rerunning after source changes; the sweep refuses to
overwrite a different completed experiment.

Numerical checks cover ragged and padded attention, slot reuse, chunked/batched
prefill caches, and HF teacher-forced logits. The final engine matches HF's
top token on 30/32 checked decode steps (24/24 at the three workload lengths),
with maximum relative logit L2 0.0299 and KL 0.00167. BF16 operation order can
change greedy choices; this is not a model-quality evaluation. The eight
transport autograder checks pass. All 202 raw runs (109,000 requests) pass
checks for complete output lengths, unique request IDs, monotonic token times,
and recomputed SLO counts and percentiles.

The assignment measures internal worker timestamps and **mean** TPOT, not HTTP
client latency or worst inter-token gap. A long handoff stall can be diluted
over many output tokens. The tables therefore also retain maximum-gap,
first-gap, and subsequent-gap diagnostics without changing the original SLO.
Routing remains round-robin. Cross-node RDMA/TCP, heterogeneous accelerators,
mixed-length/agent workloads, and a dynamic allocation policy remain separate
experiments.
