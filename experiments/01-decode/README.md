# Experiment 1: a stronger decode baseline

Question: how much of assignment 2's P/D result is an implementation artifact,
and which four-GPU partition wins after applying the same optimizations to both
serving modes?

Qwen3-8B stays BF16, with greedy decoding and the original synthetic Poisson
traces, output lengths, and TTFT/mean-TPOT thresholds. The main matrix keeps
the original per-GPU slot limits. Separate capacity ablations raise chat's
limit from 96 to 128 and summarize's from 48 to 64; the cap is recorded in
every run and in `serving.csv`.
No prefix reuse, quantization, speculative decoding, or dynamic role changes.
All four layouts contain four full model replicas on one NVLink-connected VM.

## Ablations

| Change | Hypothesis | Measurement |
|---|---|---|
| Fixed KV slots + split attention | Removing whole-cache copies makes decode scale better with batch/context | Decode latency and peak allocated memory by batch and trace |
| Packed QKV/gate-up + fused norm/SiLU/RoPE | Fewer launches and intermediate tensors reduce small-operator overhead | Same microbenchmark; prefill latency |
| CUDA graphs | Replaying the decode forward removes Python/driver launch gaps | Eager vs graph with identical weights, cache, and kernels |
| Grouped-query attention + pipelined KV loads | Reusing KV across four query heads and using tensor cores raises effective bandwidth | Tile sweep, hardware counters, then whole-model decode |
| Last-query prefill | The final layer needs all KV entries but only its last query feeds the next-token logits | Prefill latency and full-cache/logit comparisons |
| Chunking / queued prefill batches | Smaller interruptions or better amortization may improve the joint SLO | Serving curves with the same arrivals and slot limits |
| Four colocated vs 1P/3D, 2P/2D, 3P/1D | The best split depends on phase capacity and SLO interference | Joint attainment vs offered requests/s; 90% crossing |

Fixed slots are deliberate: these traces have one input/output length per run.
Each request owns a bounded contiguous region; admission copies only its own KV,
and eviction returns a slot without moving another request. Paging is valuable
for heterogeneous lengths and prefix sharing, but would add an allocator and
indirection without exploiting those benefits in this first experiment.

Split attention computes each KV tile's normalized output and log-sum-exp in
FP32, then merges using global softmax weights. It never averages tile outputs
uniformly. The implementation uses Ampere-compatible Triton operations. CUDA
graph buckets pad inactive rows, mask their stores, and preserve stable pointers.

The `gqa` engine adds tensor-core attention to `graph`. It targets roughly 256
thread blocks, choosing a 64–2048 token split chunk from batch size and cache
capacity. Small chunks use one direct tile; larger chunks use 64-token subtiles
with two software-pipeline stages. All measured winners used four warps. A
single split writes the final result directly, avoiding an unnecessary merge.

Packing copies each strided KV tensor directly into its view in the send buffer;
it no longer materializes an intermediate flattened tensor. The asynchronous
NCCL protocol and cache format are unchanged, and the transport checks pass.

## Research basis

- [vLLM paged attention](https://docs.vllm.ai/en/latest/design/paged_attention/):
  keep cache storage stable and map logical sequences to physical storage.
- [vLLM CUDA graphs](https://docs.vllm.ai/en/latest/design/cuda_graphs/):
  capture uniform decode separately from variable prefill work.
- [Nano-vLLM model runner](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py)
  and [attention](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py):
  a compact reference for graph buckets and direct KV writes.
- [Mini-SGLang](https://github.com/sgl-project/mini-sglang) and its
  [Qwen3 model](https://github.com/sgl-project/mini-sglang/blob/main/python/minisgl/models/qwen3.py):
  separate the model, cache, and scheduler; combine projections and small ops.
- [SGLang overlap scheduling](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/):
  CPU work and token synchronization can matter after GPU kernels become fast.
  This implementation currently synchronizes once per batch, not once per token.
- [Flash-Decoding](https://princeton-nlp.github.io/flash-decoding/):
  parallelize the KV sequence dimension, then combine softmax statistics.
- [ThunderKittens](https://github.com/HazyResearch/ThunderKittens):
  useful tiling/fusion principles, but current TK no longer actively supports
  Ampere. Hopper TMA/WGMMA and Blackwell-only paths are not A100 implementations.
- [DistServe](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf):
  optimize SLO-constrained goodput and phase resource balance; disaggregation
  is not a universal raw-throughput improvement.
- [vLLM chunked prefill](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md):
  a stronger colocated scheduler must be considered when interpreting a win
  over assignment 2's prefill-priority scheduler.
- [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal):
  chunk size controls decode interruption and prefill efficiency. This runner
  interleaves separate chunk and decode forwards; it does not implement
  Sarathi's combined prefill/decode batches.
- [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/):
  phase-specific resource choices motivate later heterogeneous experiments.
  Its cost/power results do not predict a win for every homogeneous GPU split.

The attached lectures 5, 6, 10, and 12 also motivate phase balance, continuous
batching, stable KV storage, tiling, and fusion. Lecture 12's Llama-1B/H100
megakernel numbers are not predictions for Qwen3-8B/A100. The recordings were
not transcribed. All kernel code here is original; these repositories are
design references rather than vendored implementations.

For later workload experiments, [BurstGPT](https://arxiv.org/abs/2401.17644)
provides measured arrival burstiness and request/response-length relationships;
[WildChat](https://arxiv.org/abs/2405.01470) provides real multi-turn conversation
structure. Conversation text alone does not define an arrival process or agent
dependency graph. These are research inputs for a separate experiment, not
substitutes for the assignment traces used here.

## Validation and measurement

`python -m scripts.check_engine` checks ragged attention against FP32 SDPA,
teacher-forced model logits against HF, and graph padding/admission/eviction.
BF16 kernel/reduction order can change logits and greedy decisions; numerical
agreement is reported rather than claiming bitwise equivalence.
The final grouped-attention check matches HF's top token on all 24 checked
decode steps at the three workload lengths and on 6/8 steps for the extra
33-token case. Maximum relative logit L2 error is 0.0299 and maximum KL is
0.00167. These are numerical checks on synthetic prompts, not a quality benchmark.

`python -m scripts.bench_decode --trace chat` measures synchronized decode
steps, including the one batch token readback. Startup and capture are excluded.
The optimized microbenchmark allocates one slot per tested active request;
serving reserves the configured pool up front. The optimized capacity includes
the full output length and alignment padding, while HF grows its cache with
populated tokens. Low-batch memory numbers do not represent an idle server
configured for 96 or 128 slots, and fixed storage need not use less memory.
Raw serving runs retain all token timestamps and configurations under `results/`;
compact summaries and figures belong here. The historical assignment metrics
are retained separately from new measurements.
These are the assignment's internal worker timestamps, not HTTP client timings.
TTFT ends when prefill produces the first token; the KV handoff and any decode
admission wait count toward mean TPOT. Tokenization, HTTP streaming, and model
quality evaluation are outside this synthetic benchmark.

## Bottleneck model

The dense decode projections read about 15.14 GB of BF16 weights per step
(excluding the input embedding lookup). At the A100 40 GB's rated 1,555 GB/s
HBM bandwidth, that is a 9.73 ms ideal lower bound before KV reads, activations,
launches, and synchronization. This is a bound, not measured bandwidth.
Increasing the batch amortizes weight traffic; it does not amortize each
request's private KV reads.

For extraction at batch 24 and 4000 cached tokens, KV adds approximately
14.16 GB of reads per step. Weights plus KV therefore give an ideal 18.84 ms
HBM bound, before other traffic and synchronization, versus the measured
23.62 ms. This does not prove optimality, but it bounds the remaining opportunity
more meaningfully than comparison with the much slower HF reference alone.

The KV payload is `2 * 36 layers * 8 heads * 128 dimensions * ISL * 2 bytes`:
101.5 MiB for chat, 232.2 MiB for summarize, and 562.5 MiB for extract.
The [Ampere whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)
rates twelve NVLink links at 600 GB/s **bidirectional aggregate**. Even an ideal
300 GB/s one-way transfer would still require packing, admission copies, and
stream dependencies. The recorded handoff duration also includes slot waiting
and the delay until the decode loop polls completion, so it must not be divided
into payload size and called network bandwidth.

The [FlashInfer paper, Appendix A](https://arxiv.org/html/2501.01005v1#A1)
explains why short-query GQA benefits from combining query heads that share KV:
one thread block can reuse a KV tile across the group. Its tensor-core approach
motivates an additional candidate here. Tile size trades more parallel blocks
and smaller working sets against extra partial outputs and reduction work;
whole-model measurements decide whether a kernel-level improvement is useful.

Prefill queueing, decode slot pressure, and interference are separate limits.
A fast decode kernel cannot make one prefill replica accept an arbitrary arrival
rate. Similarly, a full decode pool eventually applies backpressure to prefill.
Chunking can lower decode interruption at the cost of more prefill launches and
weight reads. Larger prefill batches improve amortization but delay the first
token for every request in that batch. The experiment measures these tradeoffs
under the original joint TTFT/mean-TPOT SLO, rather than choosing by throughput
alone.

The assignment constrains **mean** TPOT, not the largest token gap. For example,
if chat decode gaps are 20 ms, an additional admission/transfer stall can be as
large as `184 * (97.2 - 20) ms = 14.2 s` before that stall alone exhausts the
mean-TPOT budget. This is an illustrative calculation, not a latency promise.
It explains why a run can pass TPOT while having a poor first-to-second-token
gap. `serving.csv` therefore also reports the p90 of each request's largest gap;
this diagnostic does not replace or relax the assignment SLO.

The controller retains assignment 2's round-robin routing. A queue-aware router,
full paged allocation, cross-node transport, heterogeneous accelerators, and
speculative decoding are separate experiments. Matrix multiplications and
prefill attention use PyTorch's CUDA libraries; custom kernels target the
observed decode overhead rather than replacing already tuned GEMMs wholesale.

For the paired extraction confirmation, run these separately on all four GPUs:

```bash
python -m scripts.sweep --engine gqa --traces extract --layouts coloc \
  --rates 9 --requests 1000 --chunk-size 1152 --label rerun
python -m scripts.sweep --engine gqa --traces extract --layouts 3p1d \
  --rates 9 --requests 1000 --p2p-channels 4 --label rerun
```

The default seed is 1234; repeat with `--seed 2345` and `--seed 3456` for the
three-seed comparison. `serving.csv` records the parameters for every other run.

## Profiling evidence

At chat batch 8, the reference launches about 2,199 GPU events per decode step;
fixed KV reduces that to 1,742 and fusion to 619. Fused eager and graph execution
both spend roughly 15 ms in GPU work, but graph replay closes the host launch
gaps. Counts include copy events as reported by PyTorch's profiler.

For the final kernels at batch 96 and 722 valid KV positions, Nsight measured
0.54 TB/s for scalar split attention and 1.30 TB/s for pipelined grouped attention.
Kernel time fell from 544 to 222 microseconds; achieved warp occupancy decreased
from 36.8% to 22.7%. DRAM traffic was similar (0.294 versus 0.287 GB), so this is
not a fourfold reduction in HBM reads: the scalar kernel already benefits from
cache reuse. Grouping query heads, tensor-core arithmetic, and asynchronous
loads make that traffic faster to process. Across 36 layers, the measured
attention saving predicts 11.6 ms of the 12.4 ms whole-model improvement at
batch 96. These are consistent measurements, not an exact additive attribution.

The profile used default cache flushing and unlocked clocks; both kernels ran
at approximately 1.407 GHz. See `attention_ncu_final.csv`. The earlier prototype
profile is retained as `attention_ncu.csv`. The latest chat microbenchmark also
retains its predecessor as `decode_chat_previous.json`: batch-one GQA latency
varied from 12.8 to 14.1 ms, while batch 8–96 results changed by less than 0.3%.
The decode figure uses the latest complete run, without mixing the best samples.

Prefill has a different limit. Extraction spends about 217 ms in GEMMs and 33 ms
in attention out of a roughly 294 ms forward. Capturing that prefill in a CUDA
graph saved only about 2 ms, so the serving implementation keeps graph capture
focused on decode. Batching four extraction prompts also takes over 1.1 s,
already exceeding the 1.0865 s first-token SLO before queueing. The scheduler
sweeps therefore focus on smaller batches and chunking.

Reproduce the kernel tuning with
`python -m scripts.bench_decode --attention-tuning all --batches 1 8 24 96`.
`--profile` records whole-model kernel counts and GPU times. Small attention
microbenchmarks can reuse KV from L2; end-to-end model timings are the deciding
measurement. Raw profiler tables and the unsuccessful candidates remain with
these notes rather than being presented as serving improvements.

The final hardware-counter comparison used:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 ncu \
  --profile-from-start off --clock-control none --kernel-name-base function \
  --kernel-name 'regex:^_attention$|^_attention_pipelined$' \
  --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
  --csv --log-file attention.csv \
  python -m scripts.bench_decode --profile-attention --trace chat --batches 96
```
