# Experiment 1: a stronger decode baseline

Question: how much of assignment 2's P/D result is an implementation artifact,
and which four-GPU partition wins after applying the same optimizations to both
serving modes?

Qwen3-8B stays BF16, with greedy decoding and the original synthetic Poisson
traces, output lengths, per-GPU slot limits, and TTFT/mean-TPOT thresholds.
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

The attached lectures 5, 6, 10, and 12 also motivate phase balance, continuous
batching, stable KV storage, tiling, and fusion. Lecture 12's Llama-1B/H100
megakernel numbers are not predictions for Qwen3-8B/A100. The recordings were
not transcribed. All kernel code here is original; these repositories are
design references rather than vendored implementations.

## Validation and measurement

`python -m scripts.check_engine` checks ragged attention against FP32 SDPA,
teacher-forced model logits against HF, and graph padding/admission/eviction.
BF16 kernel/reduction order can change logits and greedy decisions; numerical
agreement is reported rather than claiming bitwise equivalence.

`python -m scripts.bench_decode --trace chat` measures synchronized decode
steps, including the one batch token readback. Startup and capture are excluded.
Raw serving runs retain all token timestamps and configurations under `results/`;
compact summaries and figures belong here. The historical assignment metrics
are retained separately from new measurements.

## Bottleneck model

The dense decode projections read about 15.14 GB of BF16 weights per step
(excluding the input embedding lookup). At the A100 40 GB's rated 1,555 GB/s
HBM bandwidth, that is a 9.73 ms ideal lower bound before KV reads, activations,
launches, and synchronization. This is a bound, not measured bandwidth.
Increasing the batch amortizes weight traffic; it does not amortize each
request's private KV reads.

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

## Profiling evidence

At chat batch 8, the reference launches about 2,199 GPU events per decode step;
fixed KV reduces that to 1,742 and fusion to 619. Fused eager and graph execution
both spend roughly 15 ms in GPU work, but graph replay closes the host launch
gaps. Counts include copy events as reported by PyTorch's profiler.

For the grouped-attention prototype at batch 96 and 722 valid KV positions,
Nsight measured about 0.49 TB/s for the scalar split kernel and 1.26 TB/s for the
pipelined tensor-core kernel. Achieved warp occupancy actually decreased from
36.8% to 23.0% while the kernel became faster. Occupancy alone is not the target:
KV reuse, fewer scalar reductions, and asynchronous copies improve the useful
work done per memory access. This profile used default cache flushing and
unlocked clocks (SM clocks were 1.26 and 1.41 GHz; memory clocks were nearly
identical). The separate whole-model benchmark confirms the benefit.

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
