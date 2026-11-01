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
