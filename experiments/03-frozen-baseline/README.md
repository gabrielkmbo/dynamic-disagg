# Frozen prefill and decode baseline

Both backends serve the full Qwen3-8B checkpoint in BF16, revision `b968826d9c46dd6066d109eabc6255188de91218`. Use one replica per accelerator. Keep the kernels, dtype, arrivals, prompts and slot budget fixed across placement comparisons. Change one scheduling or transport policy at a time. [Model configuration](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)

| Backend | Prefill | Decode |
| --- | --- | --- |
| A100-SXM4-40GB, `flash2` | Native Ampere flash SDPA, packed QKV and gate/up GEMMs, fused normalization and SwiGLU | vLLM FlashAttention-2 with 256-token pages, fused RoPE/KV writes and CUDA graph batch buckets |
| TPU v6e, JAX | Pallas SplashAttention with 256-token tiles for aligned widths, 128 otherwise, and 128-token compute blocks and XLA matrix multiplies | XLA grouped-query attention with contiguous donated KV buffers, per-row append positions and valid-length masking |

The GPU profiler attributed 81% of prefill and 79% of decode kernel time to BF16 GEMMs at B2×722 and B16×722, respectively. On TPU, swapping paged Pallas decode for contiguous XLA GQA reduced the warm B64 step at 716–722 tokens from 135.65 to 64.51 ms. Selecting 256-token Splash tiles at compatible widths reduced B64×722 prefill from 2.80 to 1.90 s and B1×4,000 from 519 to 240 ms. B1×722 prefill took 25.52 ms. Each platform uses the same selected kernels across shapes. [GPU implementation](../../system/fast.py) · [TPU implementation](../../backends/tpu/engine.py) · [Ampere whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [v6e architecture](https://docs.cloud.google.com/tpu/docs/v6e) · [Pallas](https://docs.jax.dev/en/latest/pallas/tpu/details.html)

## Reproduce

Start in `/home/team2/gabe/dynamic-disagg` on each VM. On GPU, the project uses PyTorch 2.13.0+cu132, Triton 3.7.1 and the vLLM 0.30.0 FA2 wrapper with a Transformers 4.51.3 overlay. The independent production reference runs in its own vLLM 0.33.0 environment. In a fresh GPU shell, activate `/home/team2/jan/dynamic-disagg-realistic/.venv/bin/activate` with `source` so Ninja is on PATH. From the checkout run `env -u PYTHONPATH python -m scripts.bench_vllm --trace chat --rate 8 --n-requests 64 --max-slots 16 --seed 1234 --out results/vllm_chat.jsonl`. On TPU, JAX and jaxlib are pinned to 0.7.1 and libtpu to 0.0.20.

```bash
# GPU. Baseline comparisons use the same flags with --engine gqa.
source ../gpu_env.sh
python -m scripts.check_engine --engine flash2
torchrun --standalone --nproc_per_node=4 -m scripts.run_experiment \
  --engine flash2 --prefill 0,1 --decode 2,3 --trace chat --rates 4 8 \
  --n-requests 64 --max-slots 16 --seed 1234 --name chat_2p2d
python -m scripts.bench_decode --engine flash2 --prompt-len 513 --batches 1 3 16 \
  --steps 16 --profile --out-dir ../benchmarks/isolated

# TPU. The bench checks incremental logits against full recomputation for every row.
source ../.tpu-venv/bin/activate
export TPU_LOG_DIR=/home/team2/.cache/tpu-logs JAX_COMPILATION_CACHE_DIR=/home/team2/gabe/.jax-cache
python backends/tpu/bench.py --weights ../checkpoints/Qwen3-8B --profile ../results/tpu/xprof
python backends/tpu/replay.py --weights ../checkpoints/Qwen3-8B \
  --prompt 722 --output 185 --batch 4 --batches 9 --interval .95
# Variable lengths and recorded arrivals, one request per TPU cohort.
python backends/tpu/replay.py --weights ../checkpoints/Qwen3-8B \
  --trace ../replay/tpu-trace-check.jsonl
```

Use `--colocated 0,1,2,3` for the four-GPU colocated control. For recorded traffic, provide a JSONL row such as `{"prompt_len":513,"output_len":9,"arrival_s":0.02}`. Supply nondecreasing seconds on every row and omit `--rate`. Untimed traces use seeded Poisson arrivals. GPU custom traces take `--ttft-slo` and `--tpot-slo` in seconds. Assignment 2 chat, summarize and extract use 722→185, 1,651→90 and 4,000→25. Assignment 3 route and rerank are 722→1 and 4,000→1, with TTFT targets of 0.4779 and 2.3051 s. Both one-output workloads finish in prefill. [Workload constants](../../constants.py) · [Assignment 3 traces](https://github.com/gabrielkmbo/cs349e-assignment3/tree/main/traces)

## Four-A100 comparison

Each cell reports p90 TTFT / p90 per-request mean TPOT in milliseconds, followed by joint passes at 203.4 / 97.2 ms. Each arm replayed the same 64 chat prompts, lengths and Poisson offsets, seed 1234, with 16 slots per decoder. The project timestamps token readiness inside the worker. vLLM timestamps delivery through its in-process streaming API. Both exclude HTTP.

| Four-device layout | 4 requests/s | 8 requests/s |
| --- | ---: | ---: |
| Production vLLM, four colocated | 77.15 / 14.16 · 64/64 | 80.58 / 15.41 · 64/64 |
| Existing GQA, 1P/3D | 109.8 / 13.8 · 64/64 | 180.2 / 14.5 · 61/64 |
| Flash2, four colocated | 68.3 / 15.14 · 64/64 | 70.4 / 16.92 · 64/64 |
| Flash2, 1P/3D | 106.77 / 14.27 · 64/64 | 180.40 / 14.90 · 62/64 |
| Flash2, 2P/2D | 71.13 / 14.57 · 64/64 | 70.25 / 15.97 · 64/64 |

With the same 16-slot 2P/2D configuration, two additional seeds passed 128/128 each at 8/s on both engines. Their joint 90% bounds on the same reference ray were within 1.6% of vLLM. The first seed exposed a 145.2 ms p90 first→second gap despite its 15.97 ms mean-TPOT p90. At 24 slots per decoder that gap fell to 47.1 ms. Keep slot count fixed in layout comparisons. At 8/s, the 1P/3D p90 prefill queue was 123.42 ms and first→second token gap was 46.11 ms. To cover 58/64 requests jointly, scaling vLLM’s measured p90 pair by a common factor gives 80.75 / 15.44 ms for vLLM and 83.73 / 16.01 ms for 2P/2D. At B1 with 64 input and 1,024 output tokens, frozen GPU decode averaged 13.04 ms/token; the published vLLM/SGLang measurement at that shape was 14.5 ms/token on one A100. [Mirage §6](https://arxiv.org/html/2512.22219v1)

Recorded Azure conversation traffic (64 requests) put 59/64 under the same bounds for both 2P/2D and vLLM. Their p90 TTFT/TPOT values were 172.39/15.16 ms and 171.68/14.22 ms. On the burstier code prefix (48 requests, up to 7,447 total tokens), 2P/2D passed 22/48 and vLLM passed 30/48. A 44/48 joint point on the reference ray was 730.93/20.94 ms for 2P/2D versus 594.88/17.04 ms for vLLM. The longer prompts exceed the chat TTFT bound even at low queueing. [Azure workload source](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)

An eight-request TPU replay containing tied arrivals, mixed prompt lengths and outputs of one to five tokens reproduced all generated token streams across placements. Trace mode schedules B1 requests in arrival order on each replica. Fixed cohorts support larger batches.

The four-chip TPU cohort run used B4, chat lengths and nine arrivals spaced 0.95 s apart. Four colocated replicas recorded 98.53 / 18.48 ms and 1P/3D recorded 98.41 / 23.80 ms. Both passed 36/36 with identical generated sequences. At 16 cohorts spaced 0.55 s apart, attainment fell to 25% and 68.75%, respectively. Cohorts share token-ready timestamps. Hardware-specific replay schedules and boundaries matter when comparing numbers.

Across the GPU reference checks, all four prefill top tokens and 29/32 subsequent top tokens matched Hugging Face. TPU incremental decode matched full-prefill top tokens in 145/152 rows. All seven TPU disagreements had tied logits or a 0.0625 margin. The maximum per-row relative logit L2 error was 3.41%. Both backends compare logits as well as greedy tokens.

## Joint scoring and KV handoff

The evaluator returns all nondominated TTFT/TPOT bounds covering 90% of offered requests. Incomplete or missing requests count against attainment. TPOT averages gaps after the first token. Record first→second latency separately to expose transfer stalls. [Scoring code](attainment.py) · [DistServe](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf)

```bash
python experiments/03-frozen-baseline/attainment.py --ttft-ms 203.4 --tpot-ms 97.2 \
  jsonl results/chat_2p2d_r8.jsonl --offered 64
# For a saved four-chip replay, use: tpu FILE.jsonl --offered REQUEST_COUNT
```

The GPU producer retains the NCCL send buffer until completion. The receiver reserves capacity and waits for receive completion before admission. In the mixed check, all 24 multi-output requests recorded prefill → send → receive → admit → second token. All 12 one-output requests skipped transfer and decode. [Worker scheduling](../../system/worker.py) · [KV format](../../transfer.py)

To repeat the cross-host check, run `DISAGG_ENGINE=flash2 python -m scripts.check_handoff --out ../interop/gpu.json` on GPU. Copy both the manifest and its sibling `.bin` to TPU. There run `python -m scripts.check_handoff --weights ../checkpoints/Qwen3-8B --fixture ../interop/gpu.json --out ../interop/tpu.json`. Return both files and pass the TPU manifest to the GPU command with `--fixture` and a fresh `--out`. Both engines resumed from 737,280 peer-generated KV bytes and produced `264, 3146, 304`. [Handoff diagnostic](../../scripts/check_handoff.py)

Qwen3-8B uses 147,456 uncompressed BF16 KV bytes per prompt token. For a 722-token payload, the direct private GPU→TPU SSH benchmark measured **1.782 s** median payload-to-checksum-ack after producer notification and **1.745 s** with preposted receiver credit. Each used three repetitions of repeated real KV bytes. The figures include userspace copies, encryption and hashing. Mean observed intra-host NCCL handoff was **21.6 ms** in the 8/s chat run. The VM evidence directories are `../benchmarks` on GPU and `../results/tpu` on TPU.
