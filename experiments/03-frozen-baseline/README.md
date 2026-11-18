# Frozen Qwen3-8B baseline

Use one full BF16 replica per A100-SXM4-40GB or v6e chip. Both backends use revision `b968826d9c46dd6066d109eabc6255188de91218`. Freeze kernels, arrivals, prompt seeds, output counts, KV precision and per-decoder slot cap when comparing placements. [Checkpoint](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)

| | Prefill | Decode |
| --- | --- | --- |
| A100 · `flash2` | Native flash SDPA, packed QKV and gate/up GEMMs, fused norm and SwiGLU | vLLM FlashAttention-2, 256-token pages, fused RoPE/KV writes and bucketed CUDA graphs |
| v6e | Pallas SplashAttention, 256-token tiles on aligned widths and 128 otherwise, 128-token compute blocks | XLA grouped-query attention, contiguous donated KV buffers and per-row valid lengths |

GPU GEMMs accounted for 81% of prefill kernel time at B2×722 and 79% of decode at B16×722. On TPU, aligned Splash tiles cut B64×722 prefill from 2.80 to 1.90 s. Contiguous GQA cut decode from 135.65 to about 64 ms. XProf attributed 902 ms of the prefill saving to attention. At B64, the frozen A100 measured **2.925 s prefill / 19.59 ms decode** with 722-token rows. TPU measured **1.901 s / 64.11 ms** with 716–722 valid tokens. [GPU code](../../system/fast.py) · [TPU code](../../backends/tpu/engine.py) · [Ampere](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [FA2](https://github.com/Dao-AILab/flash-attention) · [v6e](https://docs.cloud.google.com/tpu/docs/v6e) · [Pallas](https://docs.jax.dev/en/latest/pallas/tpu/details.html)

## From Assignment 2 to the frozen engine

Experiment 01 added fixed KV slots, fused Qwen3 operations, CUDA graph replay and grouped-query decode to the Assignment 2 GPU engine. Both `--engine gqa` and the frozen `--engine flash2` use that model and slot manager. Flash2 selects flash SDPA for prefill and paged FlashAttention-2 for decode. The TPU implements the same checkpoint and KV handoff with JAX and Pallas. [GPU model and decode batch](../../system/fast.py) · [TPU engine](../../backends/tpu/engine.py)

At 24 active requests, the original GPU optimizations reduced median decode step time from 55.04 to 15.62 ms for chat, 93.72 to 17.99 ms for summarize, and 188.25 to 23.62 ms for extract. The full ablations, raw runs and workload-split study are available at their measured revisions. [Assignment 2 summary](assignment2_summary.md) · [Assignment 2 measurements](assignment2_metrics.csv) · [Experiment 01 results](https://github.com/gabrielkmbo/dynamic-disagg/blob/4ba87999ce0adfd809f37c233e3059bc59fbbd75/experiments/01-decode/results.md) · [Workload-split study](https://github.com/gabrielkmbo/dynamic-disagg/blob/86e01069a0dc6264969af826e17a99050cb534f5/experiments/02-workload-split/summary.md)

## Run from /home/team2/gabe/dynamic-disagg

The GPU project uses PyTorch 2.13.0+cu132, Triton 3.7.1, vLLM 0.30.0’s FA2 wrapper and a Transformers 4.51.3 overlay. The independent reference uses vLLM 0.33.0. The TPU uses JAX/jaxlib 0.7.1 and libtpu 0.0.20.

```bash
# GPU. Keep four NCCL channels for every placement and for --engine gqa comparisons.
source ../gpu_env.sh
export NCCL_MAX_P2P_NCHANNELS=4
python -m scripts.check_engine --engine flash2
torchrun --standalone --nproc_per_node=4 -m scripts.run_experiment \
  --engine flash2 --prefill 0,1 --decode 2,3 --trace chat --rates 4 8 \
  --n-requests 64 --max-slots 16 --seed 1234 --name chat_2p2d
python -m scripts.bench_decode --engine flash2 --prompt-len 722 --prefill-batches 64 \
  --batches 64 --steps 5 --profile --out-dir ../benchmarks/isolated

# Production reference, fresh GPU shell. Activation makes Ninja available to FlashInfer.
source /home/team2/jan/dynamic-disagg-realistic/.venv/bin/activate
env -u PYTHONPATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 CUDA_HOME=/usr/local/cuda \
  python -m scripts.bench_vllm --trace chat --rate 8 --n-requests 64 \
  --max-slots 16 --seed 1234 --out results/vllm_chat.jsonl

# TPU. Stage measurements include a per-row full-prefill oracle and optional XProf trace.
source ../.tpu-venv/bin/activate
export TPU_LOG_DIR=/home/team2/.cache/tpu-logs JAX_COMPILATION_CACHE_DIR=/home/team2/gabe/.jax-cache
python backends/tpu/bench.py --weights ../checkpoints/Qwen3-8B --profile ../results/tpu/xprof
python backends/tpu/replay.py --weights ../checkpoints/Qwen3-8B --prompt 722 --output 185 \
  --batch 4 --batches 9 --interval .95
```

Use `--colocated 0,1,2,3` for the GPU placement control. Both backends accept `--trace PATH` for rows like `{"prompt_len":513,"output_len":9,"arrival_s":0.02}`. Omit `--rate` for recorded offsets. Untimed traces use seeded Poisson arrivals. Custom GPU SLO flags take seconds. Assignment chat, summarize and extract use 722→185, 1,651→90 and 4,000→25. Assignment 3 route and rerank use 722→1 and 4,000→1. Azure traces preserve observed lengths and arrival gaps with synthetic prompt IDs. [Assignment constants](../../constants.py) · [Assignment 3](https://github.com/gabrielkmbo/cs349e-assignment3/tree/main/traces) · [Azure dataset](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)

## Serving results

Each pair below is one **joint 90% TTFT / TPOT** operating point, in milliseconds. Scale the reference’s marginal p90 pair by the smallest common factor that covers 90% of offered requests in each arm. vLLM measures host-streamed token delivery and the project measures worker token readiness. Both exclude HTTP.

| Four-A100 workload | Requests | Four colocated vLLM replicas | Frozen 2P/2D |
| --- | ---: | ---: | ---: |
| Chat, 8/s, seed 1234 | 64 | 80.75 / 15.44 | 85.82 / 16.41 |
| Chat, 8/s, seed 44 | 128 | 80.87 / 15.13 | 82.03 / 15.35 |
| Chat, 8/s, seed 2026 | 128 | 80.84 / 14.95 | 82.12 / 15.19 |
| Azure conversation | 64 | 194.84 / 16.14 | 188.76 / 15.63 |
| Azure code | 48 | 594.88 / 17.04 | 640.51 / 18.35 |

All 432 requests in the four-channel runs completed. Across the five cases, the worst increase in the joint bounds relative to vLLM was 7.7%. With the same frozen settings, 1P/3D at 8 chat requests/s passed 62/64 and recorded 178.19/14.88 ms marginal p90. Code was the transport calibration trace. Four channels improved its joint bounds by 11% over one channel and cut p90 first→second latency from 68.04 to 43.83 ms. The same change improved conversation by 2.2% and increased chat bounds by 2.2%. Under the assignment’s fixed 203.4/97.2 ms bounds, both engines passed 59/64 conversation requests. On code, 2P/2D passed 22/48 and vLLM passed 30/48.

The original **one-channel** chat control at 8/s used 16 slots per decoding GPU. Independent p90 TTFT/TPOT were 180.2/14.5 ms for the existing GQA 1P/3D engine, 180.40/14.90 for Flash2 1P/3D, 70.25/15.97 for Flash2 2P/2D and 80.58/15.41 for vLLM. One prefill GPU accumulated a 123.42 ms p90 queue. In 2P/2D, raising the slot cap from 16 to 24 cut the p90 first→second gap from 145.2 to 47.1 ms. Isolated B1 decode with 64 inputs and 1,024 outputs averaged 13.04 ms/token versus the published single-A100 vLLM/SGLang result of 14.5. [Mirage §6](https://arxiv.org/html/2512.22219v1)

On **four TPUs**, B4 chat cohorts every 0.95 s gave p90 TTFT/TPOT of 98.53/18.48 ms colocated and 98.41/23.80 ms 1P/3D. Both passed 36/36. At 0.55 s intervals, they passed 16/64 and 44/64. Trace mode schedules individual requests per replica. All eight mixed-trace output streams matched across TPU placements and seven matched vLLM. Against the reference, GPU matched 29/32 decode top tokens and TPU matched 145/152. All seven TPU mismatches involved tied logits or a 0.0625 margin.

For every nondominated joint threshold pair, run the evaluator. Missing and partial completions count against attainment. Use `tpu` in place of `jsonl` for a saved TPU replay. [Evaluator](attainment.py) · [DistServe](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf)

```bash
python experiments/03-frozen-baseline/attainment.py --ttft-ms 203.4 --tpot-ms 97.2 \
  jsonl results/chat_2p2d_r8.jsonl --offered 64
```

For the original Experiment 01 runs, `archive TAG [TAG ...]` reads the measured CSVs from Git history. With a shallow checkout, pass local copies using `--serving` and `--requests`.

## KV handoff

A single output finishes on prefill. For longer outputs the producer retains its buffer until send completion and the receiver admits only after KV is ready. All 24 multi-output requests in the mixed GPU check followed prefill → send → receive → admit → token two. All 12 single-output requests skipped the transfer. [Scheduler](../../system/worker.py) · [Wire format](../../transfer.py)

Run `DISAGG_ENGINE=flash2 python -m scripts.check_handoff --out ../interop/gpu.json` on GPU. Copy the manifest and sibling `.bin` to TPU. Run the same module there with `--weights ../checkpoints/Qwen3-8B --fixture ../interop/gpu.json --out ../interop/tpu.json`. Return that pair to GPU and rerun with `--fixture` and a fresh output path. Both frozen engines resumed from the peer’s 737,280-byte cache and produced `264, 3146, 304`.

A 722-token BF16 cache is 106,463,232 bytes. One preposted NCCL channel on NVLink moved real KV in **5.081 ms** median (25 trials, digest checked). Application-observed handoff averaged **21.6 ms** in the one-channel 1P/3D chat run. Over direct private GPU→TPU SSH, median payload-to-checksum-ack was **1.782 s** after producer notification or **1.745 s** with receiver credit (three trials each). Those larger network payloads repeated real BF16 bytes and include userspace copies, encryption and hashing. Raw measurements are under `../benchmarks` on GPU, `../results/tpu` on TPU and `../interop` on both.
