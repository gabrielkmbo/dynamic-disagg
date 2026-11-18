# Frozen Qwen3-8B baseline

Use one full BF16 replica per A100-SXM4-40GB or v6e chip. Both backends use revision `b968826d9c46dd6066d109eabc6255188de91218`. Freeze kernels, arrivals, prompt seeds, output counts, KV precision and per-decoder slot cap when comparing placements. [Checkpoint](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)

| | Prefill | Decode |
| --- | --- | --- |
| A100 · `flash2` | Packed projection GEMMs, CUDA QKV split + Q/K RMSNorm + RoPE, PyTorch flash SDPA and fused SwiGLU | Triton grouped attention or paged FlashAttention-2, fused RoPE/KV writes and bucketed CUDA graphs |
| v6e | Pallas SplashAttention with 512-row query tiles, packed GQA heads when needed, and 128-token KV compute blocks | XLA grouped-query attention, contiguous donated KV buffers and per-row valid lengths |

In the paged-only GPU baseline, GEMMs accounted for 81% of prefill kernel time at B2×722 and 79% of decode at B16×722. On TPU, aligned Splash tiles cut B64×722 prefill from 2.80 to 1.90 s. Contiguous GQA cut decode from 135.65 to about 64 ms. XProf attributed 902 ms of the prefill saving to attention. At B64, the paged-only A100 measured **2.925 s prefill / 19.59 ms decode** with 722-token rows. TPU measured **1.901 s / 64.11 ms** with 716–722 valid tokens. [GPU code](../../system/fast.py) · [TPU code](../../backends/tpu/engine.py) · [Ampere](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [FA2](https://github.com/Dao-AILab/flash-attention) · [v6e](https://docs.cloud.google.com/tpu/docs/v6e) · [Pallas](https://docs.jax.dev/en/latest/pallas/tpu/details.html)

## From Assignment 2 to the frozen engine

Experiment 01 added fixed KV slots, fused Qwen3 operations, CUDA graph replay and grouped-query decode to the Assignment 2 GPU engine. The default GPU serving engine (`flash2`) reuses that model and slot manager. Prefill selects native flash SDPA once per forward pass. Decode selects a kernel at CUDA graph capture, and both kernels can read the same KV allocation across admission and eviction. The TPU implements the same checkpoint and KV handoff with JAX and Pallas. [GPU model and decode batch](../../system/fast.py) · [TPU engine](../../backends/tpu/engine.py)

At 24 active requests, the original GPU optimizations reduced median decode step time from 55.04 to 15.62 ms for chat, 93.72 to 17.99 ms for summarize, and 188.25 to 23.62 ms for extract. The full ablations, raw runs and workload-split study are available at their measured revisions. [Assignment 2 summary](assignment2_summary.md) · [Assignment 2 measurements](assignment2_metrics.csv) · [Experiment 01 results](https://github.com/gabrielkmbo/dynamic-disagg/blob/4ba87999ce0adfd809f37c233e3059bc59fbbd75/experiments/01-decode/results.md) · [Workload-split study](https://github.com/gabrielkmbo/dynamic-disagg/blob/86e01069a0dc6264969af826e17a99050cb534f5/experiments/02-workload-split/summary.md)

### Native CUDA kernel comparison

The A100 prefill path fuses the packed QKV split, Q/K RMSNorm and rotary embedding into one CUDA launch per layer. Each warp handles one head and preserves the BF16 rounding of the frozen implementation. PyTorch flash SDPA handles the attention itself, including the lower-right causal mask for chunked prompts. On one warmed A100, full-model prefill latency fell from **56.37 to 51.17 ms** for one 722-token prompt, **101.84 to 94.02 ms** for two, **113.34 to 103.97 ms** for one 1,651-token prompt, and **285.84 to 266.31 ms** for one 4,000-token prompt. All logits and every layer’s KV tensors matched bit-for-bit on nine shapes spanning 14 prompt rows. Four chunked schedules also matched their frozen controls. [CUDA source](../../system/prefill_qkv.cu) · [Hardware check](../../scripts/check_engine.py)

| Component | Paired A100 result | Frozen choice |
|---|---|---|
| Prefill attention | Direct vLLM variable-length FlashAttention-2 cut full prefill time by 0.15–1.33% in seven shapes. Its first token matched the control on 10/11 prompt rows. | PyTorch flash SDPA with the bitwise-checked CUDA QKV preparation |
| Grouped-query decode | At 16 rows, Triton / native CUDA WMMA took **45.41 / 53.79 µs** for chat, **82.37 / 99.79 µs** for summarize, and **183.17 / 226.94 µs** for extract. CUDA won 1/18 initial shapes and 3/16 additional low-occupancy shapes, all with sparse, oversized caches. | Triton grouped decode, paged FlashAttention-2 for large graphs |
| Dense GEMMs and MLP | Direct cuBLASLt matched all 48 reference projection outputs. Native CUDA SwiGLU matched across all 12 shapes and changed median full-MLP latency by +0.04%. A CUTLASS gate/up replacement took full-model extract prefill from 266.68 to 273.59 ms. | Packed PyTorch/vendor GEMMs and Triton SwiGLU |
| Residual fusion | Fusing residual adds into the GEMMs cut full-model decode 0.6–2.0% on six shapes, but changed free-running greedy sequences on two. | Existing BF16 rounding |

Qwen3-8B uses 32 query heads and eight KV heads for attention. Its feed-forward block is a dense gated MLP. Native decode tests used both head-major and token-major KV, padded slots, ragged lengths and CUDA graph replay.

The three serving arms change one component at a time. Cells give p90 TTFT / TPOT in milliseconds and joint SLO passes. The 28/s test uses the historical 96-slot setting and one NCCL channel. The other rows use their frozen per-trace settings.

| Four-A100 workload | Previous engine | Native CUDA decode trial | Selected CUDA prefill |
|---|---:|---:|---:|
| Chat 8/s, 2P/2D, seed 1234 | 69.61 / 15.02 · 64/64 | 71.97 / 15.55 · 64/64 | 64.75 / 14.99 · 64/64 |
| Summarize 8/s, 3P/1D | 134.68 / 19.95 · 64/64 | 137.58 / 21.86 · 64/64 | 122.36 / 20.03 · 64/64 |
| Extract 6/s, 3P/1D | 519.02 / 16.40 · 64/64 | 518.36 / 17.46 · 64/64 | 456.21 / 16.58 · 64/64 |
| Azure conversation, 2P/2D | 172.25 / 15.01 · 59/64 | 172.52 / 14.72 · 59/64 | 158.10 / 15.13 · 59/64 |
| Azure code, 2P/2D | 628.56 / 17.62 · 22/48 | 627.61 / 17.25 · 22/48 | 552.53 / 17.07 · 23/48 |
| Chat 28/s, 2P/2D | 171.37 / 20.99 · 1908/2000 | 169.65 / 21.08 · 1912/2000 | 137.02 / 21.00 · 1992/2000 |

The native grouped decoder reduced p90 TPOT on the first Azure conversation and code replays by 0.29 and 0.37 ms, respectively. It gained no joint passes on either trace.

At 28/s, p90 arrival-to-prefill-start fell from 78.30 to 49.36 ms and p90 prefill execution from 104.18 to 95.43 ms. All failures in this run exceeded TTFT. On a second replay of the same 28/s seed, joint passes were **1,911/2,000** and **1,992/2,000** for the previous and selected engines. Azure code repeated at 22/48 and 23/48.

Across the 12 primary workloads, the selected engine completed all 2,696 requests. It matched the previous engine on 2,693 first tokens and 2,237 full greedy sequences. Serving can change which requests share a batch. The bitwise prefill comparison holds shape and inputs fixed. [All workloads and repeats](https://github.com/gabrielkmbo/dynamic-disagg/pull/1)

On the GPU VM, the measured checkouts, runner, raw request logs and kernel experiment bundle are under `/home/team2/gabe/benchmarks/native-kernels-mSurC0Fl`. Run this command from that directory to replay a matched case.

```bash
/home/team2/kvplace/.venv/bin/python run_matrix.py \
  control:chat1234:my_chat native:chat1234:my_chat final:chat1234:my_chat
```

### TPU Pallas kernel comparison

On v6e, prefill uses ordinary grouped-query SplashAttention when the padded sequence fills a 512-row query tile. Otherwise it packs the four query heads that share a KV head into the query axis. Each packed query keeps its original token position for causal masking. The same rule serves every prompt and batch size. [Engine](../../backends/tpu/engine.py)

| Operation | Paired measurements on one v6e | Decision |
|---|---|---|
| Full 36-layer prefill | B4×722 **97.49 → 82.87 ms**, B64×722 **1,880.16 → 1,686.16 ms**, B1×4,000 **240.26 → 152.10 ms**. B1×127 measured 14.46 → 14.55 ms. | Use the new Splash tile layout. |
| Decode attention and KV append | At B4×722 a custom Pallas contiguous GQA kernel plus an aliased KV append took **17.72 ms** per step vs **18.24 ms** for XLA. At B64×722 it took **60.06 vs 64.05 ms**. Adding it to tiled prefill produced no additional joint passes in the original four-chip workloads. | Keep XLA decode. |
| QKV, output, gate/up and down GEMMs | XLA beat both Pallas matmul tilings in all 16 prefill-sized projection cases. | Keep XLA GEMMs. |
| Dense gated MLP | At 768 prefill rows the full MLP took **0.494 ms** with XLA and **0.649 ms** with Pallas. The fused Pallas gate/up candidate increased a B4×722 full decode step from **17.33 to 30.02 ms**. | Keep the XLA SwiGLU path. |

These four-chip replays use the same weights, prompts, arrivals, output lengths, KV transfer and replica scheduling in both versions. Each cell gives marginal p90 TTFT / TPOT in ms. Joint passes use the workload's original thresholds. One-output requests have no TPOT.

| Workload | Placement | Previous JAX engine | New prefill | Joint passes, previous → new |
|---|---|---:|---:|---:|
| Mixed trace, 8 requests | 4 colocated | 16.51 / 15.37 | 16.37 / 15.19 | 8 → 8 of 8 |
| Mixed trace, 8 requests | 1P/3D | 30.91 / 14.94 | 30.75 / 14.81 | 8 → 8 of 8 |
| Chat, 4 every 0.95 s | 4 colocated | 98.61 / 18.49 | 84.02 / 18.49 | 36 → 36 of 36 |
| Chat, 4 every 0.95 s | 1P/3D | 98.40 / 23.78 | 83.91 / 23.80 | 36 → 36 of 36 |
| Chat, 4 every 0.55 s | 4 colocated | 3,871.51 / 18.47 | 3,835.02 / 18.47 | 16 → 16 of 64 |
| Chat, 4 every 0.55 s | 1P/3D | 1,725.42 / 51.45 | 1,696.20 / 51.57 | 44 → 44 of 64 |
| Rerank, 4,000 → 1 | 1P/3D | 568.95 / — | 307.19 / — | 32 → 32 of 32 |
| Azure conversation | 2P/2D | 18,390.84 / 178.26 | 18,300.85 / 178.65 | 22 → 23 of 64 |
| Azure code | 2P/2D | 2,000.17 / 209.34 | 635.73 / 177.23 | 8 → 24 of 48 |

In the Azure code pair, p90 prefill execution fell from 854.8 to 381.9 ms and p90 queueing from 1,529.0 to 337.3 ms. All eight requests that passed previously still passed, and another 16 met both thresholds. With the run order reversed, Azure code again passed **8/48 → 24/48** (2,000.83 / 209.28 → 635.71 / 177.00 ms). Azure conversation repeated at **22/64 → 23/64**. On a second B4 chat replay at 0.95 s, colocated TTFT was 98.62 → 84.03 ms and 1P/3D TTFT was 98.50 → 83.92 ms. Both passed 36/36 again.

Across the 12 trace workloads, all 2,696 complete output sequences matched the old engine. At 28 chat requests/s with 2P/2D, both passed **8/2,000**. The 2,000 arrivals spanned 72.4 s, while each TPU replay took about 45 minutes to drain. This trace path decodes one request at a time on each replica. p90 TTFT was **39.34 → 39.30 minutes** and TPOT was **58.74 → 58.66 ms**. [Full TPU results and repeats](https://github.com/gabrielkmbo/dynamic-disagg/pull/1)

The full logits and KV matched bitwise at B4×722, B64×722 and B1×4,000. A ragged B3×1,073 holdout matched KV and first-token IDs with a small logit difference. At two tile boundaries, decode from transferred KV matched independent full-prefill top tokens for all eight rows. The TPU also resumed the A100's 737,280-byte KV fixture with tokens `264, 3146, 304`.

On the TPU VM, `/home/team2/gabe/results/tpu/pallas-review-SdvPtswq` contains the raw request records, paired engine sources, XProf capture and `tpu-pallas-kernel-experiments.zip` with the candidate kernels and single-chip timings. In that directory, run the following to reproduce the old and new four-chip chat measurements with a fresh output tag.

```bash
/home/team2/gabe/.tpu-venv/bin/python run_suite.py \
  control:moderate:my_chat hybrid:moderate:my_chat
```

### Selecting the A100 decode kernel

The frozen rule uses grouped attention when the CUDA graph’s padded row count multiplied by the number of KV heads fits within four groups per GPU streaming multiprocessor. Larger graphs use paged FlashAttention-2. The grouped kernel stops its 64-token loop at each request’s valid length. Pools that can use both kernels hold one copy of KV in token-major pages. The choice depends only on graph geometry and hardware. [Measured implementation](https://github.com/gabrielkmbo/dynamic-disagg/commit/89b03315e6b04d053d8a3c0880131234bfbf5e00)

We compared the exact Experiment 01 revision (`4ba8799`), the previous paged-only revision (`f20f3d9`) and the updated engine. In a 12-shape crossover on four A100s, 32 active rows with 2,143-token prompts took **23.83 / 22.95 / 21.22 ms** per decode step, respectively. At 49 active rows and 1,001-token prompts the same engines took **24.13 / 19.90 / 19.91 ms**. These are medians of per-GPU warmed, full-model step medians.

We froze the rule and tested seven new shapes on three A100s, spanning 2–61 active rows and 251–1,507 prompt tokens. The update measured 0.1–7.2% faster than Experiment 01 on decode. It beat paged-only on five shapes by 2.4–10.0%. On the two larger graphs it selected the same paged kernel and differed by less than 0.005 ms. Experiment 01 retained a small advantage on some short prefills (35.16 vs 36.27 ms for one 273-token prompt) and on end-to-end extract TPOT (0.16 ms/token). Its automatic SDPA selection and grouped decode remain available together via `--engine gqa`.

### Matched four-A100 serving runs at `89b0331`

Cells give marginal p90 TTFT / TPOT in milliseconds. The final column counts offered requests meeting both fixed thresholds. Each row holds inputs, arrival policy, seed, placement, slot cap and NCCL channels fixed across engines. The two Azure rows use the exact Experiment 01 model and kernel sources in the newer driver to preserve recorded arrival offsets.

| Workload | Experiment 01 GQA | Previous paged-only | Updated default | Joint passes in each run |
|---|---:|---:|---:|---:|
| Chat, 8/s, 2P/2D | 71.28 / 15.00 | 71.36 / 15.91 | 71.00 / 14.93 | 64/64 |
| Summarize, 8/s, 3P/1D | 137.12 / 20.16 | 135.02 / 21.49 | 136.94 / 19.94 | 64/64 |
| Extract, 6/s, 3P/1D | 517.64 / 16.33 | 519.54 / 16.98 | 519.53 / 16.49 | 64/64 |
| Azure conversation, 2P/2D | 171.89 / 15.43 | 171.93 / 15.19 | 172.12 / 14.76 | 59/64 |
| Azure code, 2P/2D | 628.63 / 17.48 | 627.38 / 17.36 | 623.90 / 17.74 | 22/48 |

Seed 1234 used 16 slots per decoder for the assignment workloads, eight for Azure and four NCCL channels throughout this table. Chat and Azure used 203.4/97.2 ms SLOs. Summarize used 423.9/96.8 ms and extract used 1,086.5/97.3 ms. Across all three 8/s chat seeds, the updated 2P/2D engine passed **320/320** with p90 TPOT of **14.64–14.93 ms**, compared with **15.16–15.91 ms** on the paged-only rerun.

Azure code again passed 22/48 on a second run of both frozen revisions. The updated p90 TTFT/TPOT was 631.81/17.25 ms versus 626.01/17.36 ms paged-only, reversing the small timing differences in the table. Against the saved four-replica vLLM reference, the update's joint 90% bounds were 1.9–3.2% lower across the three chat seeds and Azure conversation, and 8.8% higher on Azure code.

At Experiment 01’s original high-load setting, Experiment 01 passed **1,912/2,000** (168.33 / 21.32 ms), paged-only passed **1,908/2,000** (170.52 / 20.99 ms) and the update passed **1,922/2,000** (167.36 / 20.90 ms). This is one paired seed at 28 chat requests/s. To repeat it in each checkout, source the GPU environment and run the following command. Use `--engine gqa` at `4ba8799` and `--engine flash2` at `f20f3d9` and `89b0331`.

```bash
NCCL_MAX_P2P_NCHANNELS=1 torchrun --standalone --nproc_per_node=4 -m scripts.run_experiment \
  --engine flash2 --prefill 0,1 --decode 2,3 --trace chat --rate 28 --seed 1234 \
  --n-requests 2000 --max-slots 96 --prefill-batch 2 --name chat28
```

The unchanged controls reproduced the saved joint pass counts in all 15 GPU, TPU and vLLM comparisons when counting chat seeds separately. On the eight-request mixed trace, colocated vLLM p90 TTFT moved from 53.17 to 45.23 ms. The colocated project engine measured 60.64/15.51 ms paged-only and 58.93/15.21 ms updated, with 8/8 passes in all runs. On TPU, 0.95-second chat cohorts again passed 36/36 in both placements. At 0.55 seconds the repeats passed 16/64 colocated and 44/64 at 1P/3D. Every TPU output digest matched the saved run.

The updated GPU matched all four HF prefill top tokens and 30/32 teacher-forced decode top tokens (maximum KL 0.00166). Against the paged-only rerun it matched the first token on all 560 requests across the eight A100 serving cases and the entire greedy sequence on 321/560. The serving comparisons fix the requested output length. Pin the engine revision for experiments that depend on generated text. The real GPU↔TPU cache fixture resumed with `264, 3146, 304` in both directions.

Raw runs on the project VMs are under `/home/team2/gabe/benchmarks/engine-review-4YmjH8UW/{old,frozen,updated}/results` on GPU and `/home/team2/gabe/results/tpu/engine-review-17eM6oPs` on TPU.

## Run from /home/team2/gabe/dynamic-disagg

The measured GPU environment uses PyTorch 2.13.0+cu132, Triton 3.7.1, vLLM 0.30.0’s FA2 wrapper and a Transformers 4.51.3 overlay. The native prefill extension requires a CUDA toolkit with `nvcc`, a C++ compiler and Ninja on the first run. The VM uses CUDA Toolkit 12.9. PyTorch caches the compiled extension across runs. The independent reference uses vLLM 0.33.0. The TPU uses JAX/jaxlib 0.7.1 and libtpu 0.0.20.

```bash
# GPU. Keep four NCCL channels for every placement and for --engine gqa comparisons.
export PATH="/home/team2/kvplace/.venv/bin:/usr/local/cuda/bin:$PATH"
export PYTHONPATH="$PWD:/home/team2/gabe/gpu-runtime"
export HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0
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

## Production comparison at the paged-only revision

These measurements used the paged-only `flash2` engine at `e970369`. Each pair is one **joint 90% TTFT / TPOT** operating point, in milliseconds. Scale the reference’s marginal p90 pair by the smallest common factor that covers 90% of offered requests in each arm. vLLM measures host-streamed token delivery and the project measures worker token readiness. Both exclude HTTP.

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
