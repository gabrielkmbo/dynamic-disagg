# dynamic-disagg

Prefill/decode disaggregation experiments on four A100-SXM4 40 GB GPUs and a four-chip TPU v6e slice.

The [frozen baseline](experiments/03-frozen-baseline/README.md) documents the
GPU and TPU kernels, KV handoff checks, profiler commands and four-A100 vLLM comparison.

Built from the completed CS349E assignment 2 system at
`gabrielkmbo/cs349e-assignment2` commit `dadb391`. The Poisson workloads,
Qwen3-8B BF16 weights, output lengths, and SLOs stay fixed. The main matrix
keeps the assignment's slot limits; capacity ablations are labeled separately.
Every layout uses four full model replicas: colocated, 1P/3D, 2P/2D, or 3P/1D.

The first experiment adds stable KV slots, grouped decode attention, fused
operations, CUDA graphs, and prefill scheduling options. Code is in `system/`,
NCCL transport in `transfer.py`, and entry points in `scripts/`.
[Experiment notes](experiments/01-decode/README.md) explain the design and sources;
[measurements](experiments/01-decode/results.md) contain the results and graphs.

## Run

Install `requirements.txt` in a virtual environment. The model must be available
through Hugging Face or its local cache.

```bash
# Original assignment engine, four colocated replicas.
OMP_NUM_THREADS=1 NCCL_NET=Socket torchrun --nproc_per_node=4 \
  -m scripts.run_experiment --colocated 0,1,2,3 --engine hf \
  --trace chat --rate 6 --n-requests 300

# Tuned 2P/2D chat; reuse loaded workers across arrival rates.
OMP_NUM_THREADS=1 NCCL_NET=Socket torchrun --nproc_per_node=4 \
  -m scripts.run_experiment --prefill 0,1 --decode 2,3 --engine gqa \
  --trace chat --rates 24 26 28 --prefill-batch 2 --n-requests 2000 \
  --name rerun_chat_2p2d

# All four layouts and all three workloads, then rebuild figures.
python -m scripts.sweep --engine gqa --label rerun
python -m scripts.plot
# Rebuild figures from the measurements committed in this repository.
python -m scripts.plot --from-csv
```

The traces are chat (722/185 input/output tokens), summarize (1651/90), and
extract (4000/25). Goodput is the offered arrival rate at 90% joint TTFT and
mean-TPOT attainment. Longer runs repeat the trace's shape metadata and retain
new seeded prompts and Poisson arrivals. Raw runs stay in the ignored
`results/` directory; compact measurements and figures are saved with the code.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.check_engine --engine gqa
CUDA_VISIBLE_DEVICES=0 python -m scripts.bench_decode --trace chat
NCCL_NET=Socket torchrun --nproc_per_node=2 -m autograder.autograde
```
