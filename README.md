# dynamic-disagg

Experiments in prefill/decode disaggregation on four A100-SXM4 40 GB GPUs or four TPU v6e chips. The [frozen baseline guide](experiments/03-frozen-baseline/README.md) covers both engines, KV handoff, matched serving results and reproduction commands.

## Reproduce the original baseline

Create a virtual environment with `requirements.txt`, then run:

```bash
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --engine hf --colocated 0,1,2,3 --trace chat --rate 6 --n-requests 300
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --engine hf --prefill 0,1 --decode 2,3 --trace chat --rate 6 --n-requests 300
```
