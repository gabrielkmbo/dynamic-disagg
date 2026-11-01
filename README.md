# dynamic-disagg

Experiments in prefill/decode disaggregation on four A100-SXM4 40 GB GPUs.

## Reproduce the original baseline

Create a virtual environment with `requirements.txt`, then run:

```bash
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --colocated 0,1,2,3 --trace chat --rate 6 --n-requests 300
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --prefill 0,1 --decode 2,3 --trace chat --rate 6 --n-requests 300
```
