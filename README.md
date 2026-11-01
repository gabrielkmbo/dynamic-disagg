# dynamic-disagg

Experiments in prefill/decode disaggregation on four A100-SXM4 40 GB GPUs.

The initial foundation is the completed CS349E assignment 2 serving system,
from `gabrielkmbo/cs349e-assignment2` commit `dadb391`. The controller,
Poisson workloads, Qwen3-8B BF16 model, SLOs, and asynchronous NCCL KV transfer
are retained so implementation optimizations can be measured independently.

Code lives in `system/`, transport in `transfer.py`, runnable entry points in
`scripts/`, and experiment notes/results in `experiments/01-decode/`.

## Reproduce the original baseline

Create a virtual environment with `requirements.txt`, then run:

```bash
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --colocated 0,1,2,3 --trace chat --rate 6 --n-requests 300
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --prefill 0,1 --decode 2,3 --trace chat --rate 6 --n-requests 300
```

All layouts use four full model replicas: colocated, 1P/3D, 2P/2D, 3P/1D.
The three traces are chat (722/185 input/output tokens), summarize (1651/90),
and extract (4000/25). Default SLOs stay fixed at the assignment values.
Goodput is the offered request rate supported at 90% joint TTFT/TPOT attainment.
