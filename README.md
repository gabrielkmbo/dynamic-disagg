# dynamic-disagg

Experiments in prefill/decode disaggregation on four A100-SXM4 40 GB GPUs or four TPU v6e chips. The [frozen baseline guide](experiments/03-frozen-baseline/README.md) covers both engines, KV handoff, matched serving results and reproduction commands.

## Experiment results

| Study | Where to start |
|---|---|
| GPU and TPU engines, kernels, and KV handoff | [Frozen baseline guide](experiments/03-frozen-baseline/README.md) |
| Workload shapes, offered rates, and SLOs | [Jan’s four-A100 workload study](experiments/04-workload-split-flash2/results.md) |
| Whole and split drafting, SD/SSD placement, and mixed serving | [Experiment report](experiments/05-spec-disaggregation/README.md) · [Figures, raw data, and rebuild commands](experiments/05-spec-disaggregation/figures.md) |
| TPU prefill and A100 decode over real TCP | [Full-trace A/B/C comparison](experiments/05-spec-disaggregation/README.md#same-zone-versus-cross-region-tcp-and-ssh) · [Workload A with 16 streams](experiments/05-spec-disaggregation/README.md#workload-a-with-16-serving-connections) |

## Rebuild a published result on CPU

From the repository root, create a plotting environment (tested with Python 3.14). This example reads the archived requests and KV receipts, checks their hashes, and writes one CSV and one figure.

```bash
python3 -m venv .venv-plots
. .venv-plots/bin/activate
python -m pip install numpy==2.4.2 matplotlib==3.10.8
cd experiments/05-spec-disaggregation
python scripts/a16_serving.py --out reproduced
```

Open `reproduced/a16-serving.png`. In `reproduced/a16-serving.csv`, the 16-stream mixed run should give **3,165.24 ms TTFT and 30.098 ms/token TPOT** for the same 810 of 900 requests. Only 46 of 900 beat both all-A100 bounds. The [figure gallery](experiments/05-spec-disaggregation/figures.md) links each chart to its rebuild command, score table, and source data. To collect new measurements, use the hardware setup in the [frozen baseline guide](experiments/03-frozen-baseline/README.md).

## Workloads for new experiments

Use `--workload A`, `B`, or `C` to compare placements and links. These presets reuse Jan's committed traces and read their SLOs from the [26 ms serving results](experiments/04-workload-split-flash2/tpot26/serving.csv). The offered rates below are Jan's selections. Each run uses seeded Poisson arrivals (1234) and scores the fraction of offered requests meeting **both** limits. The reference target is 90%.

| Workload | Input / output tokens | Requests/s | Requests | TTFT limit | TPOT limit |
|---|---:|---:|---:|---:|---:|
| A | 576 / 1,472 | 5 | 900 | 170.89 ms | 26 ms |
| B | 1,728 / 320 | 8.5 | 510 | 443.23 ms | 26 ms |
| C | 1,984 / 64 | 11.5 | 690 | 508.68 ms | 26 ms |

Compare new measurements with [Jan's four-A100 rate sweep](experiments/04-workload-split-flash2/tpot26/goodput.csv). `last_pass_rate` is a measured passing rate. `goodput_rps` interpolates the 90% crossing. The sweep brackets C's selected rate. Keep the traces, arrival seed and SLOs fixed for hardware comparisons.

From the repository root, reproduce A on four A100s (1P/3D), or collect the timings for a calculator experiment:

```bash
NCCL_NET=Socket NCCL_MAX_P2P_NCHANNELS=4 torchrun --standalone --nproc_per_node=4 \
  -m scripts.run_experiment --workload A --engine flash2 --prefill 0 --decode 1,2,3 --name jan_a_1p3d
python -m sim.measure prefill --workload B --out results/b_prefill.jsonl
python -m sim.measure decode --workload B --out results/b_decode.jsonl
python -m sim.calc --workload B --prefill results/b_prefill.jsonl --decode results/b_decode.jsonl \
  --intra 674 0.145 --name jan_b_calc_1p1d
```

Jan's A100 reference used 64 decode slots and four NCCL channels. For TPU decode, choose a slot count that fits the chip and pass the same `--max-slots` value to the measurement and calculator or to both hosts of the simulator. Pure TPU replay retains its per-replica scheduler. [Cross-host simulator](docs/kv-sim/DESIGN.md) · [Calculator](docs/kv-sim/CALCULATOR.md)

## Reproduce the original baseline

Create a virtual environment with `requirements.txt`, then run:

```bash
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --engine hf --colocated 0,1,2,3 --trace chat --rate 6 --n-requests 300
NCCL_NET=Socket torchrun --nproc_per_node=4 -m scripts.run_experiment \
  --engine hf --prefill 0,1 --decode 2,3 --trace chat --rate 6 --n-requests 300
```
