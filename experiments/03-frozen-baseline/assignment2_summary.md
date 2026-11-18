# Assignment 2 experiment summary

The sweep includes 126 complete 300-request runs (120 planned, plus extensions).

The 3× TPOT scenario keeps the original 3× TTFT target and changes
TPOT from 2× to 3× the trace's single-request decode latency.
Attainment always uses every dispatched request in the denominator.
Goodput numbers are linear estimates between the two measured rates
straddling 90%. Bounds mean that the crossing is still outside the sweep.

## Chat

| Topology | Default goodput (req/s) | 3× TPOT goodput (req/s) |
|---|---:|---:|
| Colocated 4 GPUs | 7.74 | 17.41 |
| 1P + 3D | 6.76 | 6.81 |
| 2P + 2D | 3.92 | 5.38 |
| 3P + 1D | 1.76 | 2.34 |

## Summarize

| Topology | Default goodput (req/s) | 3× TPOT goodput (req/s) |
|---|---:|---:|
| Colocated 4 GPUs | 5.91 | 7.38 |
| 1P + 3D | 3.64 | 3.64 |
| 2P + 2D | 4.34 | 5.09 |
| 3P + 1D | 2.00 | 2.08 |

## Extract

| Topology | Default goodput (req/s) | 3× TPOT goodput (req/s) |
|---|---:|---:|
| Colocated 4 GPUs | 3.56 | 4.61 |
| 1P + 3D | 1.55 | 1.55 |
| 2P + 2D | 4.37 | 4.37 |
| 3P + 1D | 2.47 | 2.87 |

[Original Assignment 2 plots](https://github.com/gabrielkmbo/cs349e-assignment2/tree/main/figures)
