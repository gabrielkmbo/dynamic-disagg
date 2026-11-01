# Measured results

Goodput below is the interpolated arrival rate at 90% joint TTFT/TPOT attainment.
`>=` and `<` are measured bounds, not extrapolated crossings.
Each new point uses 300 requests. Main curves use seed 1234; repeats are in serving.csv.

| Workload | Layout | Assignment 2 historical | Optimized, whole prefill |
|---|---|---:|---:|
| chat | 4 colocated | ~7.74 | >=40.00 |
| chat | 1P / 3D | ~6.76 | ~8.18 |
| chat | 2P / 2D | ~3.92 | ~24.78 |
| chat | 3P / 1D | ~1.76 | ~17.54 |
| summarize | 4 colocated | ~5.91 | >=22.00 |
| summarize | 1P / 3D | ~3.64 | <6.00 |
| summarize | 2P / 2D | ~4.34 | ~13.24 |
| summarize | 3P / 1D | ~2.00 | ~18.66 |
| extract | 4 colocated | ~3.56 | ~8.27 |
| extract | 1P / 3D | ~1.55 | <4.00 |
| extract | 2P / 2D | ~4.37 | ~4.38 |
| extract | 3P / 1D | ~2.47 | ~8.21 |

![Serving curves](serving.png)

Historical and fresh measurements are kept separate. These curves are finite-trace
results, not an infinite-horizon stability guarantee. Transfer duration includes
queueing and polling; it is not isolated NVLink wire time.
