# Experiment scripts

To reproduce a particular chart, open the [figure gallery](../figures.md). Each chart lists its command and inputs. Run commands from the [experiment directory](../README.md).

| Task | Scripts |
|---|---|
| Compare Jan’s workloads and serving baselines | [Workload selection and fixed-rate PDF](plot_workload_comparison.py), [native and pinned baselines](plot_baselines.py), [speedups over greedy](plot_speedups.py) |
| Plot verification and Gimlet results | [Archived verifier and paper plots](plot_archived.py), [November and SSD predictor placements](plot_placement_details.py), [token-audited latency matrices](plot_measured.py) |
| Plot communication and replay results | [Physical P/D](plot_physical_pd.py), [link sensitivity](plot_links.py), [joint attainment and placement predictions](plot_joint.py), [replay validation](matched_replay.py) |
| Score requests and phase costs | [Joint SLOs](score.py), [native runs](native_results.py), [matched controls](ablation_results.py), [RPC costs](rpc_results.py), [link crossover](crossover_results.py) |
| Replay and model workloads | [P/D](pd_replay.py), [SD/SSD](spec_replay.py), [greedy-token checks](exact_replay.py), [predictor stages](ssd.py), [Gimlet’s published model](gimlet.py) |
| Run serving experiments | [Homogeneous four-chip serving](physical_serving.py), [mixed GPU/TPU serving](mixed_serving.py), [physical P/D](physical_pd.py), [paper workloads](paper_serving.py), [four-chip controls](four_chip.py) |
| Measure compute | [GPU SD](native_sd.py), [TPU SD](native_tpu.py), [cross-host drafting](native_cross.py), [GPU](exact_gpu.py) and [TPU](exact_tpu.py) token checks, [decode profiling](profile_decode.py) |
| Rebuild real-port and simulated-link comparisons | [16-stream workload A](a16_serving.py), [concurrent port capacity](plot_parallel_kv.py), [live bandwidth sweep](live_bandwidth.py), [zonal transport](zone_transport.py) |
| Measure transfers | [Concurrent KV transfers](parallel_kv.py), [single-stream port probe](zone_probe.py), [cloud link probes](link_probe.py), [TCP loopback](loopback.py), [KV integrity](kv_integrity.py), [frame ordering](bulk_order.py), [link model](transport.py) |
| Inspect shared implementations | [Frozen GPU target](frozen_gpu.py), [grouped TPU verifier](grouped_verify.py), [next-round predictor](light_predictor.py), [exported data paths](experiment_paths.py) |
