# Disaggregation figures

The four-chip placement matrix uses the first ten arrivals from each of Jan’s committed traces. Each joint-90 latency pair covers the same nine of ten offered requests. A speedup of 2× means half the matched greedy latency. Jan’s fixed SLO separately counts requests meeting both original targets.

Frozen greedy emits the highest-scoring token from the target model at every step. The control reserves the same chips and uses the same prompts, arrival times, scheduler and token-release rule as its speculative partner. SD has a drafter propose several tokens for the target to check. SSD also predicts the next round while verification runs.

[Experiment report](README.md) · [Gimlet methods](guides/gimlet.md) · [GPU/TPU verifier methods](guides/native.md) · [SSD predictor trials](guides/ssd.md)

Set up the [CPU plotting environment](../../README.md#rebuild-a-published-result-on-cpu) and run the rebuild commands from this experiment directory. Each figure links to its scored data and source runs. For a ZIP, the path after the arrow names a member inside it. For example, `unzip -p runs/verification/a100-verifier.zip lt-serving/comparison.csv` prints the scores behind the four-A100 heatmap.

## Contents

| What are you looking for? | Annotated plots | Image folder |
|---|---|---|
| SD/SSD speedups over greedy on Jan’s A/B/C workloads | [Serving results](#section-1) | [serving](figures/serving/) |
| How verifier kernels, draft depth and predictor placement affect latency | [Verifier and SSD results](#section-2) | [verification](figures/verification/) |
| Gimlet’s March and November curves and our hardware comparisons | [Paper reproductions](#section-3) | [gimlet](figures/gimlet/) |
| Real GPU↔TPU transfers and simulated links | [Communication results](#section-4) | [communication](figures/communication/) |
| Absolute TTFT and TPOT, with placement-matched or standalone token checks | [Latency and token audits](#section-5) | [token-audits](figures/token-audits/) |

<a id="section-1"></a>

## Jan’s workloads and the measured serving controls

### K=5 across GPU and TPU verifier placements

Compare SD and SSD with greedy on the same four chips. Each figure reports measured coverage across A/B/C and marks token parity against both greedy references. [TTFT heatmap](figures/verification/k5-grid-ttft.png) · [TPOT heatmap](figures/verification/k5-grid-tpot.png) · [Scores, raw measurements and reproduction](guides/k5-grid.md)

### Four-A100 speedup with the five-token verifier

**Measured.** With grouped cuBLASLt verification, SSD had the lowest TTFT on A, B and C. It also had the lowest TPOT on A and B. Ordinary SD was slightly faster per token on C.

![Four-A100 speedup with the five-token verifier](figures/serving/jan-lt-greedy.png)

[A100 results and requests](runs/verification/a100-verifier.zip) → `lt-serving/comparison.csv` and the `lt-serving/A/`, `B/` and `C/` request logs.
Rebuild with [`python3 scripts/plot_archived.py verification`](scripts/plot_archived.py).

### TTFT speedup across all 24 placements

**Measured.** K=4. Above 1× favors speculation. B’s single 1.011× TTFT win reversed in both paired repeats. Every cell has a timed same-placement greedy control.

![TTFT speedup across all 24 placements](figures/serving/placement-speedup-ttft.png)

[Speedups and joint bounds](results/serving/placement-greedy-speedups.csv) · [SD/SSD requests](runs/token-audits/measured-requests.jsonl.gz) · [greedy controls and repeats](runs/serving/placement-greedy.zip) · [earlier controls](runs/verification/ablations.jsonl.gz) · [additional greedy runs](runs/verification/block-serving.zip).
Rebuild with [`python3 scripts/plot_speedups.py`](scripts/plot_speedups.py).

### TPOT speedup across all 24 placements

**Measured.** K=4. Greedy had lower TPOT than both speculative modes on all 144 comparisons. The slowest and fastest traces use the same ten-arrival scoring rule.

![TPOT speedup across all 24 placements](figures/serving/placement-speedup-tpot.png)

[Speedups and joint bounds](results/serving/placement-greedy-speedups.csv) · [SD/SSD requests](runs/token-audits/measured-requests.jsonl.gz) · [greedy controls and repeats](runs/serving/placement-greedy.zip) · [earlier controls](runs/verification/ablations.jsonl.gz) · [additional greedy runs](runs/verification/block-serving.zip).
Rebuild with [`python3 scripts/plot_speedups.py`](scripts/plot_speedups.py).

### How the serving scheduler changes the baseline

**Measured.** Colocated and disaggregated serving engines can batch or queue requests differently. For the effect of speculation alone, compare against frozen greedy with the same chip assignments and scheduler.

![How the serving scheduler changes the baseline](figures/serving/measured-baselines.png)

[Serving scores](results/serving/measured-baselines.csv) · [matched controls](results/serving/matched-baselines.csv) · [native P/D requests](runs/serving/native-pd-requests.jsonl.gz) · [greedy reference tokens](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/plot_baselines.py`](scripts/plot_baselines.py).

### Jan’s workload selection and the mixed runs

**Measured and modeled.** Jan’s curves show the offered rate at 90% joint attainment. The diamonds are individual mixed-placement trials with native compute and modeled links. An individual trial does not establish a saturation rate.

[Open page 1 of the original figure PDF](figures/serving/baseline-comparison.pdf#page=1)

[Plotted fixed-rate measurements](results/serving/fixed-rate-results.csv) · [Jan’s goodput curves](../04-workload-split-flash2/tpot26/goodput.csv) · [Jan’s serving runs](../04-workload-split-flash2/tpot26/serving.csv) · [saved request latencies](runs/serving/landings.csv.gz) · [source hashes](results/serving/landings-sources.csv).
Rebuild with [`python3 scripts/plot_workload_comparison.py`](scripts/plot_workload_comparison.py).

### Latency and fixed-SLO attainment at the selected rates

**Measured and modeled.** The B and C rates are 8.5 and 11.5 requests/s. A uses 5 requests/s and has the longest outputs. These fixed-SLO percentages answer a different question from the joint latency bounds.

[Open page 2 of the original figure PDF](figures/serving/baseline-comparison.pdf#page=2)

[Plotted fixed-rate measurements](results/serving/fixed-rate-results.csv) · [Jan’s goodput curves](../04-workload-split-flash2/tpot26/goodput.csv) · [Jan’s serving runs](../04-workload-split-flash2/tpot26/serving.csv) · [saved request latencies](runs/serving/landings.csv.gz) · [source hashes](results/serving/landings-sources.csv).
Rebuild with [`python3 scripts/plot_workload_comparison.py`](scripts/plot_workload_comparison.py).


<a id="section-2"></a>

## Verification, draft depth and SSD prediction

### CPU, A100 and v6e predictor placement

**Measured.** Each point compares K=4 SSD with the same placement’s A100-host CPU predictor. Left is faster. A uses split draft prefill on v6e. B and C use a whole v6e drafter. All 120 outputs matched.

![CPU, A100 and v6e predictor placement](figures/verification/ssd-predictor-placement.png)

[Predictor scores by placement](results/serving/matched-baselines.csv) · [CPU, GPU and TPU request records](runs/verification/ablations.jsonl.gz).
Rebuild with [`python3 scripts/plot_placement_details.py`](scripts/plot_placement_details.py).

### Earlier five-token verifier versus greedy

**Measured.** The earlier grouped implementation covered 50 scored comparisons. Its A100 and v6e kernels differ from the later cuBLASLt K=5 configuration.

![Earlier five-token verifier versus greedy](figures/verification/jan-verifier-vs-greedy.png)

[Earlier K=5 comparison scores](results/verification/jan-verifier-comparison.csv) · [A100 runs](runs/verification/a100-verifier.zip) (`jobs/`) · [v6e runs](runs/verification/tpu-verifier.zip) (`loaded/`).
Rebuild with [`python3 scripts/plot_archived.py verification`](scripts/plot_archived.py).

### Earlier grouped versus sequential verifier

**Measured.** Holding prompts, placement and draft depth fixed isolates the effect of checking several positions together. Every scored candidate is also compared with a placement-matched sequential implementation.

![Earlier grouped versus sequential verifier](figures/verification/jan-verifier-comparison.png)

[Earlier K=5 comparison scores](results/verification/jan-verifier-comparison.csv) · [A100 runs](runs/verification/a100-verifier.zip) (`jobs/`) · [v6e runs](runs/verification/tpu-verifier.zip) (`loaded/`).
Rebuild with [`python3 scripts/plot_archived.py verification`](scripts/plot_archived.py).

### First token-exact parallel verifier

**Measured.** The early block path made some TTFT improvements but no TPOT wins across its 48 loaded comparisons. The later grouped cuBLASLt verifier is shown in the first figure.

![First token-exact parallel verifier](figures/verification/block-speedup.png)

[Original block-verifier trials](runs/verification/block-serving.zip) → `scores.csv`, `frontiers.csv` and `requests/`.
Rebuild with [`python3 scripts/plot_archived.py verification`](scripts/plot_archived.py).

### Draft depth on the loaded A/B/C traces

**Measured.** With the sequential verifier, longer proposals saved round trips but increased draft work. On A, moving from one to forty proposals increased both joint latency thresholds.

![Draft depth on the loaded A/B/C traces](figures/verification/depth-sweep.png)

[Depth sweep scores](results/serving/matched-baselines.csv) · [per-depth proposals and timings](runs/verification/ablations.jsonl.gz).
Rebuild with [`python3 scripts/plot_baselines.py --depth-plot figures/verification/depth-sweep.png`](scripts/plot_baselines.py).


<a id="section-3"></a>

## Gimlet reproductions and hardware adaptations

### November whole versus split draft placement

**Measured.** An isolated 4,096-input, 512-output prompt. Across the VM link, splitting draft prefill pushed the first verified batch to about 10 s. Four v6e chips reached 1.93× TPOT speedup at K=8.

![November whole versus split draft placement](figures/gimlet/november-placements.png)

[Four-chip paper archive](runs/gimlet/paper-comparison.zip) → `paper-placement-speedups.csv` and `requests/november-*.jsonl.gz`.
Rebuild with [`python3 scripts/plot_placement_details.py`](scripts/plot_placement_details.py).

### March depth, verification cost and latency

**Measured and paper assumptions.** K=5, 10, 20 and 40 on the 8,192-input, 1,024-output prompt. Only K=5 has the new cuBLASLt verifier. Its all-A100 latency was 7.47 s, versus 18.23 s with a v6e drafter.

![March depth, verification cost and latency](figures/gimlet/march-depths.png)

[Four-chip paper archive](runs/gimlet/paper-comparison.zip) → `paper-four-requests.csv`, `paper-placement-speedups.csv`, `lt-k5/paper-four-requests.csv` and the original and `lt-k5/` request logs · [paper acceptance assumptions](results/gimlet/paper-results.csv).
Rebuild with [`python3 scripts/plot_archived.py gimlet`](scripts/plot_archived.py).

### March energy efficiency and per-user output rate

**Measured and paper reconstruction.** At approximately 205 output tokens/kJ, four-A100 K=5 SD delivered 148.86 tokens/s/user and target-only P/D delivered 69.87. The mixed runs have latency measurements only.

![March energy efficiency and per-user output rate](figures/gimlet/march-frontiers.png)

[Four-chip paper archive](runs/gimlet/paper-comparison.zip) → `reference/march-raster.csv`, `paper-four-traces.csv`, `lt-k5/paper-four-traces.csv` and board samples under `telemetry/` and `lt-k5/`.
Rebuild with [`python3 scripts/plot_archived.py gimlet`](scripts/plot_archived.py).

### Published March and November operating points

**Paper reconstruction.** March contributed 126 visible operating points. The November analytical reconstruction matches all 448 published interactivity values. The paper uses different models and accelerators.

![Published March and November operating points](figures/gimlet/gimlet-operating-points.png)

[Four-chip paper archive](runs/gimlet/paper-comparison.zip) → `reference/march-raster.csv` and `reference/november-svg.csv` · [original sources and assumptions](guides/gimlet.md).
Rebuild with [`python3 scripts/plot_archived.py gimlet`](scripts/plot_archived.py).

### What each emitted token costs

**Measured.** Stage timings separate draft compute, target verification and repeated proposal calls. The A100–v6e proposal RPC adds overhead on every remote round.

![What each emitted token costs](figures/gimlet/paper-token-costs.png)

[Four-chip paper archive](runs/gimlet/paper-comparison.zip) → `paper-four-requests.csv`, `paper-four-traces.csv` and per-request stage clocks under `requests/`.
Rebuild with [`python3 scripts/plot_archived.py gimlet`](scripts/plot_archived.py).

### Two Gimlet workloads on the four-chip adaptation

**Measured and paper reconstruction.** The original exact hardware adaptation compares greedy and ordinary SD on the two coding shapes. The later K=5 cuBLASLt results are in the March depth and efficiency figures.

![Two Gimlet workloads on the four-chip adaptation](figures/gimlet/paper-comparison.png)

[Four-chip paper archive](runs/gimlet/paper-comparison.zip) → `paper-comparison.csv`, `paper-four-traces.csv` and `requests/` · [article reconstruction](results/gimlet/paper-results.csv).
Rebuild with [`python3 scripts/plot_archived.py gimlet`](scripts/plot_archived.py).

### First target token versus first verified batch

**Measured.** The target may release one token as soon as prefill completes. The first verified batch also waits for drafting, verification and any handoff. The two release times can diverge considerably.

![First target token versus first verified batch](figures/gimlet/paper-release.png)

[Two-chip requests and round clocks](runs/gimlet/paper-controls.zip) (`14-C-paper-shapes/`) · [scored release times](runs/gimlet/paper-comparison.zip) → `reference/paper-release.csv`.
Rebuild with [`python3 scripts/plot_archived.py gimlet`](scripts/plot_archived.py).


<a id="section-4"></a>

## Communication, simulation and validation

### Does workload A benefit from sixteen real KV connections?

With TPU prefill and A100 decode, 46/900 requests beat both all-A100 bounds at 16 connections, compared with 22/900 at three. [Three-arm comparison](figures/communication/a16-serving.png) · [Data and method](README.md#workload-a-with-16-serving-connections)

[Scores](results/communication/a16-serving.csv) · [Request and transfer records](runs/communication/a16-serving.zip) · [Rebuild with `python3 scripts/a16_serving.py`](scripts/a16_serving.py).

### How much bandwidth did concurrent transfers get on the real ports?

The direct-TCP probe sent checksummed 81, 243 and 279 MiB caches across the two VM hosts. The serving comparison counts requests that beat both matched all-A100 latency bounds. [Measured bandwidth at 1–16 connections](figures/communication/parallel-ports.png) · [Physical A/B/C runs alongside the live simulator](figures/communication/real-vs-sim-ports.png) · [Receipts and rebuild command](README.md#concurrent-kv-transfers-on-the-real-tcp-ports)

[Raw port timings](runs/communication/parallel-ports.json.gz) · [Measured rates](results/communication/parallel-ports.csv) · [Rebuild with `python3 scripts/plot_parallel_kv.py`](scripts/plot_parallel_kv.py).

### Where does mixed serving beat all-A100 as bandwidth increases?

Andrew’s clock-adjusted simulator runs TPU prefill and A100 decode on Jan’s full A/B/C traces. The heatmap counts requests beating both all-A100 bounds. At 100 Gb/s A and B passed, while C reached 79.1%. [Bandwidth sweep heatmap](figures/communication/live-bandwidth.png) · [Individual requests at 100 Gb/s](figures/communication/live-bandwidth-100.png) · [Runs and method](README.md#bandwidth-sweep-in-andrews-live-simulator)

[Per-request archive](runs/communication/live-bandwidth.zip) · [Sweep scores](results/communication/live-bandwidth.csv) · [Rebuild with `python3 scripts/live_bandwidth.py --score runs/communication/live-bandwidth.zip`](scripts/live_bandwidth.py).

### Does a faster KV link change which placement wins?

Cross-region direct TCP improved TTFT over SSH on A/B/C. The closest mixed result in Andrew’s concurrent same-zone simulation was A, where 785/900 requests beat both all-A100 bounds and 810 were needed. [Joint attainment heatmap](figures/communication/zone-transport.png) · [TTFT and TPOT heatmaps](figures/communication/zone-latencies.png) · [Shared-bandwidth sweep](figures/communication/zone-bandwidth.png) · [Runs and method](README.md#same-zone-versus-cross-region-tcp-and-ssh)

[Measured and modeled inputs](runs/communication/zone-transport.zip) · [Scores](results/communication/zone-transport.csv) · [Rebuild with `python3 scripts/zone_transport.py`](scripts/zone_transport.py).

### Can TPU prefill improve full-trace A100 serving?

The comparison holds the four-chip split fixed on each of Jan’s workloads. Filled markers show physical runs. Open diamonds use the shared 100 Gb/s simulation. Ratios compare the two measured systems within each workload. [Request records, bounds and method](README.md#tpu-prefill-to-a100-decode-on-the-real-vm-link)

![Jan’s workloads on all-A100 and mixed placements](figures/communication/physical-pd.png)

[Physical P/D comparison](results/communication/physical-pd-scores.csv) · [request and KV transfer logs](runs/communication/physical-pd.zip) · [simulation inputs](runs/communication/pd-profiles.json.gz) · [simulated bounds](results/communication/pd-scores.csv).
Rebuild with [`python3 scripts/plot_physical_pd.py rebuild`](scripts/plot_physical_pd.py).

### Does compute-plus-link replay predict live latency?

**Measured versus replay.** Both latency predictions were within 20% of live timings in 40/40 mixed A configurations, 37/40 B and 38/40 C.

![Does compute-plus-link replay predict live latency?](figures/communication/replay-validation.png)

[Predicted and observed latencies](results/communication/matched-replay.csv.gz) · [physical requests](runs/token-audits/measured-requests.jsonl.gz) · [link probes](runs/communication/serving-link.jsonl) · [compute profiles](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/matched_replay.py --validation-plot figures/communication/replay-validation.png`](scripts/matched_replay.py).

### Sensitivity to KV link latency and bandwidth

**Simulation with calibrated links.** TCP uses loopback measurements. Cloud uses a fit to the private GPU–TPU path. The 100 Gb/s fabric is a modeled RDMA scenario. The link can dominate when long prompts produce large KV handoffs.

![Sensitivity to KV link latency and bandwidth](figures/communication/transport-comparison.png)

[Modeled P/D scores](results/communication/pd-scores.csv) · [measured controls](results/serving/landings-scores.csv) · [compute profiles](runs/communication/pd-profiles.json.gz) · [link calibration](results/communication/links.csv) · [cloud probe samples](runs/communication/cloud-link.jsonl).
Rebuild with [`python3 scripts/plot_links.py`](scripts/plot_links.py).

### Frozen serving and speculative trace replay

**Measured and simulated.** This comparison includes longer traces and batch-one replays. The legend distinguishes live points from modeled serving runs. The placement speedup matrices use physical ten-request experiments.

![Frozen serving and speculative trace replay](figures/communication/joint-attainment.png)

[Serving replay](results/communication/exact-serving.csv) · [frozen controls](results/serving/landings-scores.csv) · [P/D scores](results/communication/pd-scores.csv) · [isolated token and timing records](runs/token-audits/exact-native.jsonl.gz) · [isolated scores](results/token-audits/exact-native-scores.csv).
Rebuild with [`python3 scripts/plot_joint.py`](scripts/plot_joint.py).

### Full-trace TTFT placement predictions

**Simulation.** A/B/C use 900/510/690 arrivals and an assumed 100 Gb/s inter-node link. Color ranks placements within each workload. The selected TTFT point has a companion TPOT bound.

![Full-trace TTFT placement predictions](figures/communication/gimlet-ttft.png)

[Plotted matrix cells](results/communication/gimlet-matrix.csv) · [full simulated frontiers](results/communication/exact-frontiers.csv.gz) · [measured kernel and acceptance inputs](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/plot_joint.py`](scripts/plot_joint.py).

### Full-trace TPOT placement predictions

**Simulation.** The TPOT optimum can select a different mode or threshold pair from the TTFT optimum. Asterisks denote placements whose modeled acceptance comes from another mapping.

![Full-trace TPOT placement predictions](figures/communication/gimlet-tpot.png)

[Plotted matrix cells](results/communication/gimlet-matrix.csv) · [full simulated frontiers](results/communication/exact-frontiers.csv.gz) · [measured kernel and acceptance inputs](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/plot_joint.py`](scripts/plot_joint.py).


<a id="section-5"></a>

## Absolute latencies and token audits

### Absolute TTFT against placement-matched tokens

**Measured.** Absolute first-token latency for SD and SSD on each placement. A marker identifies differences against a standalone verifier. All 1,440 outputs matched their own placement’s greedy control.

![Absolute TTFT against placement-matched tokens](figures/token-audits/measured-placement-ttft.png)

[Placement-matched scores](results/token-audits/measured-placement-serving.csv) · [frontiers](results/token-audits/measured-placement-frontiers.csv.gz) · [placement controls](runs/verification/ablations.jsonl.gz) · [physical requests](runs/token-audits/measured-requests.jsonl.gz).
Rebuild with [`python3 scripts/plot_measured.py --placement-ar runs/verification/ablations.jsonl.gz`](scripts/plot_measured.py).

### Absolute TPOT against placement-matched tokens

**Measured.** Both modes are reported separately. Cross-backend prefill can change target KV values and therefore the token sequence even with drafting disabled.

![Absolute TPOT against placement-matched tokens](figures/token-audits/measured-placement-tpot.png)

[Placement-matched scores](results/token-audits/measured-placement-serving.csv) · [frontiers](results/token-audits/measured-placement-frontiers.csv.gz) · [placement controls](runs/verification/ablations.jsonl.gz) · [physical requests](runs/token-audits/measured-requests.jsonl.gz).
Rebuild with [`python3 scripts/plot_measured.py --placement-ar runs/verification/ablations.jsonl.gz`](scripts/plot_measured.py).

### TTFT with standalone-verifier token filtering

**Measured.** Use this stricter view when the output must also match greedy running entirely on the verifier backend. Mismatching cells show their exact-token coverage.

![TTFT with standalone-verifier token filtering](figures/token-audits/measured-full-ttft.png)

[Serving scores](results/token-audits/measured-serving.csv) · [frontiers](results/token-audits/measured-frontiers.csv.gz) · [physical requests](runs/token-audits/measured-requests.jsonl.gz) · [standalone reference](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/plot_measured.py --full`](scripts/plot_measured.py).

### TPOT with standalone-verifier token filtering

**Measured.** Across all placements, 1,068 of 1,440 outputs also matched the independent native verifier. Moving prefill between BF16 implementations accounts for the additional divergences.

![TPOT with standalone-verifier token filtering](figures/token-audits/measured-full-tpot.png)

[Serving scores](results/token-audits/measured-serving.csv) · [frontiers](results/token-audits/measured-frontiers.csv.gz) · [physical requests](runs/token-audits/measured-requests.jsonl.gz) · [standalone reference](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/plot_measured.py --full`](scripts/plot_measured.py).

### Homogeneous GPU and TPU TTFT

**Measured.** The homogeneous subset compares whole and split drafter layouts for each workload on four identical chips.

![Homogeneous GPU and TPU TTFT](figures/token-audits/measured-ttft.png)

[Serving scores](results/token-audits/measured-serving.csv) · [frontiers](results/token-audits/measured-frontiers.csv.gz) · [physical requests](runs/token-audits/measured-requests.jsonl.gz) · [standalone reference](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/plot_measured.py`](scripts/plot_measured.py).

### Homogeneous GPU and TPU TPOT

**Measured.** The homogeneous subset gives absolute per-token latency in milliseconds. Comparisons with greedy are in the two placement speedup heatmaps.

![Homogeneous GPU and TPU TPOT](figures/token-audits/measured-tpot.png)

[Serving scores](results/token-audits/measured-serving.csv) · [frontiers](results/token-audits/measured-frontiers.csv.gz) · [physical requests](runs/token-audits/measured-requests.jsonl.gz) · [standalone reference](runs/token-audits/exact-native.jsonl.gz).
Rebuild with [`python3 scripts/plot_measured.py`](scripts/plot_measured.py).

### Isolated v6e token-correct controls

**Measured.** These isolated physical requests remove serving-queue delay. Their latency pairs cover the matched prompt set used in this control.

[Open page 2 of the original figure PDF](figures/communication/joint-attainment.pdf#page=2)

[Serving replay](results/communication/exact-serving.csv) · [frozen controls](results/serving/landings-scores.csv) · [P/D scores](results/communication/pd-scores.csv) · [isolated token and timing records](runs/token-audits/exact-native.jsonl.gz) · [isolated scores](results/token-audits/exact-native-scores.csv).
Rebuild with [`python3 scripts/plot_joint.py`](scripts/plot_joint.py).

### Isolated A100 token-correct controls

**Measured.** These two-device prompt-level controls isolate draft and verification cost before accounting for a stream of arrivals.

[Open page 3 of the original figure PDF](figures/communication/joint-attainment.pdf#page=3)

[Serving replay](results/communication/exact-serving.csv) · [frozen controls](results/serving/landings-scores.csv) · [P/D scores](results/communication/pd-scores.csv) · [isolated token and timing records](runs/token-audits/exact-native.jsonl.gz) · [isolated scores](results/token-audits/exact-native-scores.csv).
Rebuild with [`python3 scripts/plot_joint.py`](scripts/plot_joint.py).
