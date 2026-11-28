# Disaggregation figures

The four-chip placement matrix uses the first ten arrivals from each of Jan’s committed traces. Each joint-90 latency pair covers the same nine of ten offered requests. A speedup of 2× means half the matched greedy latency. Jan’s fixed SLO separately counts requests meeting both original targets.

Frozen greedy emits the highest-scoring token from the target model at every step. The control reserves the same chips and uses the same prompts, arrival times, scheduler and token-release rule as its speculative partner. SD has a drafter propose several tokens for the target to check. SSD also predicts the next round while verification runs.

[Experiment handoff](README.md) · [Gimlet methods and raw results](gimlet.md) · [SSD predictor trials](ssd.md)

## Contents

- [Jan’s workloads and the measured serving controls](#section-1)
- [Verification, draft depth and SSD prediction](#section-2)
- [Gimlet reproductions and hardware adaptations](#section-3)
- [Communication, simulation and validation](#section-4)
- [Absolute latencies and token audits](#section-5)

<a id="section-1"></a>

## Jan’s workloads and the measured serving controls

### Four-A100 speedup with the five-token verifier

**Measured.** With grouped cuBLASLt verification, SSD had the lowest TTFT on A, B and C. It also had the lowest TPOT on A and B. Ordinary SD was slightly faster per token on C.

![Four-A100 speedup with the five-token verifier](jan-lt-greedy.png)

### TTFT speedup across all 24 placements

**Measured.** K=4. Above 1× favors speculation. B’s single 1.011× TTFT win reversed in both paired repeats. Every cell has a timed same-placement greedy control.

![TTFT speedup across all 24 placements](placement-speedup-ttft.png)

### TPOT speedup across all 24 placements

**Measured.** K=4. Greedy had lower TPOT than both speculative modes on all 144 comparisons. The slowest and fastest traces use the same ten-arrival scoring rule.

![TPOT speedup across all 24 placements](placement-speedup-tpot.png)

### How the serving scheduler changes the baseline

**Measured.** Colocated and disaggregated serving engines can batch or queue requests differently. For the effect of speculation alone, compare against frozen greedy with the same chip assignments and scheduler.

![How the serving scheduler changes the baseline](measured-baselines.png)

### Jan’s workload selection and the mixed runs

**Measured and modeled.** Jan’s curves show the offered rate at 90% joint attainment. The diamonds are individual mixed-placement trials with native compute and modeled links. An individual trial does not establish a saturation rate.

[Open page 1 of the original figure PDF](baseline-comparison.pdf#page=1)

### Latency and fixed-SLO attainment at the selected rates

**Measured and modeled.** The B and C rates are 8.5 and 11.5 requests/s. A uses 5 requests/s and has the longest outputs. These fixed-SLO percentages answer a different question from the joint latency bounds.

[Open page 2 of the original figure PDF](baseline-comparison.pdf#page=2)


<a id="section-2"></a>

## Verification, draft depth and SSD prediction

### CPU, A100 and v6e predictor placement

**Measured.** Each point compares K=4 SSD with the same placement’s A100-host CPU predictor. Left is faster. A uses split draft prefill on v6e. B and C use a whole v6e drafter. All 120 outputs matched.

![CPU, A100 and v6e predictor placement](ssd-predictor-placement.png)

### Earlier five-token verifier versus greedy

**Measured.** The earlier grouped implementation covered 50 scored comparisons. Its A100 and v6e kernels differ from the later cuBLASLt K=5 configuration.

![Earlier five-token verifier versus greedy](jan-verifier-vs-greedy.png)

### Earlier grouped versus sequential verifier

**Measured.** Holding prompts, placement and draft depth fixed isolates the effect of checking several positions together. Every scored candidate is also compared with a placement-matched sequential implementation.

![Earlier grouped versus sequential verifier](jan-verifier-comparison.png)

### First token-exact parallel verifier

**Measured.** The early block path made some TTFT improvements but no TPOT wins across its 48 loaded comparisons. The later grouped cuBLASLt verifier is shown in the first figure.

![First token-exact parallel verifier](block-speedup.png)

### Draft depth on the loaded A/B/C traces

**Measured.** With the sequential verifier, longer proposals saved round trips but increased draft work. On A, moving from one to forty proposals increased both joint latency thresholds.

![Draft depth on the loaded A/B/C traces](depth-sweep.png)


<a id="section-3"></a>

## Gimlet reproductions and hardware adaptations

### November whole versus split draft placement

**Measured.** An isolated 4,096-input, 512-output prompt. Across the VM link, splitting draft prefill pushed the first verified batch to about 10 s. Four v6e chips reached 1.93× TPOT speedup at K=8.

![November whole versus split draft placement](november-placements.png)

### March depth, verification cost and latency

**Measured and paper assumptions.** K=5, 10, 20 and 40 on the 8,192-input, 1,024-output prompt. Only K=5 has the new cuBLASLt verifier. Its all-A100 latency was 7.47 s, versus 18.23 s with a v6e drafter.

![March depth, verification cost and latency](march-depths.png)

### March energy efficiency and per-user output rate

**Measured and paper reconstruction.** At approximately 205 output tokens/kJ, four-A100 K=5 SD delivered 148.86 tokens/s/user and target-only P/D delivered 69.87. The mixed runs have latency measurements only.

![March energy efficiency and per-user output rate](march-frontiers.png)

### Published March and November operating points

**Paper reconstruction.** March contributed 126 visible operating points. The November analytical reconstruction matches all 448 published interactivity values. The paper uses different models and accelerators.

![Published March and November operating points](gimlet-operating-points.png)

### What each emitted token costs

**Measured.** Stage timings separate draft compute, target verification and repeated proposal calls. The A100–v6e proposal RPC adds overhead on every remote round.

![What each emitted token costs](paper-token-costs.png)

### Two Gimlet workloads on the four-chip adaptation

**Measured and paper reconstruction.** The original exact hardware adaptation compares greedy and ordinary SD on the two coding shapes. The later K=5 cuBLASLt results are in the March depth and efficiency figures.

![Two Gimlet workloads on the four-chip adaptation](paper-comparison.png)

### First target token versus first verified batch

**Measured.** The target may release one token as soon as prefill completes. The first verified batch also waits for drafting, verification and any handoff. The two release times can diverge considerably.

![First target token versus first verified batch](paper-release.png)


<a id="section-4"></a>

## Communication, simulation and validation

### Does workload A benefit from sixteen real KV connections?

With TPU prefill and A100 decode, 46/900 requests beat both all-A100 bounds at 16 connections, compared with 22/900 at three. [Three-arm comparison](a16-serving.png) · [Data and method](README.md#workload-a-with-16-serving-connections)

### How much bandwidth did concurrent transfers get on the real ports?

The direct-TCP probe sent checksummed 81, 243 and 279 MiB caches across the two VM hosts. The serving comparison counts requests that beat both matched all-A100 latency bounds. [Measured bandwidth at 1–16 connections](parallel-ports.png) · [Physical A/B/C runs alongside the live simulator](real-vs-sim-ports.png) · [Receipts and rebuild command](README.md#concurrent-kv-transfers-on-the-real-tcp-ports)

### Where does mixed serving beat all-A100 as bandwidth increases?

Andrew’s clock-adjusted simulator runs TPU prefill and A100 decode on Jan’s full A/B/C traces. The heatmap counts requests beating both all-A100 bounds. At 100 Gb/s A and B passed, while C reached 79.1%. [Bandwidth sweep heatmap](live-bandwidth.png) · [Individual requests at 100 Gb/s](live-bandwidth-100.png) · [Runs and method](README.md#bandwidth-sweep-in-andrews-live-simulator)

### Does a faster KV link change which placement wins?

Cross-region direct TCP improved TTFT over SSH on A/B/C. The closest mixed result in Andrew’s concurrent same-zone simulation was A, where 785/900 requests beat both all-A100 bounds and 810 were needed. [Joint attainment heatmap](zone-transport.png) · [TTFT and TPOT heatmaps](zone-latencies.png) · [Shared-bandwidth sweep](zone-bandwidth.png) · [Runs and method](README.md#same-zone-versus-cross-region-tcp-and-ssh)

### Can TPU prefill improve full-trace A100 serving?

The comparison holds the four-chip split fixed on each of Jan’s workloads. Filled markers show physical runs. Open diamonds use the shared 100 Gb/s simulation. Ratios compare the two measured systems within each workload. [Request records, bounds and method](README.md#tpu-prefill-to-a100-decode-on-the-real-vm-link)

![Jan’s workloads on all-A100 and mixed placements](physical-pd.png)

### Does compute-plus-link replay predict live latency?

**Measured versus replay.** Both latency predictions were within 20% of live timings in 40/40 mixed A configurations, 37/40 B and 38/40 C.

![Does compute-plus-link replay predict live latency?](replay-validation.png)

### Sensitivity to KV link latency and bandwidth

**Simulation with calibrated links.** TCP uses loopback measurements. Cloud uses a fit to the private GPU–TPU path. The 100 Gb/s fabric is a modeled RDMA scenario. The link can dominate when long prompts produce large KV handoffs.

![Sensitivity to KV link latency and bandwidth](transport-comparison.png)

### Frozen serving and speculative trace replay

**Measured and simulated.** This comparison includes longer traces and batch-one replays. The legend distinguishes live points from modeled serving runs. The placement speedup matrices use physical ten-request experiments.

![Frozen serving and speculative trace replay](joint-attainment.png)

### Full-trace TTFT placement predictions

**Simulation.** A/B/C use 900/510/690 arrivals and an assumed 100 Gb/s inter-node link. Color ranks placements within each workload. The selected TTFT point has a companion TPOT bound.

![Full-trace TTFT placement predictions](gimlet-ttft.png)

### Full-trace TPOT placement predictions

**Simulation.** The TPOT optimum can select a different mode or threshold pair from the TTFT optimum. Asterisks denote placements whose modeled acceptance comes from another mapping.

![Full-trace TPOT placement predictions](gimlet-tpot.png)


<a id="section-5"></a>

## Absolute latencies and token audits

### Absolute TTFT against placement-matched tokens

**Measured.** Absolute first-token latency for SD and SSD on each placement. A marker identifies differences against a standalone verifier. All 1,440 outputs matched their own placement’s greedy control.

![Absolute TTFT against placement-matched tokens](measured-placement-ttft.png)

### Absolute TPOT against placement-matched tokens

**Measured.** Both modes are reported separately. Cross-backend prefill can change target KV values and therefore the token sequence even with drafting disabled.

![Absolute TPOT against placement-matched tokens](measured-placement-tpot.png)

### TTFT with standalone-verifier token filtering

**Measured.** Use this stricter view when the output must also match greedy running entirely on the verifier backend. Mismatching cells show their exact-token coverage.

![TTFT with standalone-verifier token filtering](measured-full-ttft.png)

### TPOT with standalone-verifier token filtering

**Measured.** Across all placements, 1,068 of 1,440 outputs also matched the independent native verifier. Moving prefill between BF16 implementations accounts for the additional divergences.

![TPOT with standalone-verifier token filtering](measured-full-tpot.png)

### Homogeneous GPU and TPU TTFT

**Measured.** The homogeneous subset compares whole and split drafter layouts for each workload on four identical chips.

![Homogeneous GPU and TPU TTFT](measured-ttft.png)

### Homogeneous GPU and TPU TPOT

**Measured.** The homogeneous subset gives absolute per-token latency in milliseconds. Comparisons with greedy are in the two placement speedup heatmaps.

![Homogeneous GPU and TPU TPOT](measured-tpot.png)

### Isolated v6e token-correct controls

**Measured.** These isolated physical requests remove serving-queue delay. Their latency pairs cover the matched prompt set used in this control.

[Open page 2 of the original figure PDF](joint-attainment.pdf#page=2)

### Isolated A100 token-correct controls

**Measured.** These two-device prompt-level controls isolate draft and verification cost before accounting for a stream of arrivals.

[Open page 3 of the original figure PDF](joint-attainment.pdf#page=3)

Rebuild the November placement and SSD predictor plots from their scored records with `python3 plot_placement_details.py`.
