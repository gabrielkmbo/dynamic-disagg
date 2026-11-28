# Gimlet calculations

[Experiment overview](../README.md) · [Figure gallery](../figures.md)

From the experiment directory, run `python3 scripts/gimlet.py > results/gimlet/paper-results.csv` to regenerate [paper-results.csv](../results/gimlet/paper-results.csv). Add `--sweep` for all 576 combinations of integer depths 1–64, three placements and three scenarios. Each CSV row identifies the source or calculation. The articles report single-request performance and energy efficiency. Jan's loaded, joint-90% TTFT/TPOT is evaluated separately.

## Published operating points and measured release times

The March K=5 and K=20 plots contain **126 visible operating points**. At or above 50,000 output tokens/s/kW, the fastest visible GPU P/D, GPU SD and Corsair SD points reached approximately 42.7, 268.5 and 1,103.3 tokens/s/user at K=5, and 42.4, 182.1 and 1,227.9 at K=20. For November, recalculation matched all **448 interactivity values** in Figures 2, 5 and 10, with a maximum absolute discrepancy of 0.00000037 tokens/s/user. [Published rasters and reconstructed analytical curves](../figures/gimlet/gimlet-operating-points.png) · [Coordinates, analytical checks and evaluators](../runs/gimlet/paper-comparison.zip)

The two-chip Qwen controls record both the first token from target prefill and the first group of tokens released by verification. Each row below is one isolated physical request. Each produced the same tokens as fresh and archived greedy decoding on its hardware. The rate counts tokens remaining after the verified batch. [All 16 measured operating points](../figures/gimlet/paper-release.png) · [Full proposals, outputs and round clocks](../runs/gimlet/paper-controls.zip)

| Prompt shape | Hardware | SD verifier | First token (ms) | First verified batch (ms) | Subsequent tokens/s | Greedy AR tokens/s |
|---|---|---|---:|---:|---:|---:|
| 4,096 in / 512 out | Two A100s | Sequential K=8 | 267.4 | 330.3 | 57.4 | 75.2 |
| 4,096 in / 512 out | Two v6e chips | Sequential K=15 | 155.3 | 261.7 | 41.1 | 59.9 |
| 8,192 in / 1,024 out | Two A100s | Sequential K=5 | 578.4 | 634.5 | 56.9 | 72.5 |
| 8,192 in / 1,024 out | Two v6e chips | Sequential K=5 | 438.5 | 521.6 | 39.6 | 52.4 |

On the 8K v6e prompt, the block verifier raised subsequent generation to 42.1 tokens/s and delayed the first verified batch to 548.4 ms. On the 4K A100 prompt at K=15, both verifier implementations emitted 7.10 tokens per round. The block verifier took 189.1 ms per round, compared with 94.2 ms for sequential verification on the same candidates. Greedy decoding produced the highest post-release rate on all four hardware and shape combinations.

## March: external drafter

Gimlet used gpt-oss-120b, a derived 1.6B drafter and an 8K-input/1K-output coding workload. At approximately 60k tokens/s/kW, its chart gives 24.80 s for GPU P/D, 4.94 s for all-GPU SD and 1.89 s for GPU verification plus Corsair drafting at depth 5. Dividing these values yields 5.02× and 2.61× incremental gains. For depths 5, 10, 20 and 40, summing prefix survival probabilities from the published rounded per-token acceptance rates yields 3.99, 7.00, 11.97 and 19.94 accepted draft tokens. Gimlet withholds the GPU SKU and per-configuration stage timings, power and link calibration. Its plotted latency and power frontiers therefore remain published inputs. [March article](https://gimletlabs.ai/blog/low-latency-spec-decode-corsair) · [Labeled latency chart](https://gimletlabs.ai/blog/images/low-latency-spec-decode-corsair/latency_breakdown_light.png)

At the 50,000 tokens/s/kW efficiency floor, the rightmost Corsair SD point was 4.11× as interactive as the rightmost GPU SD point at K=5 and 6.74× at K=20. The evaluator fits the labeled vertical and horizontal gridlines in each raster and reads each distinct plotted marker. [Depth 5 chart](https://gimletlabs.ai/blog/images/low-latency-spec-decode-corsair/all_three_configs_5_tokens_light.png) · [Depth 20 chart](https://gimletlabs.ai/blog/images/low-latency-spec-decode-corsair/all_three_configs_20_tokens_light.png)

### March K=5 with the cuBLASLt verifier

The faster A100 verifier changed the March result on the 8,192-input / 1,024-output coding prompt. Keeping the whole drafter on A100 cut isolated response time from **14.89 to 7.47 s (1.99×)**. Moving the whole drafter to v6e took **18.23 s**, against 14.86 s for its own greedy control. Every output ID matched, in isolation and in the four-request bursts, for both placements. These ten ordinary-SD runs used the same depth-five plans that passed all 33 verifier checks.

| Isolated Qwen coding request | Same-placement greedy | cuBLASLt SD | Verify ms per emitted token | Tokens/s/user after first verified batch |
|---|---:|---:|---:|---:|
| Four A100s | 14.89 s | 7.47 s | 3.25 | 148.80 |
| A100 target, whole v6e drafter | 14.86 s | 18.23 s | 3.55 | 58.25 |

The local and remote drafters accepted 807 and 806 proposals across 216 and 217 rounds. Draft compute rose from 3.40 to 6.45 ms per emitted token on v6e. The mixed request also spent **7.27 s** in proposal-call overhead outside the remote worker. The first verified batch arrived at 612 ms with the local drafter and 713 ms with the remote one. For four simultaneous requests, local SD delivered 148.65 tokens/s/user at 307.70 output tokens/kJ, compared with 69.87 at 205.69 for target-only 1P/3D. Median end-to-end latency for that burst was 17.99 s for SD and 16.09 s for 1P/3D, which had three decode lanes. The dedicated power comparison below varies arrivals to match efficiency. [Depth and placement figure](../figures/gimlet/march-depths.png) · [Raw requests, communication and counter samples](../runs/gimlet/paper-comparison.zip)

### Four-A100 comparison at matched measured efficiency

![Four-A100 Qwen measurements and Gimlet’s published energy-efficiency curves at depths 5 and 20](../figures/gimlet/march-frontiers.png)

**With cuBLASLt at K=5, all-A100 ordinary SD delivered 148.86 tokens/s/user versus 69.87 for target-only 1P/3D, a 2.13× gain at matched measured efficiency.** P/D delivered 205.69 output tokens/kJ with four simultaneous arrivals. SD delivered 205.41 with four arrivals 15.86 s apart. Both emitted 4,096 tokens and their counter-sampling bounds overlapped. Four of the five prespecified SD intervals overlapped P/D’s bounds. All 20 calibration requests matched the frozen output. The mixed system has no measured TPU board energy. [Measured operating points](../figures/gimlet/march-frontiers.png) · [Per-board counters, arrivals and all five comparisons](../runs/gimlet/paper-comparison.zip)

On the 8,192-input / 1,024-output Qwen coding prompt, the target-only 1P/3D engine delivered **71.52 tokens/s/user** after first release. With the earlier singleton-projection verifier, exact all-GPU K=5 SD delivered **51.64 tokens/s/user** after its first verified batch, or **0.722×** the greedy rate. The four-board efficiency measurements differed by **0.035%**, and their counter-sampling bounds overlapped.

| Four-A100 configuration | Four-request arrival spacing | Output tokens | Board energy | Output tokens/kJ | Median end-to-end |
|---|---:|---:|---:|---:|---:|
| Target-only 1P/3D | 27.77 s | 4,096 | 36,584.24 J | 111.96 | 14.91 s |
| SD, singleton projections, K=5 | Simultaneous | 4,096 | 36,597.10 J | 111.92 | 50.40 s |

All eight outputs matched the full reference. A second pair used a 38.14 s request interval for P/D and 30 s for SD. The measured efficiencies were 93.06 and 92.86 tokens/kJ, again with overlapping sampling bounds. SD reached 0.721× the P/D interactivity there. We varied offered load to match efficiency, so the simultaneous SD burst also incurred queueing. With the same isolated arrival, greedy took 14.88 s and exact SD took 20.44 s. The counter integration includes idle periods between arrivals on all four boards. The offloaded v6e drafter has a measured latency comparison and lacks a TPU power meter. The archive contains the arrival calibration, original counters and all request records. [Four-chip measurements and reproduced paper curves](../runs/gimlet/paper-comparison.zip)

At K=10 on four A100s, the grouped verifier appeared to finish in **7.53 s** but diverged at output index 883 in all 13 requests. The exact fallback reproduced all 13 streams and took **25.26 s** on the isolated request versus **14.89 s** for same-placement greedy. Increasing K from 5 to 10 raised emitted tokens per round from 4.74 to 6.91. The exact verifier’s work per emitted token also rose, from 15.50 to 19.19 ms. With the drafter on v6e, K=10 took **33.83 s**, with 19.33 ms of verification and 4.89 ms of proposal-call overhead per emitted token. All five mixed fallback outputs matched. [Complete tokens and timing breakdown](../runs/gimlet/paper-comparison.zip)

Across all four depths, the four-board counters gave a P/D and SD pair with overlapping energy-sampling bounds. Each arm emitted 4,096 tokens in four requests. The table uses the closest measured efficiency pair among those meeting both conditions. The SD arm uses the exact singleton-projection verifier from the paper-shaped runs. Per-user rate measures tokens released after the first verified batch.

| Draft depth | P/D output tokens/kJ | SD output tokens/kJ | SD / P/D tokens/s/user |
|---:|---:|---:|---:|
| 5 | 111.96 | 111.92 | 0.722× |
| 10 | 83.14 | 83.10 | 0.585× |
| 20 | 64.88 | 64.90 | 0.420× |
| 40 | 37.06 | 37.06 | 0.253× |

At every matched point P/D generated tokens faster per user. The energy measurements cover four A100s. The mixed A100/v6e runs have measured latency and no TPU board-energy counter. The archive includes the selected arrival intervals, sampling bounds and energy per run. [Measured efficiency comparisons](../runs/gimlet/paper-comparison.zip)

### Acceptance and verification across all four March depths

![Measured acceptance, target verification time and end-to-end latency at the four March draft depths](../figures/gimlet/march-depths.png)

At K=40 Gimlet assumes about 20 accepted proposals per round. The measured Qwen drafter averaged **9.77 on A100** and **9.44 on v6e**. Going from K=5 to K=40 with the v6e drafter reduced the cross-VM proposal overhead from 7.11 to 3.23 ms per emitted token. Exact A100 verification grew from 15.58 to 46.68 ms per emitted token. End-to-end time grew from 30.60 to 72.65 s. The corresponding all-A100 times were 20.44 and 57.77 s. Same-placement greedy took 14.86–14.89 s.

The exact fallback matched all 72 full outputs across the two placements and four depths. The grouped verifier missed all 72. Both placements first diverged at zero-based token index 883 for K=5 and K=10, and at index 421 for K=20 and K=40. Each configuration repeats the same 8K coding prompt. [Per-round output and cost records](../runs/gimlet/paper-comparison.zip)

## November: split draft prefill

The fixed-batch analytical workload uses 4096 prompt tokens, 512 generated tokens, zero cached prefix, fractional capacity, zero KV-transfer cost and isolated phases. Target prefill/verify run on GPU. The three placements are GPU drafting, accelerator drafting, and GPU draft prefill with accelerator draft decode. Phase time and forward-energy constants follow the article's hardware table. [November article](https://gimletlabs.ai/blog/draft-model-disaggregation)

Figure 13's SVG gives the curve, with grid coordinates (84.672, 400.896) at (0, 0) and 28.5257145 vertical points per accepted token. Reading depth 1 and 64 gives 0.906271 and 9.977118. A saturating exponential with asymptote 10 and rate 0.095 recovers these points. Each round emits its accepted prefix plus a bonus or correction token. We round the required number of rounds **up** to cover the finite output. This reproduces the GPU peak at depth 8. Fractional rounds would place it at 7. [Appendix SVG](https://gimletlabs.ai/blog/images/draft-model-disaggregation/draft-acceptance_light.svg)

Gimlet’s TTFT includes the first verified batch. If a round emits an expected `u` tokens, takes `t` milliseconds, and `R = ceil(512/u)`, interactivity after first release is `1000 × (512 − u) / ((R − 1) × t)`. This reconstructed formula matches all 448 interactivity points in Figures 2, 5 and 10 within 0.000001 tokens/s. The GPU and accelerator peaks are 60.78 and 136.52 tokens/s/request at depths 8 and 15 (2.25×). Under slow accelerator prefill, splitting lowers first-batch TTFT from 212.5 to 190.0 ms. Under expensive accelerator prefill, peak efficiency increases 17.68%. The absolute-energy plots in Figures 7 and 8 show four requests’ worth of each modeled phase cost across all 64 depths. For example, the 250 J target-prefill charge per request appears as a 1,000 J band. Phase energy shares and output tokens per kJ retain the same values. [Interactivity figure](https://gimletlabs.ai/blog/images/draft-model-disaggregation/gpu-accelerator-interactivity_light.svg) · [Efficiency figure](https://gimletlabs.ai/blog/images/draft-model-disaggregation/expensive-prefill-efficiency_light.svg)

### Whole and split v6e drafting with an A100 target

Moving draft prefill onto an A100 released the first target token 20–32 ms earlier on the isolated 4,096/512 prompt. The first verified batch arrived about **ten seconds later** at both depths. Splitting the drafter required sending its 448 MiB KV cache to v6e over the measured VM link. Keeping the whole drafter on v6e avoided that transfer. All 20 outputs from the four exact fallback runs, including the four-request bursts, matched frozen A100 greedy. The table gives the isolated request from each run.

| Draft placement | Depth | First token | First verified batch | Draft KV handoff | TPOT |
|---|---:|---:|---:|---:|---:|
| Whole v6e | 8 | 322.53 ms | 0.501 s | — | 32.80 ms |
| A100 prefill → v6e decode | 8 | 290.24 ms | 10.390 s | 10.161 s | 52.17 ms |
| Whole v6e | 15 | 313.77 ms | 0.604 s | — | 41.59 ms |
| A100 prefill → v6e decode | 15 | 293.72 ms | 10.486 s | 10.146 s | 60.49 ms |

For these placements, the paper’s first-verified-batch metric captures the handoff that our first-target-token TTFT misses. The archive records both releases for every request. [Article and hardware plots](../figures/gimlet/paper-comparison.png) · [Measured stage costs](../figures/gimlet/paper-token-costs.png) · [Tokens and timings](../runs/gimlet/paper-comparison.zip)

### A100 drafting with a v6e target

On the same 4,096-input / 512-output prompt, the whole A100 drafter with v6e verification delivered **13.09 ms TPOT at K=8 and 12.36 ms at K=15**, versus 16.69 ms for matched greedy. The first verified batch arrived at 243 and 264 ms. Moving only draft prefill to v6e sent 448 MiB to the A100 per request and took 9.52–9.59 s for the isolated handoff. The first verified batch then arrived at **9.71 and 9.80 s**, and TPOT rose to 31.78 and 31.43 ms. All 20 speculative streams, covering one isolated request and a four-request burst per condition, matched greedy. [Measured stage costs](../figures/gimlet/paper-token-costs.png) · [Clocks, placements and token IDs](../runs/gimlet/paper-comparison.zip)

### Four-chip results at the published depths

The March depth sweep used the same exact singleton-projection verifier at all four depths. The later cuBLASLt measurement covers K=5. Each row below uses one isolated coding request. Both layouts use an A100 target. All displayed configurations also matched the greedy token IDs in their four-request bursts. Verify time counts target compute per emitted token. Round width includes the bonus or correction token.

| Depth | All-A100 SD E2E | Whole v6e drafter E2E | All-A100 / offload tokens per round | All-A100 / offload verification ms per output |
|---:|---:|---:|---:|---:|
| 5 | 20.44 s | 30.60 s | 4.74 / 4.71 | 15.50 / 15.58 |
| 10 | 25.26 s | 33.83 s | 6.91 / 6.87 | 19.19 / 19.33 |
| 20 | 35.03 s | 44.65 s | 9.39 / 9.13 | 26.74 / 27.49 |
| 40 | 57.77 s | 72.65 s | 10.77 / 10.44 | 45.21 / 46.68 |

For November, each ratio divides placement-matched greedy TPOT by SD TPOT. G denotes A100 and T denotes v6e. The third chip runs draft decode and the fourth verifies. The split layout transfers draft KV from the second chip to the third.

| Target verifier / draft decode | Whole K=8 / 15 TPOT speedup | Split K=8 / 15 TPOT speedup | First verified batch, whole / split at K=8 |
|---|---:|---:|---:|
| GGGG | 0.56× / 0.41× | 0.56× / 0.41× | 0.403 / 0.404 s |
| GGTG | 0.41× / 0.32× | 0.26× / 0.22× | 0.501 / 10.390 s |
| TTGT | 1.28× / 1.35× | 0.53× / 0.53× | 0.243 / 9.711 s |
| TTTT | 1.93× / 1.60× | 1.93× / 1.60× | 0.219 / 0.220 s |

The coordinator audited 123 eligible allocations across the full follow-up queue. Independent GPU-only and TPU-only runs overlapped for 48.9 minutes. [Article and hardware plots](../figures/gimlet/paper-comparison.png) · [Energy and interactivity](../figures/gimlet/march-frontiers.png) · [Raw tokens, final queue audit, power samples and placement comparisons](../runs/gimlet/paper-comparison.zip)

## A100 and v6e replication

Both Gimlet articles study ordinary speculative decoding (SD). March moves the whole neural drafter, and November moves draft prefill independently of draft decode. The [SSD paper](https://arxiv.org/abs/2603.03251) overlaps next-round drafting with current verification. Our experiment adds a one-branch, prefix-only predictor for that overlap. A frozen Qwen greedy target decides every committed token. Its exact verifier takes native single-token steps through the proposed prefix. Gimlet's parallel verifier and published power budget differ from this implementation. Our serving TTFT ends at the first target-prefill token, while the November formula times the first verified round.

The [four-chip measurements](../results/token-audits/measured-serving.csv) cover Jan's identical ten-arrival prefixes. For each configuration the results include correctness, fixed-SLO passes, and a TTFT/TPOT pair reached by the same nine requests. Compare the measured SD parent with SSD on the same role allocation. Compare loaded serving separately from paper interactivity, isolated service times and projected links.

For workload C, moving the whole drafter from A100 to v6e gives a direct test of the March placement. Two A100 target-prefill workers and the A100 verifier stayed in place. Target KV remained on the GPU host. Only draft commands, token IDs and feedback crossed the private link. All 40 outputs matched A100 greedy. Each group met Jan's original SLO on one of ten requests.

| C, target prefill and verification on A100 | SD TTFT / TPOT | SSD TTFT / TPOT |
|---|---:|---:|
| A100 drafter, measured | 5.92 s / 52.07 ms | 5.63 s / 52.47 ms |
| v6e drafter, measured | 10.24 s / 100.92 ms | 9.86 s / 101.04 ms |
| v6e drafter, replay with measured SSH link | 9.96 s / 98.98 ms | 9.60 s / 99.06 ms |
| v6e drafter, simulated 100 Gb/s and 50 µs one-way startup | 5.88 s / 52.74 ms | 5.52 s / 52.82 ms |

On the measured link, moving the drafter nearly doubled TPOT even though no model cache crossed between hosts. The replay using separately measured cloud RPCs predicted both latency bounds within 2.8%. The low-latency fabric row is a counterfactual. [Timed requests and token IDs](../runs/token-audits/measured-requests.jsonl.gz) · [Replay](../results/communication/matched-replay.csv.gz)

Moving just draft prefill back to A100 tests the November split on the same four chips. The v6e still drafted and the A100 still verified. The second A100 target-prefill replica now ran draft prefill and sent **217 MiB of draft KV per request** to v6e. Median SD draft handoff took **4.96 s**. Compared with keeping the drafter together on v6e, SD’s joint-90 pair went from **10.24 s / 100.92 ms** to **46.81 s / 222.77 ms**. SSD went from **9.86 s / 101.04 ms** to **46.36 s / 223.53 ms**. All 40 outputs matched greedy. The together layouts met Jan’s fixed limits on 1/10 requests each, and the split layouts on 0/10. The split changes both transfer volume and target-prefill replica count. [Physical clocks and outputs](../runs/token-audits/measured-requests.jsonl.gz) · [Per-role handoff times](../results/communication/serving-handoffs.csv)

### Verifier performance at the B/C checkpoint

> **Gimlet got its speedup from the part we haven’t made fast:** verifying a block of proposed tokens together, paired with a fast drafter. We tested a five-token block verifier too. Keeping its output identical to frozen greedy required doing several expensive projections one token row at a time. It lost to our sequential verifier on both TTFT and TPOT in all **32 loaded B/C comparisons**. For this implementation, **making exact block verification cheaper** is the clearest route to a speedup. Better draft predictions alone still leave that roughly 13 ms/token target cost. [O](https://github.com/gabrielkmbo/dynamic-disagg/blob/c08d73c/experiments/05-spec-disaggregation/native.md#loaded-verification-at-depth-five)

### Communication cross-check

A persistent GPU↔TPU SSH stream ran the serving frame encoder and checksum verifier, with synthetic contents at each workload's full BF16 KV size. Each direction and size had one warm-up and three timed exchanges. The 1 and 32 MiB transfers fit separate directional latency curves. The six workload sizes in each direction were held out. The largest absolute error on their median round-trip times was 2.8%. These timings include host framing, encryption and hashing. Accelerator export and admission are timed by the physical serving runner. [Samples](../runs/communication/serving-link.jsonl) · [Probe](../scripts/link_probe.py)

| Workload | Target KV | GPU→TPU / TPU→GPU | Draft KV | GPU→TPU / TPU→GPU |
|---|---:|---:|---:|---:|
| A | 81 MiB | 1.65 / 1.69 s | 63 MiB | 1.32 / 1.32 s |
| B | 243 MiB | 5.02 / 5.03 s | 189 MiB | 3.89 / 3.90 s |
| C | 279 MiB | 5.82 / 5.78 s | 217 MiB | 4.51 / 4.49 s |

We also checked the caches on the destination chips, after admission. On request 7 of each workload, we sent each model's cache in both directions and packed it back out of destination device memory. **All 12 complete caches matched the source SHA-256**, including 1.18 GiB of target KV and 0.92 GiB of draft KV. The transferred first token and tensor shape also matched in every case. Independently computing prefill on the destination produced a different cache hash in every case. Across 8,192 evenly spaced BF16 values per cache, relative L2 differences between native prefills were 0.81–1.03% for the target and 0.94–1.28% for the drafter. This separates numerical differences introduced by prefill from corruption in transmission or device admission. Run `kv_integrity.py` on both endpoints with the same role arguments as the split-drafter runner, using `--slots GTGT` and then `--slots TGTG`. [Device re-export check](../scripts/kv_integrity.py) · [Digests and sample statistics](../runs/communication/serving-link.jsonl)

Median proposal, next-draft forecast and commit/rollback RPC times were 32.47, 32.42 and 32.41 ms. A cache crosses once per prompt when its prefill and consuming worker are remote. A remote neural drafter exchanges controls throughout generation. To repeat the probe, run `python3 scripts/link_probe.py --peer ssh -T -o Compression=no HOST python3 /path/to/link_probe.py --stdio` between the team VMs, with this experiment on both Python paths.

Repeating the TCP loopback on each VM gave 11.23 µs and 8.56 µs for 16 bytes on A100 and v6e hosts. Sending C's 279 MiB target cache back to the same host took 95.30 ms and 74.63 ms, compared with 91.16 ms and 76.71 ms in the first run. Neither host exposed an RDMA verbs device on either pass. The 100 Gb/s RDMA-like curve therefore uses assumed link parameters. [Original loopback](../results/communication/links.csv) · [Repeated measurements and device inventory](../runs/communication/serving-link.jsonl)

Run `python3 scripts/matched_replay.py` to score independent compute profiles against the exact same ten arrivals, prompts, placements and four-chip scheduler. The [output](../results/communication/matched-replay.csv.gz) includes the weighted-by-SLO balanced joint-90 pair, fixed-SLO passes, and percentage error wherever a token-exact physical run exists. A conditional source borrows acceptance from the same seed on another role allocation. The model charges remote draft proposals, SSD forecast and resolution, source eviction, one target KV handoff, and a draft KV handoff on split deployments. The compute-only case removes all KV and control transport while preserving the queues and compute. The zero-wire, host TCP loopback and 100 Gb/s / 50 µs fabric cases replace only cross-host costs. Both team VMs expose no RDMA verbs device.

For the light SSD predictor, we replayed early, middle and late eligible rounds for all 30 prompts in both verifier corpora. All 180 cross-VM CPU lookups matched the local CPU on the predicted accepted prefix, bonus/correction and lookup count. Median local lookup time was 0.120 ms on the A100 host and 0.063 ms on the v6e host. Asking the other VM's CPU for the same prediction took 33.68 and 33.77 ms respectively, including the round trip. Each direction produced 35 usable forecasts in 90 sampled rounds. Comparing their measured response times against the independent, isolated verifier timings leaves 35/35 local and 33/35 remote forecasts inside that window per direction. Those counts estimate deadline feasibility; the timed serving trials separately record launches, hits, busy and late queries. Repeat the probe with `--cpu-predictor` on both endpoints, using the GPU host as the launcher. [Timed CPU lookups](../runs/communication/cpu-predictor-link.jsonl.gz)

The replay also estimates the cost of placing the extra SSD predictor on either host CPU. It fits lookup durations from other request IDs, admits one outstanding lookup and reuses a forecast only if it arrives before verification finishes and predicts the correct tokens. On workload C with split draft prefill, the local-CPU model predicted 6.47 s / 33.32 ms TTFT/TPOT on four A100s and 7.27 s / 38.82 ms on four v6e chips. The physical runs measured 6.61 s / 34.10 ms and 7.45 s / 39.66 ms, respectively. These are single ten-request comparisons. In the replay table, `peer-cpu` means the predictor receives the current token prefix and proposal across the selected link. Each prediction and any matching measurement occupy separate columns. [Replay](../results/communication/matched-replay.csv.gz) · [Physical controls](../results/serving/matched-baselines.csv)

On the loaded mixed C placements, all 40 SSD outputs matched the greedy control for their own target-prefill and verifier chips. The CPU next to the verifier and the CPU across the VM link each launched 27 forecasts per placement and got all 27 right. The peer CPU missed 115 lookup deadlines with TPU verification and 107 with A100 verification. The local CPU missed none. With TPU verification the local/peer joint-90 pairs were **72.92 s / 180.89 ms** and **67.95 s / 169.74 ms**. With A100 verification they were **66.74 s / 177.07 ms** and **62.04 s / 164.78 ms**. The peer arms also saw median target KV handoffs about half a second faster. A single run of each arm cannot attribute this latency difference to CPU placement. [Measured predictor and transfer records](../runs/verification/ablations.jsonl.gz) · [Scored results](../results/serving/matched-baselines.csv)

The [matched control table](../results/serving/matched-baselines.csv) scores each four-chip trace against verifier-native frozen greedy and, where available, greedy serving with the same target-prefill and verifier hardware. The latter tests whether speculation changed the result after moving target prefill. Every run retains all ten arrivals in its denominator. Latency pairs are quoted for runs with ten exact output sequences. Use `python3 scripts/ablation_results.py` to rebuild the table from the [additional physical trials](../runs/verification/ablations.jsonl.gz) and the measured matrix.

The [device handoff table](../results/communication/serving-handoffs.csv) compares packed KV delivery between real workers with the separately calibrated transport. Rows include counts and median/p90 durations for target and draft KV by hardware direction. The `-loo` replay variants estimate each link from the two other workloads' on-device measurements, holding the evaluated shape out. The original link model remains in the table for comparison. The mixed serving option `--light-device peer-cpu` places the prefix predictor on the other VM's CPU using the same role stream and four allocated accelerators.

The replay records error against each greedy reference separately. In the two mixed C placements, SD and SSD exactly matched greedy with the same target prefill and verifier. With GPU target prefill and TPU verification, the independent framed-link replay underestimated their joint-90 TTFT by 20.6–21.0% and TPOT by 13.2–13.4%. Reversing both placements gave errors of 5.8–5.9% and 4.9–5.4%, respectively. These estimates borrow compute profiles from other placements and include both compute and link error. [Measured placement controls](../results/serving/matched-baselines.csv) · [Per-placement replay](../results/communication/matched-replay.csv.gz)

Offering target KV and draft KV simultaneously on the serving connection changed the result. For C, the median time until both host payloads arrived was 11.21 s with the larger target cache going GPU→TPU, and 11.23 s in the reverse placement. The corresponding isolated caches took about 5.8 s and 4.5 s. Across the first two real C placements, the isolated host-transfer fit underpredicted per-device median handoff time by 6.6–32.9%. Use the two-direction samples when modeling concurrent migration. The foreground probe validates each payload and times the actual framed role protocol. To repeat it, add `--duplex` on both endpoints. [Simultaneous transfer measurements](../runs/communication/duplex-link.jsonl) · [Physical device handoffs](../results/communication/serving-handoffs.csv)

We then controlled which frame the GPU coordinator wrote first, testing both target/draft directions with three measurements per ordering. Sending the large import payload first made the two C caches finish in **10.35–10.42 s**. Sending the small export request first let both payloads move concurrently and cut completion time to **5.79–5.86 s**. The sum of the two independently measured one-way-payload RPC times predicted import-first completion, and their maximum predicted export-first completion, each within 1.3%. Run the probe with `--first-frame import` or `--first-frame export` on the coordinator. [Frame-order samples](../runs/communication/duplex-link.jsonl)

For opposing target and draft KV flows, `framed-ssh-serialized` makes both directions share one transfer queue. Independent-direction versus serialized replay put the C SD trace drain at **77.0–121.9 s** for GPU target prefill and **77.4–121.4 s** in reverse. The measured traces drained in **95.2 s** and **82.1 s** respectively. These are full-trace comparisons, distinct from per-request TTFT and TPOT. [Queue-model outputs and observed drains](../results/communication/matched-replay.csv.gz)

### Does the calibrated link predict loaded serving?

![Calibrated SSH replay against actual mixed-cluster serving](../figures/communication/replay-validation.png)

We compared each prediction with a ten-request run that reproduced greedy output on the same target-prefill and verifier hardware. Across all 40 mixed configurations per workload, median absolute errors in joint-90 TTFT and TPOT were **1.75% and 1.87%** on A, **5.26% and 4.90%** on B and **9.96% and 8.95%** on C. Both metrics were within 20% of observation for 40/40 A, 37/40 B and 38/40 C configurations. The largest discrepancy was a 24.8% underestimate of B TPOT. These figures cover the measured cloud link and scheduler on these traces. RDMA numbers use assumed bandwidth and latency. Run `python3 scripts/matched_replay.py --validation-plot figures/communication/replay-validation.png` to reproduce the comparison. [Per-placement predictions and observations](../results/communication/matched-replay.csv.gz)

### Draft depth on Jan’s A/B/C traces

![Measured joint-90 TTFT and TPOT across nine draft depths, with greedy and SSD controls](../figures/verification/depth-sweep.png)

We varied ordinary SD from one to 40 proposed tokens per round on four A100s with the drafter kept together. Each depth used the same ten offered requests per workload, the same first-token release rule and the frozen sequential verifier. Frozen greedy had lower TTFT and TPOT at every measured depth on all three traces. The diamond shows next-round SSD at the original depth of four. It improved both metrics over SD at that depth on A and B. On C it lowered TTFT from 5.92 to 5.63 s while TPOT rose from 52.07 to 52.47 ms. [Joint latency and fixed-SLO counts](../results/serving/matched-baselines.csv)

On the long-output A trace, increasing depth from 1 to 40 cut verifier calls from 7,672 to 1,273 across ten requests. Each call released 1.92 tokens on average at depth 1 and 11.56 at depth 40. Meanwhile the drafter proposed 50,741 tokens at depth 40 and the target accepted 13,437 (26.5%). The joint pair rose from **136.64 s / 47.05 ms** to **196.43 s / 77.76 ms**. This verifier still runs a target step for each emitted token. Fewer draft/verify exchanges did not offset the extra drafting on these local chips. Regenerate the figure with `python3 scripts/plot_baselines.py --depth-plot figures/verification/depth-sweep.png`. [Full token and proposal records](../runs/verification/ablations.jsonl.gz)

### Repeating the placement study

1. Hold Jan's preset, first ten arrivals, model revisions and kernel versions fixed. Measure four colocated target replicas and ordinary 1P/3D, 2P/2D and 3P/1D as serving baselines. The matched batch-one AR control uses the same target-prefill and verifier placement as its speculative comparison.
2. For each of the eight GPU/TPU assignments of target prefill, draft decode and target verification, run the drafter together, with draft prefill on GPU, and with draft prefill on TPU. Run ordinary SD and one-branch SSD at depth four on A/B/C. The grid contains 144 ten-request trials. Record full output IDs and hardware-specific greedy controls.
3. Once a workload has 24 complete ordinary-SD parents, run `python3 scripts/ablation_results.py --parents C` (or A/B). Among token-exact parents, select the minimum joint-90 TTFT and minimum joint-90 TPOT points, keeping their companion thresholds. Also select the mixed parent minimizing the larger threshold relative to Jan's corresponding limit. Reuse a parent selected twice.
4. Repeat each selected parent in reverse SSD/SD order. Test explicit CPU and each available resident accelerator for the light predictor, sharing an existing slot. Mixed parents also test the peer host CPU. Compare proposal depths 1, 2, 4, 5, 8 and 15. The lowest-TTFT parent additionally tests depths 10, 20 and 40. The native matrix, reverse-order repeats and chosen-parent comparisons have distinct source records.
5. Test whether the single verifier is limiting the four-chip system. The optional `paired` layout round-robins the same requests across two target/drafter pairs. Each worker keeps its model's KV from prefill through decode. The mixed arrangements put both target models on one backend and both drafters on the other, so all cross-VM traffic is token or control traffic. Run AR, SD and SSD on each layout. AR reserves the same chips with the two drafters idle. In the paired layout, slots 0 and 3 hold targets and slots 1 and 2 hold their respective drafters.
