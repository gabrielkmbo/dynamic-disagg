# Native speculative decoding

[Experiment overview](../README.md) · [Figure gallery](../figures.md)

These are synchronized, batch-one service measurements with real model weights. Jan's A/B/C prompts come from the frozen engine's deterministic generator. The paper-shaped prompts use repository Python source at 4,096/512 and 8,192/1,024 input/output tokens. Each worker has its own KV cache. The GPU/TPU cross-host workers exchange token IDs through a persistent SSH connection.

The target is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). The neural drafter is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). Both have the same tokenizer JSON SHA-256. We also profiled [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) on v6e. The original survey used BF16 Hugging Face SDPA on A100-SXM4-40GB and the project JAX block verifier on v6e. The GPU VM's Intel Xeon uses FP32 for CPU neural drafting. CPU stage microbenchmarks used six threads, direct CPU draft requests used eight, and CPU lookup microbenchmarks used one. A draft prefilled on the A100 and decoded on the CPU crosses the link in BF16, then converts KV to FP32. The CUDA runs shared a node across concurrent experiments on separate GPUs.

## Reading the measurements

[native-scores.csv](../results/verification/native-scores.csv) contains each layout, workload, draft width, offered and completed count, joint-90% threshold pair, fixed-SLO passes, whole-sequence token parity, candidate counts, and bytes copied. [native-frontiers.csv.gz](../results/verification/native-frontiers.csv.gz) retains all nondominated threshold pairs attaining 90% for the timing-only and exact-output criteria. Every latency is in milliseconds. TTFT ends when the target releases the first token; TPOT divides the remaining time through final token release by OSL−1. A verified round can release several tokens together. Prefill runs concurrently on distinct workers when supported. Saved service times exclude arrival queues. Gimlet's modeled first-verified-block latency uses a different release event.

For A/B/C the balanced frontier point minimizes the worse fractional cost against Jan's fixed limits. For the paper-shaped prompts the serial target's median TTFT/TPOT supplies the scale. No fixed SLO is assigned. With one seed the empirical pair repeats that request's timings. Such rows and small two- or three-request samples are pilots. `accepted/proposed` counts all drafted tokens; `accepted/examined` discards the unchecked suffix after the first rejection. Token parity is checked against the target backend's natural width-one greedy output. The separately labeled within-layout check compares a padded verifier with its own padded serial control. The exact joint-90 columns also require the entire sequence to match that reference. A blank means fewer than 90% of offered requests passed the token check. The optional serial target verifier is a correctness control. A BF16 block may round differently from a single-token call. A width-one reference and exact parity counts accompany the timings.

On C the colocated A100 HF target-only control passed token parity on 10/10, with a 181.91/50.36 joint pair. K=4 colocated A100 drafting gave 213.22/107.73 and 8/10 exact sequences. The serial verifier restored all 640 tokens at 184.16/128.44. With draft prefill on the target GPU and draft decode on a second GPU, each C request copied 227,540,992 bytes in a median 2.94 ms. All four paths exceeded Jan's 26 ms TPOT limit. The A100 verifier uses HF model calls. Frozen FlashAttention serving and load replays have their own controls. Across the two VMs, moving that same draft cache from A100 prefill to TPU draft decode took 5.02–6.45 seconds, including packing, wire transfer, integrity checking and cache admission. All three resulting streams matched the remote-draft-prefill control. Two of the three matched their own target's natural AR stream.

On one A100 8,192/1,024 coding prompt, depths 5/10/20/40 took 54.16/68.79/100.43/170.37 ms per token versus 50.71 ms for natural AR. All four streams diverged from that reference. At 4,096/512, depths 8 and 15 took 73.73 and 105.86 ms per token versus 56.06 ms for AR on the same prompt.

On v6e, the natural 8,192/1,024 coding trial fell from 19.39 ms/token for AR to 12.43 ms/token at K=5, but each K diverged from AR at output token index 108. Padding every query to width 41 made all four speculative streams identical to *padded* AR. Padded AR itself differed from natural AR. Under a fixed width-nine verifier at 4,096/512, the 0.6B drafter reached 9.40 ms/token at K=4 versus 10.59 ms/token with the 1.7B drafter. Each configuration used one code prompt and matched its paired width-nine AR. Across Jan A/B/C seeds 0 and 1, natural width-one verification matched the frozen TPU decoder at all 3,712 checked token positions. The strict serial K=4 verifier with early exit matched both full Jan A streams but took 18.90/18.61 ms per token versus 15.71/15.37 for AR.

## Physical verifier and paper-size controls

Gimlet’s verifier scores K draft tokens and a bonus position in one target forward pass. The frozen A100 engine advances a one-token CUDA graph until rejection. The v6e runs that same sequential rule in a compiled loop. We tested the parallel and frozen algorithms on pinned Qwen3-8B and 0.6B checkpoints. Each result below measures one request at a time. The serving matrix measures joint attainment under load. [Gimlet’s disaggregation method](https://gimletlabs.ai/blog/draft-model-disaggregation) · [Corsair benchmark](https://gimletlabs.ai/blog/low-latency-spec-decode-corsair)

**Parallel verification.** For Jan request 7 on A/B/C, the A100 Hugging Face SDPA run at K=5 matched its own width-one greedy output on C alone. All three differed from frozen Flash2. Even width-one HF diverged from frozen on B and C. Swapping the accumulated KV and next-token decoder independently showed BF16 near-ties. On B, either frozen component changed the winner. On C both were required. On v6e, K=5 cut TPOT from 15.28 to 5.84 ms on A and 15.28 to 9.46 ms on B, but changed the generated token at output index 34 and 319, respectively (zero-based).

**Warmed v6e C.** Prewarming widths 1–6 took request 7 from 72.24 to 13.26 ms/token at K=5, versus 15.25 for AR. Across Jan’s first ten prompts, all ten width-one runs matched frozen greedy, and **eight of ten K=5 runs matched all 64 tokens**. Requests 4 and 5 diverged at output indices 37 and 1. For the eight exact prompts, median AR/K=5 TTFT was 66.55/66.55 ms and TPOT was 15.28/11.64 ms. The two divergent prompts had median TTFT 66.53/66.52 ms and TPOT 15.31/10.64 ms. At 80% full-sequence parity, K=5 missed the gate for a loaded C comparison.

**A100 block implementation.** At K=5 we captured one CUDA graph per candidate width. On Jan’s A0/B2/C4 pilots, grouped linear projections matched frozen on A and B. C first diverged at output 29 with the default attention tile and 27 with the width-one tile. Keeping that tile and applying each linear projection to one row at a time matched all 18,560 output tokens across A/B/C, both against fresh AR and the frozen archive. With target and draft on separate A100s, median AR/block-SD TPOT was 12.95/16.07 ms on A, 13.00/22.28 on B and 13.01/33.36 on C. [Captured graph, request records and paired scores](../runs/gimlet/paper-controls.zip)

A strided batched matrix multiply first diverged from frozen at token 29 on C4. Running the single-row projections on independent CUDA streams preserved all 30 outputs. Compared with the row-linear implementation, median full-width verification fell from roughly 72 to 60 ms. Median TPOT fell to 13.86/19.18/28.70 ms for A/B/C. These still exceeded paired AR medians of 12.93/12.98/13.01 ms, although 4/10 A, 4/10 B and 1/10 C requests individually beat AR. [Per-request comparisons](../runs/gimlet/paper-controls.zip)

**TPU block implementation.** Mapping one-query attention with `lax.map` produced an incorrect second token on all three request-7 pilots. For C it predicted 90,689 instead of 151,645. A block-causality check traced the difference to layer 0 and ruled out the KV write method, the choice of future candidates and buffer donation for that case. Batched queries and statically unrolled attention both recovered the expected second token. With grouped projections they still diverged later on A and B. Statically unrolled attention with single-row QKV, feed-forward and vocabulary projections matched **all 18,560 frozen output tokens** on the first ten Jan prompts for each workload at K=5. Median isolated TPOT was 21.23, 18.76 and 34.53 ms on A, B and C, respectively, with target and draft on separate v6e chips. [Kernel variants, layer diagnostics and complete outputs](../runs/gimlet/paper-controls.zip)

### One causal verification block on A100

The target processes the confirmed input token and up to five proposed tokens in one causal forward pass. Each row has its own KV position and causal limit. The attention output projection, MLP down projection and vocabulary projection multiply all block rows together. QKV and MLP gate/up use the frozen one-row reductions on separate CUDA streams. The same policy applies to every prompt, layer and accepted-prefix length. The two speculative policies ran in separate CUDA processes after a failure when switching between them. The row-streams process also recorded fresh greedy controls for both.

The 30 Jan prompts and three held-out shapes produced 19,094 tokens per method. Both speculative policies matched fresh greedy on all 33 complete outputs. The first 30 also matched the archived frozen sequences. Each recorded verification round includes the full input block, accepted prefix, correction or bonus token, and release time.

| Isolated median TPOT (ms) | Frozen greedy | Row-streams SD | Grouped SD |
|---|---:|---:|---:|
| A | 13.01 | 14.07 | 11.35 |
| B | 13.05 | 19.46 | 15.67 |
| C | 13.07 | 29.07 | 23.40 |

A full six-position verification took about 45.4 ms with grouped projections and 60.1 ms with row-streams. The CUDA traces show one kernel for all six rows of the output, down and vocabulary projections. For the down projection, one row took 0.112 ms and six grouped rows took 0.120 ms. For the vocabulary head the times were 0.897 and 0.916 ms. The exact QKV and gate/up paths still issued separate work per row. The full grouped graph recorded 1,625 CUDA activities versus 2,428 for row-streams and 545 for one frozen step. The timing shows how much work each extra row added. The exact HBM byte count remains unknown. Correctness-gate timings use one target chip and one drafter chip. Loaded tests reserve four chips and measure queueing separately. [A100 code, traces, token streams and attempt receipts](../runs/verification/a100-verifier.zip)

On the first four-A100 loaded C controls, all 100 outputs from the whole and split drafter layouts matched greedy. With a whole drafter, grouped SD improved joint-90 TTFT from 6.06 to 5.90 s while TPOT increased from 55.00 to 75.76 ms. Frozen greedy reached 4.48 s / 37.82 ms. The two grouped speculative modes reached Jan’s fixed limits on 2/10 requests per layout, tying greedy and gaining one request over sequential verification. Across these four comparisons, the candidate improved TTFT over the sequential verifier twice and improved TPOT zero times. Across all eight preregistered C placements with an A100 or v6e verifier, 400/400 outputs matched greedy. The candidate beat the sequential verifier on TTFT in 4/16 SD/SSD comparisons, all with an A100 verifier and a whole drafter. It beat sequential on TPOT in 0/16 and beat frozen greedy on either metric in 0/16. [Loaded comparisons on each backend](../figures/verification/jan-verifier-comparison.png) · [Thresholds, pass counts and source records](../results/verification/jan-verifier-comparison.csv)

With a whole drafter on four A100s, B’s grouped K=5 SSD reached **23.28 s / 52.19 ms** versus **24.49 s / 39.30 ms** for greedy. Both passed Jan’s limits on 1/10 requests and all ten outputs matched. The first request accepted 264 of 274 proposals and occupied decode for 2.59 s. The next request accepted 194 of 612 and occupied decode for 7.27 s. The ninth arrival waited 23.13 s for target prefill under SSD versus 24.35 s under greedy, although their target prefills each took 148 ms. SSD released that request’s first token earlier, but the entire trace drained in 46.50 s versus 42.31 s. [Per-request clocks and verification rounds](../runs/verification/a100-verifier.zip)

Repeating the ten B arrivals with the selected SSD verifier first gave **23.27 s / 52.19 ms** for SSD versus **24.53 s / 39.36 ms** for greedy. The TTFT speedup was **1.052×** with greedy first and **1.054×** with SSD first. In both orders, SSD took about one-third longer per output token, and both arms passed Jan’s fixed limits on 1/10 requests. All twenty greedy and SSD streams in the repeat matched the original greedy IDs. Across all sixteen B comparisons with either verification backend, the candidate beat greedy on TTFT in this one setting and on TPOT in none. [Repeat measurements](../runs/verification/a100-verifier.zip) · [K=5 speedups over greedy](../figures/verification/jan-verifier-vs-greedy.png)

On A’s long outputs, all 100 streams from the two four-A100 layouts matched greedy. With the whole drafter, K=5 grouped SSD reached **102.23 s / 41.00 ms** against greedy’s **114.23 s / 39.37 ms**. Splitting draft prefill gave **115.55 s / 33.14 ms** against **133.65 s / 26.26 ms**. Grouped SD and SSD each passed Jan’s fixed limits on 2/10 requests in both layouts, versus 1/10 for greedy. With a whole drafter the second request crossed the 26 ms TPOT limit, from 26.23 ms under greedy to 21.78 ms under SSD. The four-A100 candidate beat sequential verification on TTFT in all four comparisons and on TPOT in both whole-drafter comparisons. [Request timing, acceptance and token IDs](../runs/verification/a100-verifier.zip) · [Measured speedups over greedy](../figures/verification/jan-verifier-vs-greedy.png)

Running SSD first on a fresh four-A100 allocation reproduced A’s whole-drafter gain. SSD reached **102.46 s / 41.10 ms** versus **114.71 s / 39.55 ms** for greedy. Across the two orders SSD delivered the first token 1.117× and 1.119× faster, with 4.2% and 3.9% higher TPOT. Both orders increased Jan’s fixed-SLO passes from 1/10 to 2/10. All 50 outputs across the five repeat arms matched the original greedy token IDs. [Reverse-order evidence](../runs/verification/a100-verifier.zip) · [Speedups over greedy](../figures/verification/jan-verifier-vs-greedy.png)

Moving only A’s draft prefill to v6e kept the A100 drafter and verifier on the same host for every proposal round. In this split layout grouped SSD reached **126.32 s / 35.06 ms** versus **133.98 s / 26.41 ms** for same-placement greedy, with 2/10 versus 1/10 fixed-SLO passes. Grouped SD reached 142.99 s / 35.98 ms. All 50 outputs across the five measured arms matched greedy. This mixed placement had one measured run order. [Placement scores](../results/verification/jan-verifier-comparison.csv)

With the whole drafter, moving it across the VM link increased both joint-90 thresholds on A. All 40 SSD outputs in this table matched their placement’s greedy control. The latency pairs give TTFT in seconds / TPOT in milliseconds. Each measurement reserves four chips.

| Target prefill and verifier | Whole drafter | Greedy | Grouped K=5 SSD | Fixed-SLO passes, greedy → SSD |
|---|---|---:|---:|---:|
| A100 | A100 | 114.23 / 39.37 | 102.23 / 41.00 | 1 → 2 of 10 |
| A100 | v6e | 114.41 / 39.50 | 181.60 / 71.40 | 1 → 1 of 10 |
| v6e | v6e | 134.01 / 46.16 | 163.88 / 74.50 | 1 → 1 of 10 |
| v6e | A100 | 134.17 / 46.25 | 239.66 / 106.29 | 1 → 0 of 10 |

Whole-drafter placement keeps the target and draft KV caches on their respective hosts. A remote drafter still exchanges proposals and verification feedback for each round. [Workload, control and candidate timings](../results/verification/jan-verifier-comparison.csv)

### Grouping QKV and MLP gate/up on A100

Two BF16 cuBLASLt plans let the target process the proposed token rows together in its QKV and MLP gate/up projections. The earlier grouped verifier issued those projections one row at a time. The new path uses algorithm 21 for QKV and 6 for gate/up on cuBLASLt 13.4. It keeps the same policies across prompt lengths, with frozen greedy for a one-row tail. A width-six target pass fell from **45.14–45.27 ms to 13.80–13.92 ms** on the three profiled A/B/C inputs. Across complete isolated requests, target verification was 3.23× faster on A, 3.21× on B and 3.14× on C than the earlier grouped policy. All 30 Jan outputs and all three held-out streams matched. The archive includes the C++ plan implementation, build script, exact algorithm configurations, layer checks, device timings and full output IDs. [A100 verifier source and data](../runs/verification/a100-verifier.zip)

## Grouping token rows on v6e

The block receives the last confirmed token followed by up to K proposals. At K=5 its six causal output rows check each proposal and produce the correction or bonus token. Of 14 tested projection policies, grouping only the final vocabulary projection preserved all 30 Jan streams (18,560 output tokens) and passed 21 held-out shape, short-tail and rollback checks. QKV, attention output and MLP projections still use the frozen row reductions. The fully grouped policy ran a six-position block in 15.17 ms in the timing probe but changed tokens. [Experimental JAX verifier](../scripts/grouped_verify.py) · [Kernel policies, full outputs, HLO and profiler traces](../runs/verification/tpu-verifier.zip)

The device profiler recorded six executions at width six per policy. Grouping the vocabulary projection replaced six contractions totaling 7.16 ms with one taking 1.13 ms. Median device time for the complete block fell from **75.52 to 69.60 ms**. XLA attributed 7.47 GB and 1.25 GB, respectively, to the vocabulary contractions. Those byte counts are compiler estimates. The elapsed times come from TPU device traces. [Trace reducer and device timings](../runs/verification/tpu-verifier.zip)

Replaying the original proposals reproduced both historical mismatches. In A request 7, the first decision of a six-row round should reject with token 107904. Either the accumulated grouped KV or the grouped computation on frozen KV changed it to 101919. In B request 7, the two proposals at the tail were correct. The grouped computation changed their bonus token from 24445 to 2512 even on frozen KV. These are output indices 34 and 319, respectively. [Exact challenge inputs and decisions](../runs/verification/tpu-verifier.zip)

The grouped vocabulary projection reached serving on three four-v6e placements before the queue was put on hold. All 150 outputs (22,400 tokens) matched both greedy references. The new verifier had higher TTFT and TPOT than sequential verification in all six SD/SSD comparisons. On C with a whole drafter, SD went from 6.69 s / 62.43 ms to 8.21 s / 107.92 ms. Those two policies saw the same 225 verify calls and returned 630 tokens after first release. Sequential verification could stop on rejection, while the block computed all 1,304 input rows. On B with a whole drafter, SSD went from 31.83 s / 52.32 ms to 34.36 s / 57.71 ms. All speculative arms passed Jan’s fixed limits on 1/10 requests. The resumed B split-drafter comparison added 50 exact outputs. Its candidate reached 42.63 s / 47.40 ms for SD and 38.25 s / 44.77 ms for SSD, compared with 40.88 s / 38.52 ms and 36.74 s / 35.93 ms for the sequential verifier. Frozen greedy reached 33.46 s / 30.65 ms. Each arm passed both fixed limits on 1/10 requests. [All completed serving traces, scores and profiles](../runs/verification/tpu-verifier.zip)

An independent v6e reduction-order probe tested nine inputs each for QKV and the MLP gate/up projection. Grouped dot reduced median QKV time from 0.357 to 0.141 ms and gate/up from 0.984 to 0.274 ms, but changed 29/276,480 and 116/1,105,920 BF16 outputs. The folded reduction also changed values and took 0.400 and 1.198 ms. The archive includes per-input timings, the compiler HLO and device-ownership records. On the whole-drafter A serving trace, all 50 outputs matched greedy. Greedy reached 134.01 s / 46.16 ms, sequential SD 164.18 s / 58.51 ms and grouped SD 178.26 s / 77.03 ms. Sequential and grouped SSD reached 150.14 s / 55.98 ms and 163.88 s / 74.50 ms, respectively. These counts measure intermediate values. End-to-end token parity is checked separately on every serving arm.

#All six homogeneous four-v6e K=5 placements now have timed controls across A/B/C, in both drafter layouts. All 300 full outputs matched greedy. In all 12 SD/SSD comparisons, the sequential verifier had lower joint-90 TTFT and TPOT than the grouped candidate. With split drafting on A, greedy reached 156.60 s / 30.76 ms. Sequential SD reached 194.11 s / 40.24 ms and grouped SD reached 225.87 s / 60.00 ms. The corresponding SSD pairs were 180.14 s / 39.92 ms and 210.65 s / 59.63 ms. [Original outputs and device occupancy](../runs/verification/tpu-verifier.zip)

## Loaded verification at depth five

On four v6e chips, both the frozen sequential verifier and the parallel verifier reproduced the complete greedy stream in every workload C trial. Each table entry is a TTFT in seconds and TPOT in ms/token attained by the same nine of ten arrivals. One of ten met Jan’s fixed limits in each of the ten measured groups.

| C on four v6e | Frozen AR | Frozen SD | Parallel SD | Frozen SSD | Parallel SSD |
|---|---:|---:|---:|---:|---:|
| Whole drafter | 5.20 / 45.40 | 6.70 / 62.70 | 8.87 / 115.76 | 6.40 / 62.97 | 8.52 / 115.97 |
| Split draft prefill | 6.18 / 29.89 | 7.97 / 41.34 | 11.11 / 78.52 | 7.69 / 41.59 | 10.81 / 78.98 |

The parallel variant scored all proposed positions in one model pass with singleton projections. Its TPOT was 1.84–1.90× the matched frozen verifier’s TPOT under load. All 100 complete outputs matched frozen greedy. The archive contains the per-request tokens and clocks, both 90% threshold frontiers and commands to reproduce them. [Loaded K5 serving archive](../runs/verification/block-serving.zip)

![Five-token verification speed at 90% joint attainment](../figures/verification/block-speedup.png)

On four v6e chips, all 100 workload A outputs also matched frozen greedy. For a whole drafter, sequential SD reached **163.81 s TTFT / 58.42 ms TPOT** and parallel SD reached **191.79 s / 83.00 ms**. Greedy reached **133.90 s / 46.12 ms**. Splitting draft prefill lowered TPOT in every arm. For split SSD, the sequential and parallel pairs were **180.04 s / 39.73 ms** and **226.77 s / 63.81 ms**. Sequential verification won on both metrics in all four A comparisons. The accepted run held all four TPU devices across 1,316 ownership checks. The archive preserves the rejected receipt from the interrupted first run. [Per-request results and allocation evidence](../runs/verification/block-serving.zip)

On four A100s, the exact parallel verifier uses separate CUDA streams for the proposed token rows. All 120 workload A executions, including the greedy timing repeats, matched the frozen reference across 176,640 token IDs. Every group passed Jan’s fixed limits on 1/10 requests. Both TTFT and TPOT increased in all four comparisons. Each cell gives seconds TTFT / milliseconds TPOT at 90% joint attainment. [Reproducible scores and request clocks](../runs/verification/block-serving.zip)

| A on four A100s | Greedy | Sequential SD | Parallel SD | Sequential SSD | Parallel SSD |
|---|---:|---:|---:|---:|---:|
| Whole drafter | 114.31 / 39.45 | 140.73 / 49.27 | 144.75 / 55.38 | 127.21 / 45.94 | 131.50 / 52.17 |
| Split draft prefill | 133.31 / 26.20 | 163.52 / 33.66 | 165.32 / 42.58 | 147.12 / 32.83 | 148.79 / 41.75 |

With an A100 target and a whole v6e drafter on A, parallel verification reduced joint-90 TTFT for both SD (216.54 to 213.25 s) and SSD (212.69 to 205.99 s). TPOT increased from 77.90 to 81.15 ms for SD and from 79.72 to 81.24 ms for SSD. Splitting draft prefill also increased TPOT in both modes. All 120 mixed executions matched frozen greedy and each group passed the fixed limits on 1/10 requests. [Measured A100-target and v6e-drafter comparisons](../runs/verification/block-serving.zip)

In the reverse A placement, a whole A100 drafter fed a v6e target. Parallel verification increased SD’s joint-90 pair from 240.65 s / 91.26 ms to 261.39 s / 111.77 ms and SSD’s from 235.35 s / 92.87 ms to 252.46 s / 111.65 ms. All 120 outputs across the whole and split layouts matched frozen greedy. All eight speculative groups had 0/10 requests inside Jan’s fixed limits. Across the complete K=5 sweep, the parallel verifier improved TTFT in 3/48 comparisons and TPOT in 0/48. All 1,380 run outputs, including greedy controls, matched the reference. [Audited clocks, scores and token IDs](../runs/verification/block-serving.zip)

Across B and C, all 920 executions matched native greedy. The frozen sequential verifier had lower TTFT and TPOT in all 32 paired SD and SSD comparisons, including homogeneous placements and both cross-VM directions. With an A100 target and whole v6e drafter, B’s SD result moved from 46.77 s / 83.06 ms sequentially to 50.81 s / 102.11 ms with parallel verification. C moved from 10.09 s / 103.98 ms to 11.86 s / 148.84 ms. Splitting C’s draft prefill onto A100 gave 46.62 s / 225.33 ms sequentially and 48.65 s / 252.95 ms in parallel. The chart shows frozen latency divided by parallel latency. A value below one indicates a slowdown. The archive includes the offline plotter and both latency frontiers. [All request IDs, clocks and token checks](../runs/verification/block-serving.zip)

**Four-A100 board energy.** On the whole-drafter A trace, greedy delivered 166.6 output tokens/kJ. Sequential SD and SSD reached 145.8 and 155.2 tokens/kJ, compared with 138.9 and 146.7 for the parallel verifier. With a whole drafter and ten B arrivals, greedy decoding delivered 164.3 output tokens/kJ. At K=5, sequential SD and SSD delivered 136.8 and 144.7 tokens/kJ. Parallel SD and SSD delivered 106.8 and 113.2. On C the corresponding sequential values were 121.0 and 134.3, and the parallel values were 74.0 and 79.8. Each denominator integrates power across all four A100 boards from the first scheduled arrival through the final token, including time spent idle. All reported streams matched greedy. The C greedy run lacked a complete power window. [Power samples and integration windows](../runs/verification/measured-activity.zip)

**Frozen paper-size trials.** We used one repository-code prompt per shape and compared every depth against the same device’s greedy output. Each target and drafter shared one chip. Both A100 models used Flash2. All speculative outputs matched their paired greedy run, and every tested depth increased TPOT. A separate 4K A100 trial using the HF drafter took 71.59 and 93.62 ms/token at K=8 and 15. The current prompts first differ from the older archived code at input token 3299. [Full outputs, input manifests, per-round timings and scoring code](../runs/gimlet/paper-controls.zip)

| Device and input/output tokens | K | TPOT in K order (ms) | TTFT range (ms) |
|---|---|---|---|
| A100 · 4,096/512 | 0, 8, 15 | 13.35, 17.20, 18.64 | 265.20–266.49 |
| v6e · 4,096/512 | 0, 8, 15 | 19.25, 22.33, 24.57 | 154.32–154.48 |
| A100 · 8,192/1,024 | 0, 5, 10, 20, 40 | 13.83, 17.27, 18.15, 19.95, 24.34 | 574.12–578.16 |
| v6e · 8,192/1,024 | 0, 5, 10, 20, 40 | 20.32, 25.80, 27.25, 31.28, 39.69 | 437.17–437.21 |

On the 8K code prompt, mean accepted draft tokens per full-width round at K=5/10/20/40 were 3.73/5.94/8.43/9.82 on A100 and 3.73/6.07/8.06/9.34 on v6e. Gimlet’s March study assumed 4/7/12/20. At K=40, both Qwen runs accepted fewer than half of the 20 tokens in the published assumption. [March acceptance table](https://gimletlabs.ai/blog/low-latency-spec-decode-corsair)

The 8K A100 diagnostic raised the 8,192-token admission ceiling to 9,216 in one process and used the same kernels with a larger KV allocation. The fresh width-one control used that same capacity. Native v6e supports the larger capacity directly. Greedy outputs differed between devices on both code prompts.

### Two-chip verification on Gimlet’s prompt lengths

On each host the target and neural drafter ran on separate chips. We warmed greedy decoding and every verifier width from one through K+1, including partial final rounds. All 16 outputs matched both fresh and archived greedy streams from the same backend. Each row below is one code prompt, with a single measurement per method. The A100 used row-linear projections and v6e used statically unrolled single-row verification. [Prompt IDs, full outputs, timings and independent scorer](../runs/gimlet/paper-controls.zip)

| Device | Input / output | K | AR TPOT (ms) | Sequential SD TPOT (ms) | Block SD TPOT (ms) | TTFT, all methods (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A100 | 8,192 / 1,024 | 5 | 13.79 | 17.57 | 19.31 | 574.79–580.82 |
| v6e | 8,192 / 1,024 | 5 | 19.10 | 25.28 | 23.77 | 437.71–438.79 |
| A100 | 4,096 / 512 | 8 / 15 | 13.30 | 17.45 / 18.61 | 24.03 / 32.66 | 267.16–268.95 |
| v6e | 4,096 / 512 | 8 / 15 | 16.70 | 22.13 / 24.41 | 24.17 / 31.27 | 154.78–155.43 |

On the 8K v6e prompt, K=5 block verification reduced TPOT by 6.0% relative to sequential SD. It still took 24.4% more time per token than AR. AR had the lowest TPOT in every comparison. For both devices, each pair of SD implementations accepted the same tokens at the same depth. Greedy streams first diverged **between** devices at output index 6 on the 8K prompt and 41 on the 4K prompt. Single-request timings do not establish 90% workload attainment.

For the 8K prompt, the two A100 boards consumed 5.00 kJ for AR, 5.71 kJ for sequential K=5 and 7.01 kJ for block K=5. These totals include the reserved draft board during AR. At 4K, sequential and block K=15 consumed 3.31 and 5.55 kJ respectively, and block K=8 consumed 4.34 kJ. The 4K AR and sequential K=8 runs had too few power readings for integration. The v6e sensor supplied duty cycle only. [Energy by board and sensor coverage](../runs/verification/measured-activity.zip)

## Reproducing a run

These commands reproduce the archived study at [`dad8ee3`](https://github.com/gabrielkmbo/dynamic-disagg/tree/dad8ee3569420ac699b08ee1ba07eb7f10701525). The [current experiment guide](../README.md) describes the frozen verifier and new parity checks.

Run with the repo root on `PYTHONPATH` and downloaded, pinned target/draft directories. For C on two A100s, put target and draft prefill on GPU 0 and draft decode on GPU 1.

```sh
python experiments/05-spec-disaggregation/native_sd.py \
  --target "$TARGET" --draft "$DRAFT" --target-device cuda:0 \
  --draft-prefill-device cuda:0 --draft-device cuda:1 --workloads C \
  --widths 0 1 2 4 8 --requests 10 --output /tmp/a100-C.jsonl
```

`--mini-width 3 --mini-device cpu` places a three-token-history lookup in front of the neural drafter and measures its actual proposals, rejections and verification. `--mini-device cuda:0` runs the lookup on the A100. `--serial-verify` verifies until the first rejection one target input at a time. `--profile-only` records synchronized stage costs. Each run warms its shapes and writes one JSON record per measured request or stage.

For a colocated v6e trial, run the next command on the TPU host. For a cross-host run, set `TPU_HOST`, `TPU_REPO`, `TPU_PY` and `TPU_DRAFT` to the reachable SSH host, its checkout, JAX interpreter and pinned 0.6B checkpoint. Run the second command from the GPU checkout with its pinned 8B and 0.6B checkpoints. Omitting both `--draft-prefill-` options runs prefill on the TPU too.

```sh
python experiments/05-spec-disaggregation/native_tpu.py --mode request \
  --model "$TARGET" --draft "$DRAFT" --workloads C --widths 0 2 4 8 \
  --rids 0 1 2 --out /tmp/tpu-C.jsonl

TPU_WORKER="ssh $TPU_HOST env PYTHONPATH=$TPU_REPO $TPU_PY $TPU_REPO/experiments/05-spec-disaggregation/native_tpu.py --mode serve --model $TPU_DRAFT"
python experiments/05-spec-disaggregation/native_cross.py --remote-role draft \
  --remote-command "$TPU_WORKER" --model "$TARGET" \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --draft-prefill-model "$DRAFT" --draft-prefill-revision c1899de289a04d12100db370d81485cdf75e47ca \
  --out /tmp/cross-kv-C.jsonl
```

[native.jsonl.gz](../runs/verification/native.jsonl.gz) preserves timings, returned tokens, round-level acceptance, model profiles and the cross-host requests. The earliest local A100-C sweep saved proposal counts. Later sweeps also saved proposal IDs. Each repeated full prompt is archived once. The ABC64 lookup profiles use the first 64 natural v6e target outputs for rid 0 of each Jan shape (63 lookup positions); C-only lookup profiles use all ten A100 reference streams. Jan's seeded prompts can be regenerated for sources that saved only their seed. To regenerate the score table, run `python experiments/05-spec-disaggregation/scripts/native_results.py`. Pass `--unpack /tmp/native-raw` to restore the original per-run JSON objects in a fresh directory.
