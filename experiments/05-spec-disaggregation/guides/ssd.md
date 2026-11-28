# Speculating across verification rounds

[Experiment overview](../README.md) · [Figure gallery](../figures.md)

The ordinary draft model proposes a block. While the target checks it, an additional proposer guesses both parts of the verifier response, the accepted prefix length and the correction or bonus token. When that guess is ready, an independent draft worker prepares the next block on the predicted branch. The target remains authoritative. The four-chip serving engine runs one speculative branch using a trigram predictor. A separate replay models that policy from measured stage and transport costs. The native hierarchical experiment in `native_sd.py` instead has an n-gram propose **within** each draft step, then the draft model checks its tokens. [Original SSD paper](https://arxiv.org/abs/2603.03251)

## Where to put the extra proposer

We ran the predictor on each CPU and accelerator of the same four-chip, whole-drafter placement. Two A100s ran target prefill, a third A100 verified, and a v6e ran neural drafting. The accelerator predictor reused one of those chips. Every row used the same ten arrivals and matched all ten full greedy outputs. Each met both of Jan’s original timing limits on one request. Latency pairs cover the same nine requests within each run.

| Predictor location | B TTFT / TPOT | B correct / launched forecasts | C TTFT / TPOT | C correct / launched forecasts |
|---|---:|---:|---:|---:|
| Verifier host CPU | 47.20 s / 87.47 ms | 323 / 346 | 9.89 s / 101.33 ms | 27 / 27 |
| A100 on verifier host | 45.24 s / 83.72 ms | 323 / 346 | 10.36 s / 106.66 ms | 27 / 27 |
| Drafter host CPU | 49.20 s / 84.42 ms | 319 / 330 | 10.32 s / 101.22 ms | 27 / 27 |
| v6e on drafter host | 51.27 s / 85.21 ms | 319 / 330 | 10.42 s / 101.09 ms | 27 / 27 |

The verifier host CPU returned every lookup before the verifier finished. Across the VM link, the CPU and v6e both missed 291/895 lookup deadlines on B and 111/201 on C. A lookup can abstain even when it arrives in time. On C, all four arms still made the same 27 correct forecasts. An independent C experiment reversed the local/remote CPU run order for two layouts and found no repeatable remote-CPU latency advantage. [Per-request predictions and clocks](../runs/verification/ablations.jsonl.gz) · [Matched scores](../results/serving/matched-baselines.csv) · [Counterbalanced trials](../results/communication/link-crossover.csv)

### Long-output workload A

The repeat used Jan’s first ten arrivals at 5 requests/s, with 576 input and 1,472 output tokens per request. Each entry is a joint-90 pair in **seconds TTFT / milliseconds TPOT**. All 140 outputs across 14 groups matched frozen greedy token for token. Each group met Jan’s original 170.89 ms / 26 ms limits on 1/10 requests.

| Four-chip placement | Frozen greedy | SD | SSD with the default CPU lookup |
|---|---:|---:|---:|
| Four A100s, whole drafter | 114.53 / 39.52 | 139.16 / 48.48 | 125.59 / 45.09 |
| Four A100s, split drafter | 133.62 / 26.26 | 161.93 / 32.88 | 145.42 / 31.92 |
| Draft prefill on v6e, three A100s | No matched timing | 172.65 / 34.89 | 155.39 / 33.87 |

Next-round speculation improved both metrics over ordinary SD in all three placements. Frozen greedy was faster on both all-A100 controls. Moving the lookup onto an accelerator yielded no further improvement over default SSD. In the mixed placement, the verifier-host CPU and A100 both returned all 3,466 lookups on time, and 2,214 of 2,465 launched forecasts matched. Moving lookup to the remote CPU or v6e produced the same 464 late lookups and 286 skipped while busy, with 2,167 correct forecasts out of 2,362. [Per-request results](../runs/verification/ablations.jsonl.gz) · [Joint scores and lookup counts](../results/serving/matched-baselines.csv)

## What is measured

The inputs contain isolated measurements of single-device Qwen3-0.6B drafting, Qwen3-8B verification and trigram lookup, and ordered decisions extracted from real speculative requests on Jan's A/B/C shapes. For each round, the packer reconstructs the prompt, reads only the prefix committed before verification, and finds the most recent earlier copy of the last trigram. It extends the continuation by up to eight tokens per lookup. If this matches the whole proposal it also predicts the bonus token. Missing continuations abstain. Repeated queries are charged separately. For the realized verifier outcome it reads the native accepted count and committed correction/bonus, then checks the accepted prefix against the recorded proposal. A final truncated output can end before a bonus exists.

[Packed inputs](../runs/verification/ssd-inputs.jsonl.gz) retain both outcomes, per-round lookup count, source device and greedy target-only parity for each request. Rows inside `observations` are `[proposed_count, emitted_count, predicted_outcome, observed_outcome, lookup_calls]`. `null` in the predicted field means abstention. An observed `null` is an output cap reached inside the accepted prefix. The source logs are the native request and stage-profile JSONLs. CPU and accelerator lookup samples include host dispatch and synchronization as implemented in their native profiles. Trigram matching uses integer IDs and has no meaningful tensor-core FLOP utilization denominator.

## Timing and interpretation

From the experiment directory, `python3 scripts/ssd.py replay` regenerates [stage results](../results/verification/ssd-stage-costs.csv). Rebuild those inputs directly from the [native request and timing archive](../runs/verification/native.jsonl.gz) with `python3 scripts/ssd.py pack runs/verification/native.jsonl.gz`. The lookup calibration uses actual synchronized CPU, A100 and v6e calls at lookahead eight. A predictor is placed on the drafting host CPU, a separate A100 or a separate v6e. Prompts are resident before the first speculation. Remote predictor messages carry previously committed IDs and current proposals; the response carries the accepted count and bonus/correction ID. Link delays reuse [the transfer model](../scripts/transport.py). Homogeneous accelerator roles use separate chips with the configured 0.145 ms / 674 Gbit/s intra-node link. CPU lookup uses host-resident token IDs.

A correct guess hides up to one next draft behind verification and its messages. A launched wrong branch finishes before fallback recomputes the correct branch. Late guesses and abstentions fall back to ordinary SD. No speculative branch launches near the fixed output cap. The replay assumes identical per-token drafting costs on correct and wrong branches, instantaneous rollback of a private tentative KV suffix, and independent workers. These timing projections use hit rates from recorded native rounds. Reuse of a proposal stream on a different draft device is identified by `source_draft`. For each source seed, the loaded comparison sums that prompt’s actual hits, misses and abstentions to adjust its individual service time. It replays arrivals on Pareto-selected SD placements, charges an extra chip when the predictor needs one, and serializes large target and draft KV payloads that share a directional link. Small control messages use the selected one-way link cost without a separate bandwidth queue. Compare an architecture with its matched SSD-off run to isolate the change in critical path, then with the original SD allocation to assess its hardware cost. [Loaded experiment scores](../results/verification/ssd-serving.csv)

A source with native SD/AR output disagreement describes the performance of a numerically different candidate. `parity_ok`, `parity_bad` and `parity_unknown` count the comparable prompts. Even for matching prompts, extrapolation to the full Poisson trace reuses these measured token streams. Interpret a gain on Jan's synthetic prefixes separately from a gain on realistic coding or conversational text.

## A check on the effect of distance

For a separate v6e draft and verifier at depth 4, B’s initial seeds 1234–1236 produced 257 adjacent nonempty draft transitions. A same-node CPU predictor launched 133 branches and got both response fields right 123 times, saving a modeled 5.17 ms per transition on average. On the same three C seeds it launched 9 branches in 51 transitions, all correct, saving 1.89 ms per transition. All six initial source token streams matched greedy decoding. Expanding to ten seeds per workload reduced greedy parity to 7/10 for B and 8/10 for C, with average reductions of 4.17 and 1.27 ms per transition respectively. These broader K=4 candidates fail the exact-output check. Moving that predictor to an A100 across the cloud link made every prediction arrive after the v6e verifier had finished, so the policy launched zero speculative branches. These are **critical-path deltas per transition**. The [serving scores](../results/verification/ssd-serving.csv) separately account for lane capacity and offered load.
