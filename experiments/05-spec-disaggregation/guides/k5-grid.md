# K=5 speculative decoding across four-chip placements

Each cell asks whether a small drafter makes the Qwen3-8B target faster on the same four chips. Below 1×, greedy is faster. Above 1×, drafting is faster. A placement wins on both metrics when its SD or SSD cell exceeds 1× in both figures.

**All mixed placements measured.** The December 3 sweep completed the remaining 23 mixed TPU-verifier comparisons (eight A, eight B, seven C). Across their 46 SD and SSD arms, greedy on the same placement had lower TTFT and lower TPOT every time. All 460 speculative output streams matched placement-greedy, and 264 matched standalone greedy. The excluded A100 had an external process throughout all 7,575 device-ownership samples, with 0% sampled compute utilization.

At this checkpoint the grid included all 60 mixed comparisons and nine homogeneous comparisons, or 23/24 placements for each of A, B and C. The three pending cells per algorithm were the all-A100 split-drafter controls. The mixed A100-verifier placements have a different outcome, with measured wins on all three workloads as detailed below.

**December 1 checkpoint.** The sweep stopped with 46/72 placement–workload comparisons saved, or 92 scored SD/SSD cells per heatmap. This included all 30 mixed A100-verifier comparisons. At that checkpoint, 23 mixed v6e-verifier comparisons and three homogeneous split-drafter A100 controls remained. The interrupted C run used a v6e verifier with GPU target prefill and GPU draft prefill/decode on separate chips. That attempt saved zero complete requests.

**December 3 workload C checkpoint.** The seven outstanding mixed C comparisons brought the grid to 53/72 and C to 23/24. All 140 new speculative outputs matched greedy on their placement. Neither SD nor SSD beat both greedy latency bounds in these seven comparisons. Only the all-A100 split-drafter control remained for C.

The sweep reran the interrupted C placement from the start. Six of ten outputs in each speculative arm also matched standalone greedy. SD reached 0.856× TTFT and 0.649× TPOT relative to placement-matched greedy. SSD reached 0.861× and 0.648×, respectively.

**Workload B checkpoint.** All eight remaining mixed B comparisons completed, bringing the grid to 61/72. All 160 new SD and SSD outputs matched greedy on their placement. None of these sixteen speculative arms improved both latency bounds. B and C each had 23/24 measured placements, with their all-A100 split-drafter controls still queued.

In the resumed mixed trials, the GPU worker sees A100s 0–2 by UUID. GPU 3 is excluded and may be reserved by a different process. The CSV reports this condition, the number of ownership samples with an external context on GPU 3, and its maximum sampled utilization. The run guard checks for competing processes on the reserved A100s and records the chips the worker actually used. The measured SSH transport, TPU verifier, ten arrivals and same-placement controls are shared with the earlier trials. All-A100 comparisons still require all four GPUs to be free.

[TTFT figure](../figures/verification/k5-grid-ttft.png) · [TPOT figure](../figures/verification/k5-grid-tpot.png) · [Scores, exact-token counts, SLO passes and source runs](../results/verification/k5-grid.csv)

![Time to first token relative to placement-matched greedy](../figures/verification/k5-grid-ttft.png)

![Time per output token relative to placement-matched greedy](../figures/verification/k5-grid-tpot.png)

## Mixed placements with an A100 verifier

All 30 mixed A/B/C comparisons with an A100 verifier finished. All 600 speculative output streams matched their placement’s greedy control. Of those, 432 also matched standalone A100 greedy. The ten-request replay provides one observation for each layout and workload.

| Workload | Mixed placements where SD beat greedy on both bounds | Mixed placements where SSD beat greedy on both bounds |
| --- | ---: | ---: |
| A · 1,472 output tokens | 4/10 | 4/10 |
| B · 320 output tokens | 2/10 | 2/10 |
| C · 64 output tokens | 2/10 | 2/10 |

On A, moving only draft prefill to v6e let SSD reach **53.40 s TTFT / 16.16 ms TPOT** versus **133.78 s / 26.38 ms** for greedy on the same placement. All ten outputs also matched standalone A100 greedy. The same split lost on B and C. Keeping the whole drafter and verifier together on A100 and moving target prefill to v6e improved both bounds on all three workloads. That configuration matched placement-greedy on all ten requests per workload. The corresponding standalone match counts were 2/10 on A, 6/10 on B and 8/10 on C.

**Full 72/72 checkpoint (December 04, 2026).** All 26 outstanding comparisons finished. The grid contains 144 SD/SSD arms. 1,440/1,440 complete speculative outputs matched greedy on their own placement. The final three comparisons are the all-A100 split-drafter controls for A, B and C.

## Read the grid

- Each row assigns target prefill, draft decode and target verification to A100 GPUs (G) or v6e TPUs (T). Each column selects whether the drafter stays together or runs its prompt prefill separately on a GPU or TPU. A whole drafter leaves room for two target-prefill replicas. A split drafter uses one chip for each of the four roles.
- Frozen greedy reserves the same chips and emits one token at a time. SD lets Qwen3-0.6B propose up to five tokens per round. SSD also predicts the next round while the target verifies the current one. A wrong prediction includes its rollback and retry time.
- The A100 verifier uses fixed cuBLASLt plans to process multiple token rows in the QKV and MLP gate/up projections. The v6e verifier uses the token-checked JAX implementation that groups the final vocabulary projection. The devices use different kernels. Each group has its own measured greedy control. [Verifier implementations and correctness tests](native.md)
- Each arm replays the first ten arrivals from Jan’s committed Poisson traces with seed 1234. A is 576 input / 1,472 output tokens at 5 requests/s. B is 1,728 / 320 at 8.5 requests/s. C is 1,984 / 64 at 11.5 requests/s. All ten run to completion on the frozen, single-lane scheduler. Queueing, cross-VM KV transfers and repeated draft/verify messages are timed.
- Within each arm, the TTFT and TPOT bounds jointly cover at least nine of the ten requests. Of the feasible pairs, we minimize the larger bound relative to its workload SLO. Dividing each greedy bound by the corresponding speculative bound gives the two plotted speedups. The CSV also gives the lowest individually attainable TTFT and TPOT with their companion bounds.
- A numeric cell requires all ten speculative token streams to match greedy on that placement. An asterisk means at least one stream differs from the independent standalone greedy run on the verifier’s hardware. A dagger records a completed run with a placement-greedy mismatch. A dot indicates a pending measurement. Each pair of figures states its coverage out of 72 placement–workload combinations (24 placements × 3 workloads, each with SD and SSD).

## Reproduce

From the repository root, run the following command with Python and Matplotlib. It reads measured request traces, checks run eligibility, token IDs, verify events, request timing and arrivals, then rebuilds the CSV and both PNG/PDF figures. Add `--require-complete` to require all 72 comparisons.

```bash
python3 experiments/05-spec-disaggregation/scripts/plot_k5_grid.py
```

The source column in the CSV identifies each archive and run directory. The original four-A100 whole-drafter controls and the earlier v6e runs are reused. Fresh archives under `runs/verification/k5-grid-*.zip` contain the original timed requests, token streams, hardware receipts and SHA-256 manifests. The two original archives also contain the pinned verifier source and pilot results. [A100 controls](../runs/verification/a100-verifier.zip) · [v6e controls](../runs/verification/tpu-verifier.zip) · [Placement launchers and packaging](../runs/verification/k5-grid-source.zip)
