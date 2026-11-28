# A v6e drafter across the real link, with the fast verifier (workloads A, B, C)

Status: run twice; result drafted, the finding awaits Andrew's wording. Owner: Andrew.
2026-11-28. Base: branch `andrew/link-map` at `3a9cf55`. The second of the
two heterogeneous runs Andrew asked for. Follows `08-link-map` and
`09-ssd-link`, whose drafter runs kept every chip on one host and injected
the round trip.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): experiments 08 and 09 predict
  what a remote drafter costs from an emulated delay. The one remote
  drafter we can actually build is a v6e on the TPU VM, 33 ms of round trip
  away over SSH. Running it with the fast verifier is the only test of those
  predictions on real heterogeneous hardware over a real link, and it has
  not been run: Gabe's cross-host runs on Jan's workloads used the slower
  sequential verifier, under which drafting loses even colocated.
- Claim (one sentence, could be false, has a quantity): with the target on
  A100s, the cuBLASLt verifier and the whole drafter on a v6e across the SSH
  link, ordinary drafting on A still beats no drafting, at about 12.2 ms
  per token against 13.2, and loses on B and C, at about 15.8 and 24.5 ms
  per token.
- Take-away if it holds: the latency budget from the emulated runs carries
  over to a real remote accelerator; on answer-heavy work a drafter one
  region away still pays, barely, and everywhere it is far slower than a
  drafter beside the verifier (5.0, 6.9, 10.3 ms per token).
- Take-away if it fails: a real cross-host drafter costs more per call than
  a round trip plus its compute, and the emulated budget is optimistic.
- Shared conventions (workload, metric definitions, thresholds, units): as
  experiments 08 and 09. Jan's A, B, C, the same ten requests; draft depth
  5; decode time per output token for one stream, median of ten requests;
  placement GGTG "direct" in Gabe's naming: two A100s prefill the target,
  one v6e holds the whole drafter, one A100 verifies. The baseline is
  greedy on the same placement.

## 2. Model and prediction

- Simple model: decode time per token = colocated drafting + drafter calls
  per token x cost of a call across the link. Calls per token are 0.187,
  0.266 and 0.444 on A, B and C (experiment 08). The cost of a call is
  taken from Gabe's real GGTG runs with the sequential verifier, where each
  drafter call added 38.2, 33.6 and 31.9 ms to the all-A100 run
  (`08-link-map/anchor.py`); that figure already holds the round trip, the
  v6e's slower drafting and any slowdown after waiting. So: A 5.02 + 0.187
  x 38.2 = 12.2; B 6.90 + 0.266 x 33.6 = 15.8; C 10.31 + 0.444 x 31.9 =
  24.5 ms per token. Greedy is 13.2.
- Leaves out, on purpose: whether the per-call cost differs under the fast
  verifier (the chips wait for different lengths); SSD; the split-drafter
  layout, which moves a draft cache across the link.
- Reference, and why it is trusted: Gabe's real cross-host runs of these
  ten requests (30 requests, R^2 0.9992 for a fixed cost per call), and the
  colocated cuBLASLt runs reproduced twice within 0.7%.
- First guess (2026-11-28, before discussion): Andrew: none stated; he asked
  for the run. Claude: A wins by about 8%, B and C lose.
- Agreed prediction (2026-11-28, before running): A 12.2, B 15.8, C 24.5 ms
  per token, greedy 13.2. A's margin is 1.0 ms per token; a per-call cost
  3 ms higher than assumed would halve it.
- If the claim were false we would see: A at or above 13.2 ms per token.

## 3. Design

- Varies: nothing within a workload; this is one real point per workload,
  set against its own greedy run and against the predictions.
- Held fixed: placement GGTG direct, draft depth 5, cuBLASLt verifier,
  engine tree `3b38397` on both hosts, the ten requests and arrivals.
- Baselines (reference / model / bound): greedy on the same placement; the
  model's three numbers; colocated drafting from experiments 08 and 09.
- Confounds (removed, or accepted with direction): the v6e drafter proposes
  slightly differently in a few rounds (5 of 30 requests in Gabe's runs), so
  rounds can differ by about 1%. Greedy across this placement matched
  all-A100 greedy within 0.4% in Gabe's runs.
- Noise floor (identical runs differ by): colocated runs repeat within
  0.7%; cross-host repeats are not measured here. If A lands within 3% of
  greedy the run is repeated before it is called either way.
- Runs: greedy and drafting for each workload, six arms, about 20 minutes.
- Command, seed, environment, output path: `python
  experiments/11-v6e-drafter/run_gpu.py --out ~/andrew/link-map-gpu/v6e-drafter`
  on the GPU host. It runs Gabe's `loaded_entry.py gpu-mixed` from
  experiment 08's entry (so the cuBLASLt verifier is installed) and starts
  his `mixed_serving.py` on the TPU VM through `peer.sh`, our copy of his
  peer script with the JAX cache under `~/andrew` (seeded from his, read
  only). It refuses to start while either host is in use.

## 4. Target figure

One row is enough; the result is three numbers per workload.

```
decode ms per token     colocated   predicted   measured    greedy
A                          5.0        12.2         ?         13.2
B                          6.9        15.8         ?         13.2
C                         10.3        24.5         ?         13.2
```

Drawn as a dot plot on experiment 09's axes if it is used in the story: the
measured point at a 33 ms round trip beside the emulated SD line.

- Caption (the take-away): a real v6e drafter one region away lands where
  the emulated delay said it would.
- False-claim version would show: the measured points well above the
  emulated line.

## 5. Checks

- Known-answer (null, hand-computable, injected): greedy on this placement
  within 1% of all-A100 greedy (13.2 ms per token); every output matches
  greedy on the same placement.
- Accounting (parts to log, and the sum they should give): rounds per
  request within about 1% of the colocated run; ten requests in, ten out.
- Raw data kept: every arm's rows under `~/andrew/link-map-gpu/v6e-drafter/`.
- Regime, and how the run confirms it: one stream at a time; both hosts
  free of other jobs at the start and after each arm.
- Confirmatory metrics: decode ms per token of drafting and greedy on A, B
  and C. Exploratory: per-call cost under the fast verifier, TTFT.

## Design changes after the pilot or after seeing data

- 2026-11-28, after the first pass: workload B came out 10% above its
  prediction and no cross-host noise figure existed, so the whole experiment
  was run a second time, unchanged, to measure how much identical runs
  differ. The card's repeat rule (A within 3% of greedy) was not triggered.

<!-- The result section is appended here by results-interpretation. -->

## 6. Result

Interpreted 2026-11-28, in draft: the tables are observed values; the finding
and the retro are Claude's wording and wait for Andrew's. Two passes of six
arms ran from 03:11 to 03:24 and from 03:25 to 03:37 UTC, from commit
`947119e`, on the GPU host and the TPU VM, both free of other jobs. Raw
files: `~/andrew/link-map-gpu/v6e-drafter/` and `v6e-drafter-repeat/`; in the
repository, `results/measured.csv` and `results/runs.tar.gz`. Scored by
`run_gpu.py --score`; figure `figures/v6e_drafter.png`.

### Can the measurement be trusted?

| Check | Expected | Observed | Holds? |
|---|---|---|---|
| Greedy on this placement equals all-A100 greedy | 13.2 ms per token, within 1% | 13.16 to 13.24 in six runs | yes |
| Drafting outputs match greedy on the same placement | all 60 | all 60 | yes |
| Rounds within about 1% of the colocated runs | 3,051, 842, 227 | 3,048, 840, 225 in both passes | yes |
| Both hosts free at the start and after each arm | free | free | yes |

- Noise floor, measured: the two passes agree request by request within
  0.2% on A and 0.5% on C. On B every request is 5 to 6% slower in the first
  pass than in the second; the whole arm ran with a higher cost per drafter
  call (39.6 against 36.0 ms). The cause of that shift is not known.
- Regime during the run: one stream at a time.

### Did the claim hold?

| Metric (confirmatory) | Predicted | Measured (pass 1, pass 2) | Difference | Noise floor |
|---|---|---|---|---|
| A, drafting, ms per token | 12.2 | 12.00, 12.01 | -1.6% | 0.2% |
| A, against no drafting | wins | about 9% faster than 13.17 | | |
| B, drafting | 15.8 | 17.40, 16.43 | +10.1%, +4.0% | 5.6% between passes |
| B, against no drafting | loses | 32% and 24% slower | | |
| C, drafting | 24.5 | 25.19, 25.24 | +2.8%, +3.0% | 0.5% |
| C, against no drafting | loses | 90% slower | | |

- Verdict: held. A real v6e drafter across the SSH link still beats no
  drafting on A, and loses on B and C. A is within 2% of its prediction; B
  and C are above theirs.

### Deviations

| Deviation | Size (x noise) | Class | Mechanism | Confirming measurement |
|---|---|---|---|---|
| B and C cost more per drafter call than assumed: 36.0 to 39.6 ms on B and 34.1 ms on C, against 33.6 and 31.9; A costs 37.4 against 38.2 | C: about 6; B: within its own pass-to-pass shift | wrong input | the per-call cost was taken from runs with the sequential verifier; under the fast verifier it is 2 to 6 ms higher on B and C | done for the size, from the per-request times of both passes; the reason is not established |
| B's first pass is 5.6% slower than its second, uniformly across requests | | not classified | an arm-level shift of 3.6 ms per call | not done; a third pass, or logging the link's round trip beside each arm, would tell |

### Finding

- Finding (one sentence, Claude's draft): with the target on A100s and the
  fast verifier, a real v6e drafter 33 ms away over SSH still makes
  answer-heavy work 9% faster than no drafting (12.0 against 13.2 ms per
  token on A) and makes B and C slower (16 to 17 and 25 ms per token), which
  is where the emulated delay put it within 2 to 10%; beside the verifier
  the same drafting takes 5.0, 6.9 and 10.3 ms per token.
- Scope: tested with real hardware on both sides and the real link, Jan's A,
  B and C (ten synthetic prompts each), draft depth 5, ordinary drafting,
  two passes. Not tested: SSD across the real link, the split-drafter
  layout, real prompts, any round trip other than this link's.
- Take-away line and figure, for a later story: a real v6e drafter one
  region away lands close to where the emulated delay put it
  (`figures/v6e_drafter.png`).

### Exploratory observations (hypotheses, not findings)

- The cost of a drafter call across the link is 34 to 40 ms against a probed
  round trip of 33.2 ms, so a real remote drafter pays 1 to 6 ms per call
  beyond the round trip.
- One arm shifted by 3.6 ms per call between passes while the others
  repeated within 0.5%; the link may not be as steady as the probes suggest.

### Retro

- Predicted wrongly, and what would have let me predict it. Claude: B by 4
  to 10% and C by 3%; the per-call cost was borrowed from runs with a
  different verifier, which the card listed as left out. Andrew made no
  prediction for this run.
- First reading of the results that changed, and what changed it. After the
  first pass B looked like a clear miss; the second pass showed that B alone
  moves by 5.6% between identical runs.

### Next

- Gabe's real coding prompt with the delay, then across the real link.
- A third pass with the link's round trip logged, if B's shift matters.
