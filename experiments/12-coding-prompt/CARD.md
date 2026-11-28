# The drafter's latency budget on a real coding prompt

Status: designed, predictions written; runs not started. Owner: Andrew.
2026-11-28. Base: branch `andrew/link-map` at `3177c5d`. Follows
`08-link-map`, `09-ssd-link` and `11-v6e-drafter`, all on Jan's synthetic
prompts. The last of the follow-ups Andrew asked for.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): the drafter's latency budget
  follows how many drafted tokens are accepted per round, and on Jan's
  synthetic prompts acceptance rises along the answer (about 2.5 to 3 tokens
  per round in the first 63 output tokens, 4.6 to 5.7 after). Someone using
  these numbers needs to know whether real text behaves the same, and where
  the budget lands for it.
- Claim (one sentence, could be false, has a quantity): on Gabe's real
  coding prompt (8,192 tokens in, 1,024 out) with an A100 drafter and the
  round trip injected, ordinary drafting breaks even with greedy at a round
  trip of about 32 ms (31 to 34): it wins at 25 ms, loses at 45 ms, and at
  33.2 ms, our SSH link's round trip, is within 3% of greedy either way.
- Take-away if it holds: the budget rule carries from synthetic prompts to
  real text, and for real code a drafter one region away sits on the line.
- Take-away if it fails: real text spends its rounds differently, and the
  rule's inputs cannot be read off a colocated run.
- Shared conventions (workload, metric definitions, thresholds, units): as
  experiment 08's drafter half, on one prompt: Gabe's "coding" shape from
  `paper-controls.zip`, four A100s (GGGG, direct), cuBLASLt verifier, draft
  depth 5, Qwen3-8B target and 0.6B drafter. Metric: decode time per output
  token for one isolated request. Round trip is the delay added to every
  call to the drafter.

## 2. Model and prediction

- Simple model: ms per token = colocated drafting + drafter calls per token
  x round trip + the slowdown after waiting. Gabe measured 7.47 s for the
  request colocated (7.30 ms per token over 1,023 tokens) in 216 rounds, so
  218 calls and 0.213 calls per token; greedy took 14.89 s (14.55 ms per
  token). The slowdown is taken from experiment 08, about 2.5 ms per round
  once the wait is 10 ms or more, 0.5 ms per token here. Break-even:
  (14.55 - 7.30 - 0.5) / 0.213 = 31.7 ms; 34.0 ms without the slowdown.
- Leaves out, on purpose: SSD; a v6e drafter (Gabe's real run across the
  link took 18.23 s, 17.8 ms per token, with drafting 3 ms per token slower
  on the v6e); more than one prompt.
- Reference, and why it is trusted: Gabe's colocated and greedy runs of this
  prompt on the same chips with the same verifier, and experiments 08 and
  09, where injected delays matched their predictions within 6%.
- First guess (2026-11-28, before discussion): Andrew: none stated; he asked
  for the run. Claude: the claim, and that tokens per round are about the
  same early and late in a real answer (within 20%), unlike Jan's prompts.
- Agreed prediction (2026-11-28, before running), ms per token:

  | Round trip (ms) | 0 | 15 | 25 | 33.2 | 45 | greedy |
  |---|---:|---:|---:|---:|---:|---:|
  | Predicted | 7.30 | 11.0 | 13.2 | 14.9 | 17.4 | 14.55 |

- If the claim were false we would see: drafting losing at 25 ms or winning
  at 45 ms.

## 3. Design

- Varies: the round trip added to each drafter call: 0, 15, 25, 33.2, 45 ms.
- Held fixed: the prompt, chips, verifier, draft depth, engine tree
  `3b38397`.
- Baselines (reference / model / bound): greedy on the same chips; the
  model's line; Gabe's colocated run.
- Confounds (removed, or accepted with direction): one prompt, so the result
  says nothing about how real prompts vary. Greedy runs through the same
  runner in its own process, as Gabe's matched control did.
- Noise floor (identical runs differ by): each arm serves the prompt three
  times in a row; the spread of the three is the yardstick.
- Runs: six arms of three requests, about 10 minutes on four A100s.
- Command, seed, environment, output path: `python
  experiments/12-coding-prompt/run_gpu.py --out
  ~/andrew/link-map-gpu/coding`, then `--score` on the same directory. It
  runs Gabe's `paper_serving.py` with the cuBLASLt verifier installed as his
  `march-cublaslt-k5-GGGG` job does, and experiment 08's delay wrapper on
  the drafter. Refuses to start while any GPU is in use.

## 4. Target figure

Experiment 09's axes, one panel: the predicted line, the five measured
points, greedy as a horizontal line, and Gabe's real v6e point at 33 ms.

- Caption (the take-away): on a real coding prompt a drafter stops paying at
  a round trip of about 32 ms.
- False-claim version would show: the points crossing greedy well away from
  32 ms.

## 5. Checks

- Known-answer (null, hand-computable, injected): round trip 0 reproduces
  Gabe's 7.47 s within 2%, greedy his 14.89 s within 1%; every output
  matches the archived greedy tokens; 216 rounds at every round trip.
- Accounting (parts to log, and the sum they should give): added time =
  calls x round trip plus the slowdown, per request.
- Raw data kept: every row with per-call timings.
- Regime, and how the run confirms it: one isolated request at a time.
- Confirmatory metrics: ms per token at the five round trips and for
  greedy; the break-even read between the bracketing points.
  Exploratory: tokens per round in the first 63 output tokens against the
  rest.

## Design changes after the pilot or after seeing data

<!-- The result section is appended here by results-interpretation. -->
