# Does SSD need the drafter closer than SD does? (workloads A, B, C)

Status: designed, predictions written; GPU runs not started. Owner: Andrew.
2026-11-28. Base: branch `andrew/link-map` at `5d47a38`. Follows
`08-link-map`, which tested ordinary drafting (SD) only.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): experiment 08 says a remote
  drafter is a distance problem and that the drafter belongs beside the
  verifier. SSD is the faster way to draft when colocated. Someone who is
  tempted to put a drafter on other hardware needs to know whether the
  faster scheme makes the distance problem better or worse.
- Claim (one sentence, could be false, has a quantity): wherever SSD
  forecasts, it needs the drafter closer than SD does. On A its break-even
  round trip against greedy is 30 ms where SD's is 44 ms, and it stops
  beating SD at 14 ms; on B 21 ms against 24 ms, and 13 ms; on C, where it
  forecasts in one round in ten, SSD and SD stay within 2% of each other at
  every round trip.
- Take-away if it holds: the scheme that is fastest next to the verifier is
  the first to lose across a link, because it talks to the drafter more
  often; speed bought by overlapping work is spent on round trips.
- Take-away if it fails: either SSD hides the round trip behind verification
  better than the model allows (it tolerates as much distance as SD, or
  more), or it loses even where it does not forecast.
- Shared conventions (workload, metric definitions, thresholds, units): as
  experiment 08's drafter half. Jan's A, B, C; four A100s; two target-prefill
  chips, one whole drafter, one verifier; draft depth 5; cuBLASLt verifier;
  Qwen3-8B target and 0.6B drafter. Metric: decode time per output token for
  one request with the decode lane to itself, median of ten requests. This
  is the speed of one stream on an engine that serves one request at a time.
  Round trip is the delay added to every call to the drafter. SSD's
  predictor of the verifier's answer runs on the verifier host's CPU and is
  not behind the link.

## 2. Model and prediction

- Simple model: per round, SD makes one call to the drafter (propose) and
  then verifies, so it pays one round trip. SSD (`physical_serving.py`,
  `serve_one`), when its predictor is confident, starts a forecast beside
  verification, waits for both, then sends a resolve; if the forecast was
  right the next round skips its propose, if wrong it proposes again. So a
  forecast round pays the part of (forecast + round trip) that outlasts
  verification, plus one round trip for the resolve, and a wrong one a third
  for the new propose. Colocated, the forecast (13.2 ms) finishes 0.9 ms
  before verification (14.1 ms), which is why SSD is faster there; with any
  round trip above 0.9 ms it finishes after. Measured on four A100s (Gabe):
  SSD forecasts in 67%, 34% and 10% of rounds on A, B and C and is right
  about nine times in ten. Per round that is 1.08 calls in series plus 0.67
  beside verification on A, against 1.01 for SD.
- Leaves out, on purpose: the slowdown of compute after a chip has waited
  (experiment 08 measured about 2.5 ms per round for SD; unknown for SSD); a
  resolve that rides with the next call instead of taking its own round
  trip (Gabe's "coalesced" variant, which is not what this job runs); a
  predictor behind the link; drafter hardware other than an A100.
- Reference, and why it is trusted: Gabe's colocated four-A100 runs of the
  same ten requests in greedy, SD and SSD, and experiment 08's SD runs with
  the same injected delay, which matched their prediction within -0.4% to
  +6.0%.
- First guess (2026-11-28, before discussion): Andrew: SSD requires even
  more locality, because it proposes more frequently and can be rejected
  even faster; in general, the faster the drafter, the faster it needs to
  get its result to the verifier, and so the lower the latency it needs.
  Claude: SSD beats SD below a round trip of about 14 ms and loses above it,
  unless the resolve rides with the next call; no difference on C.
- Agreed prediction (2026-11-28, before running): the numbers in the claim,
  from `ssd.py`. Both guesses point the same way on A and B. They differ on
  the reason: Andrew's is that a faster drafter needs lower latency; the
  model's is that SSD makes about 1.75 trips per round on A instead of one.
  Where the two reasons part: on C, SSD is no faster than SD and makes the
  same number of trips, and the model says no difference; and experiment
  08's SD runs already show the fastest drafting (A) tolerating the largest
  round trip. At the GPU points, ms per token (SD / SSD):

  | Workload | Round trip (ms) | SD | SSD | Greedy |
  |---|---:|---:|---:|---:|
  | A | 0 / 6 / 20 / 33.2 | 5.02 / 6.14 / 8.76 / 11.23 | 3.09 / 4.99 / 9.73 / 14.20 | 13.17 |
  | B | 0 / 8 / 25 | 6.90 / 9.04 / 13.57 | 5.61 / 8.54 / 14.93 | 13.24 |
  | C | 0 / 4 / 10 | 10.31 / 12.06 / 14.68 | 10.41 / 12.16 / 14.77 | 13.30 |

  The sharpest point is A at 33.2 ms, the round trip of our SSH link: SD
  should still beat greedy and SSD should not.
- If the claim were false we would see: SSD below SD at 20 and 33.2 ms on A
  (the round trip hides behind verification), or SSD clearly above SD on C.

## 3. Design

- Varies: the round trip added to each drafter call, and the mode (SD, SSD).
  Points as in the table.
- Held fixed: workloads, the ten requests and their arrivals, chips, draft
  depth, verifier, engine tree `3b38397`, the launcher and delay wrapper of
  experiment 08 (which already wraps forecast and resolve).
- Baselines (reference / model / bound): greedy on the same chips; the
  model's two curves; the colocated runs at round trip 0.
- Confounds (removed, or accepted with direction): SD is rerun in the same
  session so that the comparison does not span two nights. Jan's prompts are
  synthetic and their answers repetitive, which probably makes the
  predictor right more often than on real text; that inflates both SSD's
  colocated lead and its number of trips. The chip slowdown after waiting
  may differ between the modes, direction unknown.
- Noise floor (identical runs differ by): the SD arms at A 0 and 33.2 ms, B
  0 ms and C 0, 4 and 10 ms repeat experiment 08's runs of the previous
  night; their differences are the yardstick. Gabe's order-reversed repeats:
  median 0.2%, at most 4.2%.
- Runs: 3 greedy + 10 SD + 10 SSD arms of ten requests, about 50 minutes on
  four A100s.
- Command, seed, environment, output path: predictions,
  `PYTHONPATH=. python experiments/09-ssd-link/ssd.py`. GPU,
  `python experiments/09-ssd-link/run_gpu.py --out ~/andrew/link-map-gpu/ssd`,
  which refuses to start while any GPU is in use. Scoring, `ssd.py --score
  ~/andrew/link-map-gpu/ssd`. Figure, `plot.py`.

## 4. Target figure

```
decode ms per token          A                    B                   C
      |                  SSD /                 /  /               //
 13.2 |- - - - - - - - - - -/- - - greedy - - /- / - - - - - - -//- - - -
      |                 /  / SD            / /                //
      |              / /                 //                 //  SD and SSD
      |          / /                   //                 //    together
  5.0 |SD  . /                       /
  3.1 |SSD /
      +----|------|-----|---->   +----|-----|---->     +---|----|---->
           14     30    44            13    21-24           7   round trip (ms)
```

- Caption (the take-away): SSD is the faster scheme beside the verifier and
  the first to lose across a link.
- False-claim version would show: the SSD line staying under the SD line on
  A, or the two lines apart on C.

## 5. Checks

- Known-answer (null, hand-computable, injected): at round trip 0 the runs
  reproduce Gabe's colocated SD and SSD (5.02 and 3.09, 6.90 and 5.61, 10.31
  and 10.41 ms per token) within 1%. By hand, A at 20 ms: SSD adds about
  (1.08 + 0.67) x 20 = 35 ms per round; at about 4.8 tokens per round that
  is about 7 ms per token on top of 3.1, near the model's 9.7. Injected:
  every row records its round trip.
- Accounting (parts to log, and the sum they should give): forecasts and
  hits per request are the same at every round trip, since the delay does
  not change what is predicted; outputs match the greedy reference; ten
  requests in, ten out.
- Raw data kept: every arm's rows with per-call timings, under
  `~/andrew/link-map-gpu/ssd/`.
- Regime, and how the run confirms it: one stream at a time; nothing else on
  the GPUs, checked after each arm.
- Confirmatory metrics: SSD's and SD's break-even round trip against greedy
  on A and B; the round trip at which SSD stops beating SD on A and B; the
  largest SSD-to-SD difference on C. Exploratory: per-call timings, the
  slowdown after waiting in each mode, TTFT.

## Design changes after the pilot or after seeing data

- 2026-11-28, before any run, decided by Andrew: the runs use SSD as Gabe's
  pinned engine implements it and as his results report it, with the resolve
  as its own call. The variant in which the resolve rides with the next call
  is not added as an arm. So the finding will describe this implementation's
  messaging; it will not say whether SSD in general needs more locality. In
  the model the resolve's own round trip is most of the reason SSD loses to
  SD beyond about 14 ms, and on Gabe's real cross-machine runs the riding
  variant cut workload A's time by about 20% (210.92 to 169.36 s TTFT, 78.11
  to 66.64 ms TPOT). A follow-up if the result is to be stated about SSD
  itself.

<!-- The result section is appended here by results-interpretation. -->
