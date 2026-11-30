# Walk the line: real chips along the whole bandwidth curve (workloads A, B, C)

Status: run and interpreted on 2026-11-29. Designed and agreed by Andrew the
same day. Owner: Andrew. Base: branch
`andrew/link-map`. Follows `07-link-goodput` (the line) and `08-link-map`
(the real-chip points at the crossing).

## 1. Purpose and claim

- Purpose (who cares, what changes for them): the story's central figure
  draws sustainable rate against link bandwidth. Its line is the calculator's
  prediction from end to end. Real chips have tested it only where it crosses
  colocation (four bandwidths per workload, at the colocated rate, pass or
  fail). A reader who asks "is the ramp real, is the plateau real" has only
  the model to go on.
- Claim (one sentence, could be false, has a quantity): on real A100s with
  the link emulated, the split's sustainable rate is within 10% of the line
  at every tested bandwidth from 2 to 60 Gb/s: at each of 12 bandwidths the
  run at 0.9 times the line's rate meets the limits (90% attainment) and the
  run at 1.1 times does not.
- Take-away if it holds: real compute behind the model's link reproduces the
  prediction along the whole curve, ramp, knee and plateau, to within 10%,
  not only at its crossing.
- What this run is and is not (agreed with Andrew, 2026-11-29): the chips
  are real and the link is the model's own shared pipe, the rule the
  prediction also uses. On the ramp, where the link is the limit, agreement
  is therefore close to built in; the run shows that compute measured alone
  and merged by the calculator behaves like compute running together. It
  does not test the queueing itself; experiment 13's rerun does, on the real
  link. Andrew: "showing that the model fits what's predicted is what
  matters". The figure's dots are labelled real compute, modelled link.
- Take-away if it fails: where it fails says what to fix. On the ramp the
  link and its queue are at fault; on the plateau the compute timings.
- Shared conventions (workload, metric definitions, thresholds, units): as
  experiments 07 and 08. Jan's A (576 in / 1,472 out, 1P/3D, 180 s), B
  (1,728 / 320, 2P/2D, 60 s), C (1,984 / 64, 3P/1D, 60 s); his TTFT limits
  and TPOT 26 ms; 64 decode slots; a rate passes at 90% attainment. "The
  line" is experiment 07's goodput for seed 1234. A100s on both sides of the
  link; the link is one shared first-come-first-served pipe (DESIGN.md, D3),
  latency 50 us.

## 2. Model and prediction

- Simple model: experiment 07's. Sustainable rate = min(compute limit, what
  the link carries inside the latency limits). On the ramp the link is the
  busy resource, so 10% more load than the line overfills it and 10% less
  leaves headroom.
- Leaves out, on purpose: everything on experiment 06's list; the slow
  prefill mode of an idle A100 (DESIGN.md, section 9), which matters at the
  low rates of the ramp, where prefill chips sit idle; the worker loop's
  per-request overhead, which matters near the plateau.
- Reference, and why it is trusted: experiment 08's 16 A100 runs matched the
  calculator's attainment within 0.9 points. Jan's real on-node ladders
  bracket the plateau: B passes at 12 req/s (98.5%) and fails at 13 (62.3%);
  C passes at 18 (98.2%) and fails at 20 (46.8%); A passes at 5.5 and fails
  at 6.
- First guess (2026-11-29, before the design): Andrew: none stated.
  Claude: every ramp point as predicted, C's plateau the likeliest miss,
  because the calculator's ceiling for C is 9% above Jan's measurement.
- Agreed prediction (2026-11-29, before running; Claude's numbers from the
  calculator, seed 1234; Andrew agreed the design without changing them). Attainment at 0.9 and
  1.1 times the line:

  | Workload | Bandwidth (Gb/s) | Line (req/s) | 0.9 x: rate, attainment | 1.1 x: rate, attainment | Failures at 1.1 x |
  |---|---:|---:|---|---|---|
  | A | 2 | 2.82 | 2.53, 100% | 3.10, 19% | TTFT |
  | A | 20 | 5.78 | 5.21, 100% | 6.36, 42% | TTFT |
  | B | 5 | 2.08 | 1.87, 100% | 2.29, 29% | TPOT |
  | B | 10 | 4.61 | 4.15, 100% | 5.07, 20% | TPOT |
  | B | 14 | 6.63 | 5.97, 100% | 7.30, 21% | TPOT |
  | B | 23 | 10.85 | 9.77, 100% | 11.94, 11% | TPOT, some TTFT |
  | B | 40 | 12.58 | 11.32, 99.7% | 13.84, 32% | TPOT, some TTFT |
  | C | 14 | 4.58 | 4.12, 95.2% | 5.04, 71% | TPOT |
  | C | 20 | 7.15 | 6.43, 98.4% | 7.86, 62% | TPOT |
  | C | 36 | 13.56 | 12.21, 99.9% | 14.92, 49% | TPOT |
  | C | 45 | 17.39 | 15.65, 100% | 19.12, 38% | TPOT, some TTFT |
  | C | 60 | 19.93 | 17.94, 99.2% | 21.93, 51% | TTFT |

  Checked against Jan's ladders after the first guess: the plateau rates
  (11.32 and 13.84 on B, 17.94 and 21.93 on C, 5.21 and 6.36 on A) sit on
  the sides of his real pass and fail rates that the table predicts, so the
  first guess about C's plateau is withdrawn. The weakest point is now C at
  14 Gb/s and 0.9 times: 95.2% predicted on 248 requests, 12 failures
  predicted where 24 would fail the run.
- If the claim were false we would see: a filled dot above the line or a
  hollow one below it. On the ramp that means the real queue costs more or
  less than the pipe's; on the plateau, that compute is off.

## 3. Design

- Varies: bandwidth of the emulated link (12 values over the three
  workloads) and, at each, the rate: 0.9 and 1.1 times the line.
- Held fixed: workloads, splits, A100 compute on both sides, 64 slots, seed
  1234, latency 50 us, shared link, Jan's run lengths and limits, the live
  simulator as in experiment 08 (`run_experiment.py --sim-inter`).
- Baselines (reference / model / bound): Jan's on-node ladders; the line;
  experiment 08's crossing points, which stay on the figure.
- Confounds (removed, or accepted with direction): one arrival seed, the
  line's own seed, so the runs test the line for these arrivals; across
  seeds the line moves by up to 1.3 Gb/s at the crossing. Low-rate points
  have few requests (113 at B, 5 Gb/s), so one or two requests are a point
  of attainment; the predicted margins there are 10 points or more except at
  C, 14 Gb/s. C at 10 Gb/s was dropped: 94.8% against 87.2% on 115 and 141
  requests cannot separate pass from fail.
- Noise floor (identical runs differ by): the two closest calls are run
  twice: C at 14 Gb/s, 0.9 times, and C at 60 Gb/s, 0.9 times. Experiment 10
  repeated one run within 0.4 points.
- Runs: 24 runs and 2 repeats. Load 34 minutes (A's four runs take 180 s
  each), about 50 minutes with model loading, on four A100s.
- Command, seed, environment, output path: `experiments/14-walk-the-line/run_gpu.sh`
  (`--dry-run` prints the 26 commands), on the pattern of
  `08-link-map/cache_gpu.sh`; it refuses to start while any GPU is in use
  and skips runs whose rows exist. Rows, at the repository root:
  `results/walk-<workload>-<bandwidth>gbps-<rate>rps.jsonl`. Scoring:
  `PYTHONPATH=. python experiments/14-walk-the-line/score.py`, which writes
  `results/measured.csv` in this directory.

## 4. Target figure

The story's bandwidth figure, with two dots at each tested bandwidth: filled
below the line, hollow above it.

```
split / colocated
      |                              o  o        hollow: 1.1 x the line, fails
 1.3  |                        _o____________    line (predicted)
      |                      o/ *  *             filled: 0.9 x the line, passes
 1.0  |---------------------/-*------------------
      |                 o  /*
      |              o   /*
      |            o  _/*
      |        _____/ *
      +------|------|-----|------|------|-----> bandwidth (Gb/s, log)
             5     10    14     23     40
```

- Caption (the take-away): real chips bracket the line within 10% along its
  whole length.
- False-claim version would show: a filled dot above the line, or a hollow
  one below it.

## 5. Checks

- Known-answer (null, hand-computable, injected): by hand, B at 10 Gb/s and
  1.1 times offers 5.07 x 2.04 = 10.3 Gb/s to a 10 Gb/s link, so it must
  fail on TPOT. Null: the two repeats agree within a point.
- Accounting (parts to log, and the sum they should give): requests in equal
  requests out; the busiest 50 deliveries are at least one transfer time
  apart (the pipe carries one cache at a time); failures split between TTFT
  and TPOT as in the table's last column.
- Raw data kept: every request's timeline per run.
- Regime, and how the run confirms it: each pair straddles the edge of the
  limits by construction. Late control messages are counted, with the
  forward path expected clean (controller beside a prefill worker, as in
  experiment 08).
- Confirmatory metrics: pass or fail of the 24 runs. Exploratory:
  attainment against the predicted values, TTFT and TPOT percentiles, the
  slow prefill mode at low rates.

## Design changes after the pilot or after seeing data

## Observed values (2026-11-29, 21:13 to 22:02 UTC; interpretation pending)

The 26 runs ran on four A100s once experiment 13's rerun had finished and no
job was on the GPUs. Raw rows: `~/andrew/link-map-gpu/walk/` (170 MB) and
`results/walk-*.jsonl` at the repository root. Scored by `score.py`, which
wrote `results/measured.csv`. Figure: `../link-story/figures/bandwidth.png`.

| Quantity | Predicted | Observed |
|---|---|---|
| Runs at 0.9 times the line that pass | 12 of 12 | 12 of 12 (95.2% to 100%) |
| Runs at 1.1 times the line that fail | 12 of 12 | 12 of 12 (10.0% to 70.0%) |
| Attainment against the predicted value, all 26 runs | | median difference 0.0 points, largest 7.5 |
| The two largest differences | | B, 40 Gb/s, 1.1 times: 24.8% against 32.3%; C, 36 Gb/s, 1.1 times: 45.5% against 49.0% |
| Repeats (C at 14 and at 60 Gb/s, 0.9 times) | within a point | the same pass counts (236 of 248, 1,067 of 1,077); TPOT p90 24.62 and 24.54 ms, 21.90 and 21.85 ms |

- Checks. Hand case: B at 10 Gb/s and 1.1 times failed on TPOT (243 TPOT
  failures, 1 TTFT). Requests in equal requests out in all 26. The busiest
  50 deliveries are at least 0.993 transfer times apart in every run. Late
  control messages: 2 handoffs in 26 runs, no dispatch message.
- Failures at 1.1 times split between TTFT and TPOT as predicted, except A
  at 20 Gb/s: 679 TTFT and 169 TPOT failures where 666 and 0 were predicted,
  and B at 40 Gb/s: 600 TPOT failures against 537.

<!-- The result section is appended here by results-interpretation. -->

## 6. Result

Interpreted 2026-11-29. Andrew asked to be told the reading directly; the
wording below is Claude's and Andrew agreed to it the same day. Figure:
`../link-story/figures/bandwidth.png`.

### Can the measurement be trusted?

| Check | Expected | Observed | Holds? |
|---|---|---|---|
| Hand case: B at 10 Gb/s, 1.1 times | fails on TPOT | 243 TPOT failures, 1 TTFT | yes |
| Requests in equal requests out | all runs | all 26 | yes |
| Pipe carries one cache at a time | busiest 50 deliveries at least 1 transfer time apart | at least 0.993 in every run | yes |
| Forward control messages on time | none late | 2 handoffs in 26 runs, no dispatch | yes |
| Repeats agree | within a point | the same pass counts; TPOT p90 within 0.1 ms | yes |

- Regime during the run: each pair straddled the line by construction; no
  other job was on the A100s.

### Did the claim hold?

| Metric (confirmatory) | Predicted | Measured | Noise floor |
|---|---|---|---|
| Runs at 0.9 times the line | 12 of 12 pass | 12 of 12 (95.2 to 100%) | repeats identical |
| Runs at 1.1 times the line | 12 of 12 fail | 12 of 12 (10.0 to 70.0%) | |

- Verdict: held. The sustainable rate on real chips is within 10% of the
  line at all 12 bandwidths.

### Deviations

| Deviation | Size (x noise) | Class | Mechanism | Confirming measurement |
|---|---|---|---|---|
| B at 40 Gb/s, 1.1 times: 24.8% against 32.3%; C at 36 Gb/s, 1.1 times: 45.5% against 49.0% | above the repeats' zero | model omission (the worker loop's overhead, on the card's list) | compute running together is slightly slower than compute measured alone, and near saturation that grows | not done |
| A at 20 Gb/s, 1.1 times: 169 TPOT failures where none were predicted | | not classified | not known | not done |

### Finding

- Finding (one sentence): real compute running together behind the modelled
  link reproduces the calculator's line within 10% from 2 to 60 Gb/s (24 of
  24 runs on the predicted side).
- Scope: A100s on both sides, one seed, the link the model's own shared pipe.
  It is evidence about compute, mainly at the knee and the plateau; it adds
  nothing about the link, which experiment 13 tests.
- Take-away line and figure, for a later story: real compute follows the
  line along its whole length (`../link-story/figures/bandwidth.png`).

### Exploratory observations (hypotheses, not findings)

- On the ramp, attainment matches the prediction to the request in most
  runs, as expected when both use the same link rule.

### Retro

- Predicted wrongly, and what would have let me predict it. Claude first
  named C's plateau as the likeliest miss and withdrew it on reading Jan's
  ladder before the run; nothing missed. Andrew made no prediction.
- First reading of the results that changed, and what changed it: none.

### Next

- The same walk with v6e prefill for C, if the heterogeneous curve is to
  carry dots as well.

## 7. Extension: the line with v6e prefill (workload C)

Designed 2026-11-30, asked for by Andrew ("run 2 and 3 while the gpus are
free"); it is the first item under Next above. Run the same night.

- Claim: with prefill on three v6e chips and decode on one A100, the split's
  sustainable rate is within 10% of the v6e line at 20, 36, 50, 70 and
  100 Gb/s: the run at 0.9 times the line passes and the run at 1.1 times
  fails.
- What it adds: the heterogeneous curve on the bandwidth figure has real
  runs at two rates only (experiment 10). As above, the link is the model's
  own pipe, so this is evidence about v6e and A100 compute running together,
  across two hosts.
- Prediction, before running (calculator, v6e prefill profile, seed 1234):

  | Bandwidth (Gb/s) | Line (req/s) | 0.9 x: rate, attainment | 1.1 x: rate, attainment |
  |---:|---:|---|---|
  | 20 | 7.13 | 6.41, 97.7% | 7.84, 62.2% |
  | 36 | 13.46 | 12.12, 98.5% | 14.81, 54.7% |
  | 50 | 18.08 | 16.27, 99.4% | 19.89, 65.7% |
  | 70 | 23.15 | 20.84, 96.6% | 25.47, 68.2% |
  | 100 | 25.22 | 22.70, 97.1% | 27.74, 57.5% |

  Claude: 10 of 10 on the predicted side, with the 0.9 times runs at 70 and
  100 Gb/s landing 3 to 4 points under their predicted values, as experiment
  10's runs at 22 req/s did (controller in the decoder's process, late
  handoffs). That makes 70 Gb/s at 0.9 times the closest call: about 93%.
  Andrew stated no prediction.
- Dropped: 14 Gb/s (94.8% against 70.3% on 248 and 303 requests, and the ramp
  does not depend on the prefill hardware).
- Design: as experiment 10 (`scripts/run_cross_host.sh`, shared pipe, 50 us),
  seed 1234, 60 s runs, 10 runs, about 25 minutes on both hosts. Launcher
  `run_v6e.sh`; it refuses to start while the GPUs or the TPU VM are in use.
  `score.py` scores these runs with the v6e prefill profile.
- Checks: as section 5, and TTFT p50 is one v6e prefill (65 to 70 ms) in the
  passing runs. Late control messages are counted; experiment 10 saw late
  handoffs in this layout, so they are expected and reported.

### Observed values (2026-11-30, 01:03 to 01:19 UTC; interpretation pending)

Ten runs on one A100 and three v6e chips, both hosts free of other jobs. The
first launch stopped after two runs: `run_cross_host.sh`'s ssh read the rest
of the launcher's point list from standard input. The list is now read on
its own descriptor and the other eight ran on a second launch; no run was
repeated. Raw rows: `~/andrew/link-map-gpu/walk/`; `results/measured.csv`
and `results/runs.tar.gz` hold all 36 runs of this card.

| Bandwidth (Gb/s) | 0.9 x: predicted, observed | 1.1 x: predicted, observed | Late handoffs (0.9 x, 1.1 x) |
|---:|---|---|---|
| 20 | 97.7%, 98.4% | 62.2%, 62.2% | 6, 9 |
| 36 | 98.5%, 98.4% | 54.7%, 51.7% | 23, 21 |
| 50 | 99.4%, 99.8% | 65.7%, 60.7% | 29, 32 |
| 70 | 96.6%, 95.4% | 68.2%, 49.0% | 35, 17 |
| 100 | 97.1%, 95.1% | 57.5%, 39.5% | 26, 19 |

- All ten runs are on the predicted side of 90%. The 0.9 times runs at 70
  and 100 Gb/s are 1.1 and 2.1 points under their predicted values, where 3
  to 4 points were predicted.
- TPOT failures at 1.1 times, observed against predicted: 178 / 177, 429 /
  401, 469 / 407, 780 / 471, 1,008 / 699. No run failed TTFT; 3 to 15 TTFT
  failures were predicted per run.
- Checks: TTFT p50 is 66.1 to 66.5 ms in every run (one v6e prefill).
  Requests in equal requests out. The busiest 50 deliveries are at least
  0.988 transfer times apart (0.988 at 70 Gb/s, 1.1 times; 0.992 or more
  elsewhere). Dispatch messages late: 0 to 7 per run.
