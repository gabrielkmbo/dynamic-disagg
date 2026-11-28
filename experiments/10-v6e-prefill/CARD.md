# Faster remote prefill: same link threshold, higher ceiling (workload C)

Status: run; result drafted, the finding awaits Andrew's wording. Owner: Andrew.
2026-11-28. Base: branch `andrew/link-map` at `b029c64`. Follows
`08-link-map`, whose cache half had A100s on both sides of the link. This is
the first of the two heterogeneous runs Andrew asked for; the second (a v6e
drafter across the real SSH link) gets its own card.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): the reason to split across
  sites is that the other site has hardware worth using. A v6e prefills a
  1,984-token prompt in 65 ms where an A100 takes 133 ms, and cannot decode
  within Jan's 26 ms TPOT limit (46 ms per step). So the heterogeneous split
  that makes sense is v6e prefill to A100 decode. Someone weighing it needs
  to know what the faster hardware changes about the link it needs.
- Claim (one sentence, could be false, has a quantity): with prefill on
  three v6e chips and decode on one A100, workload C crosses colocated
  goodput at the same bandwidth as with A100 prefill (fails at 26 Gb/s,
  passes at 32 Gb/s, at 10.68 req/s), and gains a ceiling that A100 prefill
  cannot reach at any bandwidth: at 22 req/s it passes on a fast link and at
  70 Gb/s and fails at 50 Gb/s, while three A100s prefilling reach 48% on a
  fast link.
- Take-away if it holds: better remote hardware does not lower the entry
  price of a split, which is set by what colocation already achieves; it
  raises what the split can earn, and the link has to grow in proportion
  (about 2.3 Gbit per request).
- Take-away if it fails: either the threshold moves with the prefill
  hardware, or the real v6e does not deliver the ceiling its profile
  promises once it sits behind a real control path.
- Shared conventions (workload, metric definitions, thresholds, units): as
  experiment 08's cache half. Jan's workload C (1,984 in, 64 out), limits
  TTFT 508.68 ms and TPOT 26 ms, 64 decode slots, three prefill workers and
  one decode worker, 60 s runs, seed 1234. Attainment at a fixed rate; a
  rate "passes" at 90%. The link between the hosts is one shared pipe per
  direction (DESIGN.md, D3); latency 50 us. Colocated goodput 10.68 req/s
  (Jan, four A100s).

## 2. Model and prediction

- Simple model: goodput = min(compute limit, 0.9 x bandwidth / KV bits per
  request), experiment 07's rule. The link term does not know what hardware
  prefilled, so the crossing of colocated goodput stays at 10.68 x 2.34 /
  0.9 = 28 Gb/s. Faster prefill raises only the compute limit: the
  calculator gives 19.9 req/s with A100 prefill (seeds 17.1 to 20.5) and
  25.9 with v6e prefill (23.9 to 26.6), 1.87 and 2.43 times colocated. To
  carry 22 req/s the link needs about 22 x 2.34 / 0.9 = 57 Gb/s.
- Leaves out, on purpose: everything on experiment 06's list; the real
  17 ms each way between the hosts on the control path, which the simulator
  removes by design (DESIGN.md, section 5) and reports when it cannot;
  whether a v6e's first token matches an A100's.
- Reference, and why it is trusted: the measured v6e and A100 profiles for
  C (`06-link-threshold/inputs/pd-profiles.json.gz`), and experiment 08's
  A100 runs, which matched the calculator within 0.9 points of attainment.
  v6e prefill feeding A100 decode has not run live before.
- First guess (2026-11-28, before discussion): Andrew: none stated; he asked
  for the run. Claude: the claim above.
- Agreed prediction (2026-11-28, before running), attainment from the
  calculator, seed 1234:

  | Prefill | Rate (req/s) | Link | Predicted attainment |
  |---|---:|---|---:|
  | v6e x3 | 10.68 | 26 Gb/s | 46.5% |
  | v6e x3 | 10.68 | 32 Gb/s | 99.1% |
  | v6e x3 | 22 | 50 Gb/s | 8.0% |
  | v6e x3 | 22 | 70 Gb/s | 94.8% |
  | v6e x3 | 22 | fast (674 Gb/s, 0.145 ms) | 99.6% |
  | A100 x3 | 22 | on-node | 48.0% |

- If the claim were false we would see: the 32 Gb/s run failing or the
  26 Gb/s run passing, or the 22 req/s runs failing on the fast link
  because of TTFT (the v6e not keeping up) or of late control messages.

## 3. Design

- Varies: bandwidth of the emulated link, at two rates; and, for the
  ceiling, the prefill hardware.
- Held fixed: workload C, three prefill workers, one A100 decode worker
  with 64 slots, seed 1234, latency 50 us, shared link.
- Baselines (reference / model / bound): colocated goodput (the lower
  rate); the calculator; the fast link.
- Confounds (removed, or accepted with direction): the all-A100 contrast
  run uses the on-node link, the v6e runs a fast emulated link between
  hosts; both are far above the byte demand. One seed; across seeds the
  calculator's fast-link goodput for v6e prefill ranges from 23.9 to 26.6
  req/s, all above 22.
- Noise floor (identical runs differ by): not measured here. Experiment
  08's A100 runs matched the calculator within 0.9 points; the 70 Gb/s
  point (94.8%) is the only prediction within 10 points of the 90% line.
- Runs: a short pilot, then six runs of 60 s, about half an hour including
  model loading on both hosts.
- Command, seed, environment, output path: `experiments/10-v6e-prefill/run.sh`
  on the GPU host; it uses `scripts/run_cross_host.sh`, which copies this
  checkout to the TPU VM, checks the two clocks agree within 0.5 ms, and
  starts the v6e workers there. Results: `results/hetero-C-*.jsonl` at the
  repository root. Scoring: `score.py`.

## 4. Target figure

```
goodput / colocated
 2.4 |                                   ________  v6e prefill
 2.06|- - - - - - - - - - - o  x  ●  ●            22 req/s: 50 fails, 70 and fast pass;
 1.8 |                    ______________________   x = A100 prefill on a fast link, fails
     |                  //
 1.0 |- - - - - - o ● //- - - - - - - - - - - -    10.68 req/s: 26 fails, 32 passes
     |             //
     +------|-----|--|------|-----|---------->  bandwidth (Gb/s, log)
            20   26 32     50    70      fast
```

- Caption (the take-away): faster remote prefill does not lower the
  bandwidth a split needs to pay; it raises what the split can earn, at more
  bandwidth.
- False-claim version would show: the low-rate dots filled or empty on the
  wrong side of 29 Gb/s, or empty dots on the upper line at 70 Gb/s and
  beyond.

## 5. Checks

- Known-answer (null, hand-computable, injected): TTFT p50 in the passing
  runs is one v6e prefill, about 65 to 70 ms (it is 130 ms with A100
  prefill). At 22 req/s and 50 Gb/s the byte demand is 51.5 Gb/s, above the
  link, so that run must fail on TPOT.
- Accounting (parts to log, and the sum they should give): requests in
  equal requests out; the busiest 50 deliveries are at least one transfer
  time apart (the pipe carries one cache at a time); control messages that
  arrived late, by type, with the forward path expected clean.
- Raw data kept: every request's timeline per run.
- Regime, and how the run confirms it: at or near each configuration's
  limit, as in experiment 08's cache half; both hosts free of other jobs.
- Confirmatory metrics: attainment at the six points.
  Exploratory: TTFT and TPOT percentiles, late messages, the pilot.

## Design changes after the pilot or after seeing data

- 2026-11-28, pilot: 128 requests on a fast link ran cleanly on the first
  attempt (100%, TTFT p50 67 ms). It showed that the forward control path is
  not clean in this layout: 6 of 128 handoff messages arrived up to 11 ms
  late. In this layout the one A100 worker is both the decoder and the
  controller's process. The runs went ahead with the counts reported.
- 2026-11-28, after the six runs: the 70 Gb/s point passed by 0.7 points
  (90.7%), so it was run a second time, unchanged. No other point was added.

<!-- The result section is appended here by results-interpretation. -->

## 6. Result

Interpreted 2026-11-28, in draft: the tables are observed values; the finding
and the retro are Claude's wording and wait for Andrew's. The six runs ran
from 02:56 to 03:06 UTC and the repeat at 03:10, from commit `4522216`, on
the GPU host and the TPU VM, both free of other jobs. Raw files:
`~/andrew/link-map-gpu/hetero/`; in the repository, `results/measured.csv`,
`results/curves.csv` and `results/runs.tar.gz` (0.75 MB, the run files
without their token arrays). Scored by `score.py`; figure
`figures/v6e_prefill.png`.

### Can the measurement be trusted?

| Check | Expected | Observed | Holds? |
|---|---|---|---|
| TTFT p50 is one v6e prefill | 65 to 70 ms | 66.3 to 66.5 ms in every v6e run (524 ms in the A100 run, which is prefill-bound) | yes |
| 22 req/s at 50 Gb/s fails on TPOT | byte demand above the link | 1,245 of 1,320 fail TPOT, none TTFT | yes |
| Requests in equal requests out | equal | equal in all eight runs | yes |
| Pipe carries one cache at a time | busiest 50 deliveries at least 0.996 transfer times apart | 0.996 to 1.000, except 0.935 in the overloaded 50 Gb/s run | no, in one run |
| Forward control messages on time | none late | handoff messages late in every v6e run: 13 and 16 (up to 17 ms) at 10.68 req/s; 17 to 44 (up to 173 ms) at 22 req/s; 0 to 6 dispatch messages late at 22 req/s | no |
| Backward messages late only where expected | `KV_DONE`, as DESIGN.md section 5 | `KV_DONE` only | yes |

- Regime during the run: at or near each configuration's limit.
- What the late forward messages can and cannot have done. They can only
  lower attainment. In the fast-link run the 45 requests that failed did not
  have delayed handoffs (first token to admission: median 45 ms, against 37
  for the rest); they arrived within one 1.6 s window and each overran its
  TPOT budget by a median of 31 ms in total. That fits one stall of the
  process that is both decoder and controller, which would also make
  messages late and deliveries look bunched. It is not confirmed.

### Did the claim hold?

| Metric (confirmatory) | Predicted | Measured | Difference | Noise floor |
|---|---|---|---|---|
| v6e, 10.68 req/s, 26 Gb/s | 46.5% (fails) | 45.6% | -0.9 | 0.4 points (one repeat) |
| v6e, 10.68 req/s, 32 Gb/s | 99.1% (passes) | 99.2% | +0.1 | |
| v6e, 22 req/s, 50 Gb/s | 8.0% (fails) | 5.7% | -2.3 | |
| v6e, 22 req/s, 70 Gb/s | 94.8% (passes) | 90.7%, repeat 91.1% | -4.1, -3.7 | |
| v6e, 22 req/s, fast link | 99.6% (passes) | 96.6% | -3.0 | |
| A100, 22 req/s, on-node | 48.0% (fails) | 48.1% | +0.1 | |

- Verdict: held. Every point fell on the predicted side, the 70 Gb/s point
  twice, by 0.7 and 1.1 points. At 22 req/s the v6e runs are 3 to 4 points
  below the calculator.

### Deviations

| Deviation | Size (x noise) | Class | Mechanism | Confirming measurement |
|---|---|---|---|---|
| The v6e runs at 22 req/s reach 3 to 4 points less than predicted | about 8 to 10 | not classified | at 70 Gb/s the failing requests wait longer for the link (first token to admission: median 177 ms against 82); on the fast link they come from one 1.6 s window with normal handoffs | partly done (the two observations); a stall of the decoder-and-controller process is a hypothesis, still to test by giving the controller its own process |

### Finding

- Finding (one sentence, Claude's draft): putting prefill on v6e chips, which
  prefill twice as fast as A100s, leaves the bandwidth at which the split
  starts to pay where it was (between 26 and 32 Gb/s) and raises what the
  split can serve from under 22 req/s to at least 22 req/s (2.06 times
  colocated), provided the link carries it: 70 Gb/s is enough and 50 Gb/s is
  not.
- Scope: tested on workload C, three v6e chips prefilling and one A100
  decoding, real compute on both hosts, the link emulated as a shared pipe,
  one seed, one repeat. Not tested: workloads A and B (the profiles say they
  do not change, being limited by decode), other chip counts, a real fast
  link, v6e decode (46 ms per step, above the 26 ms limit).
- Take-away line and figure, for a later story: faster remote prefill does
  not lower the bandwidth a split needs; it raises what the split can earn
  (`figures/v6e_prefill.png`).

### Exploratory observations (hypotheses, not findings)

- With the controller sharing a process with the only decoder, forward
  control messages are late in every run; with it sharing a process with a
  prefill worker (experiment 08) they were not.
- Three A100s prefilling at 22 req/s fail on TTFT (685 of 1,320), not TPOT:
  the prefill chips are the limit there, as the calculator says.

### Retro

- Predicted wrongly, and what would have let me predict it. Claude: the
  attainment at 22 req/s by 3 to 4 points, and a clean forward control path;
  the pilot had already shown late handoffs, and the layout puts the
  controller in the busiest process. Andrew made no prediction for this run.
- First reading of the results that changed, and what changed it. Claude
  first read the shortfall at 22 req/s as the effect of late handoffs; the
  failing requests in the fast-link run turned out to have normal handoffs.

### Next

- Give the controller its own process in this layout and rerun the 22 req/s
  points, to see whether the shortfall and the late messages go together.
- Four v6e chips prefilling and more than one A100 decoding, the layout a
  real deployment would use.
