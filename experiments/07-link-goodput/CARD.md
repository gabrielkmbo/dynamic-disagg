# What a prefill/decode split gains over colocation, against the link (workloads A, B, C)

Status: designed, not yet piloted. Owner: Andrew. 2026-11-27. Base commit
`7ffe3a6` plus the shared-link hook (CALCULATOR.md C8), uncommitted. Follows
`experiments/06-link-threshold`, which tested workload C at one rate.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): specialised hardware is not in
  every datacentre, so using it can mean splitting prefill and decode across
  a link. Jan's three workloads are three scenarios. Someone choosing whether
  to split needs to know, per scenario, how much link the split requires
  before it beats colocation, and how much it then gains.
- Scope: this tests the link with A100s on both sides, so that only the link
  varies. It does not test remote specialised hardware; a TPU-prefill series
  is a follow-up.
- Claim (one sentence, could be false, has a quantity): with each workload's
  best split, goodput relative to colocation is the smaller of a compute
  limit and a link limit: A never exceeds colocation (flat at 0.84 from about
  4 Gb/s); B crosses 1.0 at 20 Gb/s (18 to 23) and is flat at 1.29 by about
  26 Gb/s; C crosses 1.0 at 28 Gb/s (25 to 31) and is flat at 1.72 by about
  48 Gb/s (43 to 53).
- Take-away if it holds: the workloads that gain most from splitting are the
  ones that need the most link, because both the gain and the link bill come
  from prompt tokens. The link needed is goodput x prompt tokens x KV bytes
  per token, plus about 10% headroom.
- Take-away if it fails: the two-limit rule is not enough. Either queueing
  headroom differs strongly by workload, or the ramp is not proportional to
  bandwidth, and a split's link requirement cannot be read off byte demand.
- Anticipated objection: "a prefill-heavy workload obviously needs more
  bytes." True, and that is the model. What the objection does not give is
  the number, where the curve crosses colocation (which depends on what
  colocation loses, not on bytes), and the coupling between gain and link.
- Shared conventions (workload, metric definitions, thresholds, units):
  Jan's workloads and limits from `experiments/04-workload-split-flash2`:
  A 576 in / 1,472 out, 1P/3D; B 1,728 / 320, 2P/2D; C 1,984 / 64, 3P/1D;
  TPOT limit 26 ms and Jan's TTFT limit per workload; 64 decode slots; run
  length 180 s (A) and 60 s (B, C). Goodput is Jan's: the rate at which
  attainment crosses 90%, interpolated between the last passing rate and the
  first failing one. KV size 147,456 bytes per prompt token. Bandwidth in
  Gb/s.

## 2. Model and prediction

- Simple model: goodput(B) = min(G_fast, h x B / K). G_fast is the split's
  goodput on a fast link (Jan measured 5.59, 12.23, 18.32 req/s). K is KV
  bits per request (0.679, 2.038, 2.340 Gbit). h is the link utilisation the
  latency limits tolerate: 0.9 for C (64 output tokens leave about 670 ms of
  handoff delay), about 0.95 for B and about 1.0 for A, whose longer outputs
  spread the same delay over more tokens. Dividing by Jan's colocated goodput
  (6.64, 9.50, 10.68 req/s) gives the plotted ratio.
- Leaves out, on purpose: everything on experiment 06's list (tails, cold
  starts, host-side per-byte cost, window-limited throughput, bandwidth
  split among concurrent transfers, handshakes, the finite trace); and
  colocation itself, which the calculator cannot model, so the denominator is
  Jan's measurement.
- Reference, and why it is trusted: Jan's `tpot26/goodput.csv`: real
  four-A100 runs on the on-node link. One seed, and a rate ladder with steps
  of 0.5 to 2 req/s, so each goodput is uncertain by a few tenths of a req/s.
- First guess (2026-11-27, before discussion): Andrew: the workload with the
  highest sustained rate could break the two-limit shape, through the queue
  design. That is C (18.3 req/s). Claude: the table in the claim, from the
  model; if it breaks, C is the likeliest, because a single decoder with 64
  output tokens of slack turns a released link backlog into a larger, slower
  decode batch.
- Agreed prediction (2026-11-27, before running, joint): the table in the claim, with C flagged by both as the curve
  most likely to deviate: bending over early and reaching its flat level
  well past 48 Gb/s.
- If the claim were false we would see: B or C crossing 1.0 far from the
  byte-demand value (more than 30% away), a ramp that is not a straight line
  in bandwidth, or A rising above 1.0.

## 3. Design

- Varies: inter-site bandwidth: 1, 2, 3, 4, 5, 7, 10, 14, 17, 20, 23, 26,
  29, 32, 36, 40, 45, 50, 60, 80, 100 Gb/s. At each bandwidth the request
  rate is stepped to find goodput, as Jan did.
- Series: workload A, B, C, each with its best split.
- Held fixed: the split per workload, measured A100 prefill and decode
  profiles, 64 decode slots, `MAX_PENDING_SENDS` = 16, latency 50 us, one
  shared first-in-first-out link, Jan's run lengths and limits.
- Baselines (reference / model / bound): colocated at 1.0 (Jan, measured);
  Jan's measured split goodput as the level each curve should reach; the
  two-limit model; a zero-cost link as the bound.
- Confounds (removed, or accepted with direction): the numerator is
  calculated and the denominator measured, so any calculator bias shifts the
  whole curve; removed by the fast-link check below. Rates above the preset
  need more requests than the profiles hold; per-request prefill costs are
  reused in a cycle (ASSUMED harmless because all prompts in a workload have
  the same length; checked below). Latency is fixed at 50 us on the strength
  of experiment 06, which tested C only.
- Noise floor (identical runs differ by): spread of goodput across five
  arrival seeds at a fixed bandwidth. ASSUMED about 0.3 req/s until the
  pilot measures it.
- Runs: 3 workloads x 21 bandwidths x 5 seeds x about 8 rates, about 2,500
  calculator runs, CPU only, estimated 10 to 30 minutes on one low-priority
  core.
- Command, seed, environment, output path: `sweep.py` in this directory (to
  be written), arrival seeds 1234 to 1238, same environment and safeguards
  as experiment 06 (`CUDA_VISIBLE_DEVICES=`, `nice -n 19`, one core).
  Compute inputs: `../06-link-threshold/inputs/pd-profiles.json.gz`.

## 4. Target figure

```
split goodput / colocated goodput
1.7 |                                   ______ C
1.3 |                         _________/______ B
1.0 |------------------------/-/-------------- colocated
0.8 |         ______________/_/_______________ A
    |        /             / /
  0 |_______/_____________/_/
    +------|--------|-----|--|-------|-------> bandwidth, Gb/s (log)
           4       10    20 28      48  100
```

One axis, three curves, the colocated line, the two crossing points, and a
marker on the bandwidth axis for the cross-site link we actually have (32
striped SSH tunnels, 7.35 Gb/s; the single stream at 0.4 Gb/s is off-scale).

- Caption (the take-away): the more a workload gains from splitting, the
  more link it needs first.
- False-claim version would show: crossings far from 20 and 28 Gb/s, A above
  the line, or curves that are not ramp-then-flat.

## 5. Checks

- Known-answer (null, hand-computable, injected):
  1. Go/no-go: on the on-node link (674 Gb/s, 0.145 ms, independent) the
     calculator's goodput is within 5% of Jan's measured 5.59, 12.23 and
     18.32 req/s. If not, stop: the ratio would mix two scales.
  2. By hand: at 1 Gb/s goodput is at most 1 / K: 1.47, 0.49, 0.43 req/s.
  3. Cycling: C with 2P/2D at 11.5 req/s uses 690 requests and no reuse; it
     must reproduce experiment 06 exactly. Then the same rate with costs
     taken from a cycle of the first 345 requests must give the same
     attainment within the seed spread.
  4. Monotone: goodput never falls as bandwidth rises.
- Accounting (parts to log, and the sum they should give): at each goodput
  point, link busy fraction and prefill busy fraction, to show which limit
  binds; requests in equal requests out.
- Raw data kept: one row per run (workload, bandwidth, rate, seed,
  attainment, fail counts, busy fractions); per-request timelines only for
  the runs that bracket each goodput point.
- Regime, and how the run confirms it: at goodput, by definition the system
  is at the edge of its limits. Below the knee the link should be the busy
  resource (busy fraction near h); above it the chips should be.
- Confirmatory metrics: the bandwidth where B and C cross 1.0; the flat
  level of each curve; A's highest ratio. Exploratory: the shape of the
  knee, h per workload, where each curve goes flat.

## Design changes after the pilot or after seeing data

- 2026-11-27, pilot, decided by Andrew: the tolerance of check 1 is widened
  from 5% to 10% and the calculator's output is plotted as it is, to keep the
  model simple. This criterion was changed after seeing the pilot; under the
  original 5% the check counts as failed for C. Jan's measured fast-link
  level is marked on the figure beside each curve, so the gap stays visible.
  What the pilot showed: go/no-go check 1 passed for A (+3.5%)
  and B (+3.1%) and failed as written for C (+8.8% against a 5% tolerance;
  19.93 calculated against 18.32 measured, seed 1234). At the rates Jan's
  runs passed, the calculator agrees within 2 points on all three workloads.
  At his first failing rate it is higher than the real run (A 67.5 against
  54.6, B 77.9 against 62.3, C 89.5 against 46.8; A and C real runs stopped
  early). Jan's C ladder steps from 18 to 20 req/s, so his 18.32 is an
  interpolation across a 2 req/s gap.
- 2026-11-27, pilot: check 2 holds (goodput at 1 Gb/s is below the byte
  bound: A 1.28 of 1.47, B 0.24 of 0.49, C 0.00 of 0.43 req/s). C is zero
  because one 2.3 s transfer alone exceeds its latency slack.
- 2026-11-27, pilot: check 3 holds (reusing prefill costs in a cycle changes
  attainment by at most 0.2 points).
- 2026-11-27, after the sweep: added 0.3 and 0.5 Gb/s so that the measured
  rate of real KV transfers (0.36 Gb/s, one SSH stream) falls on the axis.
  The figure marks it beside the 32-tunnel benchmark (7.35 Gb/s), and shows
  Jan's measured levels as off-scale, since his on-node link is faster than
  100 Gb/s. No earlier point changed.
- 2026-11-27, pilot: a goodput search takes about 1.4 s, so the full sweep
  is about 5 minutes, not 10 to 30.

<!-- The result section is appended here by results-interpretation. -->
