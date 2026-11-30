# Is the real link the model's pipe? A host-memory pilot (TPU VM to GPU host)

Status: run and rerun on 2026-11-29; interpreted the same day. Owner: Andrew. 2026-11-29. Base: branch
`andrew/link-map` at `7b0092c`. Follows `06-link-threshold` to
`12-coding-prompt`, whose cache half rests on the link model this card tests.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): every bandwidth threshold in
  experiments 06 to 10 assumes the link between sites is one pipe that carries
  one cache at a time at a constant rate. With real bytes that has been checked
  only at 0.36 to 0.5 Gb/s (experiment 06, Gabe's handoffs), about 50 times
  below the thresholds. The A100 runs of experiments 08 and 10 do not check it:
  their link is the model's own pipe. The firewall between the hosts opened on
  2026-11-27 and the wire now carries 21 Gb/s from the TPU VM to the GPU host
  over 32 streams, which reaches workload B's crossing (20 Gb/s). Before A100
  hours go into serving with real bytes on that link, we want to know whether
  the link half of the model holds there, from a run that needs no accelerator.
- Claim (one sentence, could be false, has a quantity): KV-sized buffers
  sent over 8, 16 and 32 direct TCP streams from the TPU VM's memory to the
  GPU host's memory behave as the model's pipe: a lone transfer takes
  `L + bytes / B_N` with one `B_N` for all three cache sizes (A's median within
  10% of the line through B and C), and with C-sized transfers arriving at 0.9
  of that capacity the bandwidth the pipe model needs to reproduce the
  measured p90 handoff delay is within 10% of `B_N`.
- Take-away if it holds: up to these rates the real link is the model's pipe,
  and the bandwidth to give the model is what one lone transfer measures. The
  next step is real serving across it (v6e prefill to A100 decode with the
  bytes on the wire) at the stream counts that held.
- Take-away if it fails: the pilot names what the model needs first (a rate
  set by the endpoints, a ramp inside each transfer, slow episodes), or which
  stream counts to stay below, before any A100 time is spent.
- Shared conventions (workload, metric definitions, thresholds, units): KV
  size 147,456 bytes per prompt token; Jan's A, B, C are 576, 1,728 and 1,984
  tokens, so 84.9, 254.8 and 292.6 MB. Gb/s is 1e9 bit/s. Direction: TPU VM to
  GPU host, the direction of v6e prefill into A100 decode (experiment 10).
  Transfer time is the receiver's last byte minus the sender's post. Handoff
  delay is the last byte minus the arrival. `rho` = arrival rate x bytes /
  `B_N`, as in experiment 06. Latency is one way.

## 2. Model and prediction

- Simple model: a lone transfer takes `L + bytes x 8 / B_N`. Queued transfers
  follow `sim/link.py`'s `Pipe`: `done_i = max(arrival_i + L, done_(i-1)) +
  bytes x 8 / B_N`, first come first served, latency outside the pipe. `L` is
  the one-way latency (16.3 ms, half the 32.5 ms ping) plus any fixed cost.
  At `rho` = 0.9 the mean wait is `rho x S / (2 (1 - rho))` = 4.5 transfer
  times, and a 1% change in `B_N` moves it by about 10%, which is why the
  queue is judged in units of bandwidth and not of delay.
- Leaves out, on purpose: the copies between a chip and its host's memory;
  transfers sharing CPU with the serving loops; the other direction (GPU host
  to TPU VM stalls near 7 Gb/s with retransmissions); more than 32 streams;
  transfers sent at the same time instead of queued; a tuned kernel (the 4 MB
  send-buffer limit stays); runs longer than 100 transfers.
- Reference, and why it is trusted: iperf3, the same hosts and direction, on
  2026-11-29: 0.78 Gb/s on one stream, 5.0 on 8, 10.4 on 16, 21.4 and 21.2 on
  32. It is a C tool moving throwaway bytes, so it is the upper reference for
  `B_N`. Lower reference: Gabe's direct-TCP runs of real caches, 0.525 Gb/s
  plus 18.4 ms on one stream and 4.1 to 4.4 Gb/s on 16 (one checksummed cache
  per stream, Python).
- First guess (2026-11-29, before the design): Andrew: none stated; he asked
  for the pilot, with real serving to follow "if results arrive fine". Claude:
  12 to 18 Gb/s delivered at 32 streams against 21 on the wire, and a crossing
  below `rho` = 0.9 because real transfer times vary.
- Agreed prediction (2026-11-29, before running; Claude's numbers, not yet
  reviewed by Andrew):

  | Streams | `B_N` (Gb/s) | `L` (ms) | A off the B-C line | Spread within a size | After 3 s idle | Bandwidth needed / `B_N` |
  |---|---:|---:|---:|---:|---:|---:|
  | 1 | 0.5 to 0.8 | | | | | |
  | 8 | 3.5 to 5.0 | 16 to 40 | within 6% | under 5% | within 10% | within 5% |
  | 16 | 7 to 10.4 | 16 to 40 | within 6% | under 5% | within 10% | within 5% |
  | 32 | 12 to 18 | 16 to 40 | within 6% | under 15% | within 10% | more than 5% below |

  The table was written against marks of 6% and 5%, before Andrew set both
  at 10% (see the design changes); its numbers stand. Against 10% the claim
  is predicted to hold at 8 and 16 streams; at 32 the prediction (more than
  5% below) does not say which side of the mark the queue lands. The reason in the first guess is weak and is replaced here:
  independent variation of 10% in transfer time adds about 1% to the mean wait
  (the factor is `(1 + cv^2) / 2`). What can move the crossing is a rate under
  back-to-back load below the lone rate, or slow episodes that span several
  transfers; iperf3 showed bursts of retransmissions at 64 streams.
- If the claim were false we would see: A's median off the B-C line by more
  than 10% (a fixed cost or a ramp inside each transfer); `B_N` from the two
  lone passes differing by more than 10% (the link is not steady); or
  measured delays that need a bandwidth more than 10% from `B_N`.

## 3. Design

- Varies: the number of streams (1, 8, 16, 32), which sets the bandwidth; at
  each, the stage (lone transfers of each size, transfers after an idle gap,
  queued transfers).
- Held fixed: hosts and direction; kernels as they are (cubic, 4 MB send
  buffer, no slow start after idle on the sender); one port, connections kept
  open for the whole run; the three sizes; seed 1234; `rho` 0.9; 0.1 s between
  lone transfers; one buffer at a time, cut into 1 MB chunks that the
  streams take from a shared queue, at most 128 KB unsent per stream.
- Baselines (reference / model / bound): iperf3 at the same stream count; the
  model's line and pipe; the probe over loopback on each host at 32 streams,
  which bounds what the endpoints can move (68.7 Gb/s on the GPU host at 4
  streams in a smoke test).
- Confounds (removed, or accepted with direction): other teams' load on the
  GPU host lowers `B_N` (load average recorded; the run refuses to start if
  either network card carries other traffic). Stream counts run in the order
  1, 8, 16, 32, so time and stream count are confounded; the second lone pass
  at each count shows drift within it. The sender posts a queued transfer as
  soon as the one before has left its socket buffers, while up to 4 MB per
  stream is still in flight; a pipe behaves that way, but `done - start` of a
  queued transfer then includes the previous tail, so the queue is judged on
  delay from arrival.
- Noise floor (identical runs differ by): the two lone passes at each stream
  count (same configuration, about a minute apart), and the spread within a
  size. A difference in bandwidth smaller than the gap between passes is not a
  finding.
- Runs: 1 stream: 7 C-sized transfers. 8, 16 and 32 streams: 3 warm, 2 passes
  of 5 lone transfers per size, 5 after 3 s idle, 100 queued. About 115 GB
  across regions, which is billed, and about 6 minutes. Two loopback runs,
  which cross no link.
- Command, seed, environment, output path: `experiments/13-link-pilot/run.sh`
  on the GPU host (`--smoke` first: 8 streams, short counts). System python3
  on both hosts, standard library only; the probe reaches the TPU VM over
  stdin and leaves nothing there. Rows: `results/cross-N.jsonl` and
  `results/loop-*.jsonl`. `score.py` prints the tables and writes
  `results/summary.csv` and `results/replay.csv`.

## 4. Target figure

```
 transfer time (ms)                      measured handoff delay (s)
  600 |               o  8 streams          |                    o .'
      |            o                        |                o  .'
  300 |     o          o  16                |            o  .'      one point per
      |  o      o  o   o  32                |        o   .'         queued transfer,
      | o   o   o                           |     o  .'             coloured by streams
      +--|-------|--|-->  cache (MB)        +---.'----------------> delay the pipe
         85     255 293                                             model gives (s)
      lines: L + bytes / B_N                 line: measured = model
```

- Caption (the take-away): up to N streams the real link is the model's pipe:
  transfer time is a line in bytes, and queued transfers wait as long as the
  model says.
- False-claim version would show: A's points above their lines, or the queued
  points lifting off the diagonal as the delay grows.

## 5. Checks

- Known-answer (null, hand-computable, injected):
  1. One stream delivers 0.5 to 0.8 Gb/s (Gabe 0.525, iperf3 0.78).
  2. `ack_t - done_t` is the one-way latency, 16.3 ms within 1 ms, on every
     lone transfer: the two clocks agree, independently of chrony.
  3. Over loopback `L` is under 2 ms and the rate is far above 21 Gb/s, so the
     probe is not what limits the cross-host runs.
  4. Null: the second lone pass gives the first one's `B_N`.
- Accounting (parts to log, and the sum they should give): bytes counted by
  the GPU host's network card during a run, over payload bytes, is about 1.05
  (`ASSUMED:` TCP, IP and Ethernet headers at a 1,460-byte MTU, 1,474 / 1,408);
  more means retransmissions or someone else's traffic. Chunks received equal
  chunks sent, and each chunk's header carries its transfer's id twice.
  Retransmitted segments per stage, from the sender's sockets.
- Raw data kept: one row per transfer: post, left-the-sender, last-byte and
  acknowledgement times, the last-byte time and the bytes carried on every
  stream, retransmissions and congestion window so far.
- Regime, and how the run confirms it: lone transfers have an empty pipe (the
  next is posted 0.1 s after the last was delivered). The queued stage runs at
  `rho` 0.9; the share of transfers that had to wait is compared with the
  model's for the same arrivals.
- Confirmatory metrics: A's deviation from the B-C line, and the bandwidth
  needed at p90 over `B_N`, at 8, 16 and 32 streams.
  Exploratory: `B_N` against iperf3, `L`, spread, the idle ratio,
  retransmissions, the slowest stream's share of an even split, the rate between
  back-to-back deliveries, the bandwidth needed by the mean delay.

## Design changes after the pilot or after seeing data

- 2026-11-29, first smoke pass (8 streams, 12 lone and 10 queued transfers):
  the probe gave each stream one fixed slice of the buffer, so a transfer
  finished with its slowest stream. It delivered 2.7 Gb/s against iperf3's
  5.0, the slowest stream ending 80% after the median one, with 2,522
  retransmissions in the first lone pass. That measures a poor way of
  striping, not the link. The streams now take 1 MB chunks from a shared
  queue, and a stream may hold at most 128 KB unsent, so a slow stream carries
  less. Second smoke pass: 5.7 Gb/s, 6 retransmissions before the last pass.
  The predictions above were written for the first probe and are kept.
- 2026-11-29, after the smoke passes and before the full run, set by Andrew:
  both pass marks are 10% (they were 6% for A against the B-C line and 5% for
  the bandwidth needed under load). Andrew had not seen the smoke numbers; the
  second pass read 1.3% on the second mark at 8 streams. The result will also
  be read against 6% and 5%. The gap between the two lone passes remains the
  yardstick for whether either band is wider than the noise.
- 2026-11-29, after the run: check 2 read 20.2 ms in two of the four runs, so
  a probe of the route was added (`paths.py`: round trip on 48 fresh
  connections, twice, a few bytes each). Its numbers are under the observed
  values.
- 2026-11-29, after the run, agreed by Andrew: the queued stage is run again,
  because it did not run at the load the card states. Two things stacked.
  The rate was set from the lone transfers, and back to back the link
  delivered 5 to 13% less (5.02, 9.25, 9.17 against 5.29, 9.96, 10.51 Gb/s).
  And the first 100 gaps of seed 1234 sum to 86.3 where 100 is expected, so
  arrivals came 16 to 19% faster than the nominal rate. The `rho` of 0.92 to
  0.95 in the table below is the nominal one; from the recorded arrivals it
  was 1.10, 1.13 and 1.10 against the lone rate, above capacity, which is why
  the delay rose for the whole stage. Given the back-to-back rate, the pipe
  model's median delay is within 2%, 9% and 5% of the measured one at 8, 16
  and 32 streams.
  The rerun (`run.sh --rerun`, rows in `results/rerun/`): 16 streams; a new
  `burst` stage of 12 transfers back to back measures the sustained rate; the
  load is set from it, at `rho` 0.8 and then 0.9, 300 C-sized transfers each;
  the gaps are scaled so that the rate from first arrival to last is the
  nominal one; `score.py` gives the pipe model the sustained rate and reports
  the realised `rho`. About 185 GB across regions. It starts only while no
  job is on the GPUs or the TPUs, since another job's CPU load lowers the
  rate. Checked over loopback only (realised `rho` 0.799 and 0.899).
  Prediction, before running (Claude's; Andrew stated none and asked for the
  rerun): sustained rate 9.0 to 9.6 Gb/s; at both loads the bandwidth the
  pipe needs to reproduce the measured p90 delay is within 5% of the
  sustained rate, inside Andrew's 10% mark. False if it is more than 10%
  below, or if the rate between back-to-back deliveries during the replay
  differs from the burst's by more than 5%.
  `score.py` also reports each size against the line through all three; A
  against the line through B and C stretches two points 38 MB apart over
  170 MB, and stays in the table as first written.

## Observed values (2026-11-29, 07:30 to 07:34 UTC; interpretation pending)

Run from commit `e1108b9`, system python3 on both hosts. 115.8 GB of payload
crossed the link in the four runs, about 13 GB more in two smoke passes.
The GPU host's load average rose from 1.8 to 9.1 during the run (another
team's job on the A100s; ours adds about 2). Regenerate: `score.py`, then
`plot.py`; figure `figures/pilot.png`. Tracked although `results/` is
ignored: `results/summary.csv`, `results/replay.csv`, `results/runs.tar.gz`
(the six row files).

Lone transfers (two passes of five per size; iperf3 from the same morning):

| Streams | iperf3 (Gb/s) | `B_N`, both passes (Gb/s) | Pass 1 / pass 2 | `L` (ms) | Median A / B / C (ms) | A off the B-C line | A / B / C off the three-size line | Spread within a size, A / B / C | After 3 s idle / warm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.78 | 0.745 (C alone, latency included) | | | - / - / 3,140 | | | - / - / 0.5% | |
| 8 | 5.0 | 5.29 | 5.40 / 5.19 | 59.5 | 184 / 449 / 498 | -19.5% | -2.0 / +1.0 / -0.7% | 5.6 / 3.4 / 2.6% | 1.00 |
| 16 | 10.4 | 9.96 | 10.48 / 9.49 | 50.1 | 118 / 252 / 285 | +12.8% | -0.1 / -1.1 / -0.2% | 0.8 / 6.7 / 5.0% | 1.01 |
| 32 | 21.4, 21.2 | 10.51 | 10.73 / 10.30 | 57.4 | 118 / 250 / 284 | +19.8% | -3.4 / -0.4 / +1.4% | 13.6 / 7.2 / 3.5% | 1.00 |

- B and C are 38 MB apart and A is 170 MB below B.
- Lone transfer times minus 16.6 ms, counted in 33.1 ms round trips: at 16
  streams all 30 are a whole number plus 0.04 to 0.17; at 32 streams 26 of
  30; at 8 streams 11 of 30, with the rest near one third and one half.
- Loopback, 32 streams, no link: 110 Gb/s plus 1.3 ms on the GPU host,
  252 Gb/s plus 0.9 ms on the TPU VM.

Queued transfers (100 of size C, Poisson arrivals, seed 1234, rate set to 0.9
of the first lone pass's `B_N`):

| Streams | `rho` against `B_N` of both passes | Delay p50, measured / model (s) | Delay p90, measured / model (s) | Bandwidth needed at p90 (Gb/s) | Needed / `B_N` | Rate between back-to-back deliveries (Gb/s) | Waited, measured / model |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.92 | 5.79 / 4.12 | 6.79 / 5.21 | 4.99 | 0.943 | 5.02 | 96 / 96% |
| 16 | 0.95 | 3.98 / 2.62 | 4.45 / 3.12 | 9.24 | 0.927 | 9.25 | 98 / 96% |
| 32 | 0.92 | 3.79 / 2.11 | 4.49 / 2.65 | 9.40 | 0.894 | 9.17 | 98 / 96% |

- Measured delay along the run (every tenth transfer, s): 8 streams 0.50,
  1.54, 2.26, 4.08, 5.73, 5.39, 6.20, 5.96, 6.86, 6.66, last 7.82; 16
  streams 0.29, 0.93, 1.49, 2.56, 3.65, 3.71, 4.21, 4.01, 4.46, 4.43, last
  5.00; 32 streams 0.29, 0.88, 1.42, 2.65, 3.65, 3.60, 3.94, 3.81, 4.48,
  4.59, last 5.41. The stage lasted 40, 21 and 20 s.
- Arrival rate over the back-to-back rate: 0.97, 1.02 and 1.05.

Checks, as observed:

| Check | Expected | Observed |
|---|---|---|
| 1. One stream | 0.5 to 0.8 Gb/s | 0.745 |
| 2. `ack_t - done_t` on every lone transfer | 16.3 ms within 1 ms | 16.64 to 16.70 (1 stream), 20.17 to 20.33 (8), 16.56 to 16.61 (16), 20.17 to 20.25 (32) |
| 2, follow-up: round trip on 48 fresh connections, twice | one value | 33.0 to 33.2 ms on 39 and 40 of 48; 36.6 to 36.7 ms on 9 and 8; the two groups differ in one direction only (16.6 against 20.1 ms) |
| 3. Loopback | `L` under 2 ms, far above 21 Gb/s | 1.3 and 0.9 ms; 110 and 252 Gb/s |
| 4. Second lone pass against the first | equal | -3.9%, -9.5%, -4.0% at 8, 16, 32 streams |
| Network card bytes over payload | about 1.05 | 1.047 in all four runs |
| Chunks received equal chunks sent, headers intact | equal, none bad | equal, none bad, in all six runs |
| Retransmitted segments: warm / lone 1 / idle / queued / lone 2 | not predicted | 8 streams: 1 / 796 / 152 / 508 / 446. 16: 2,793 / 446 / 3,573 / 848 / 1,257. 32: 22,084 / 7,563 / 144 / 2,294 / 23 |
| Congestion windows summed over streams (MB): warm / lone 1 / queued / lone 2 | not predicted | 8 streams: 52 / 43 / 37 / 36. 16: 73 / 63 / 54 / 50. 32: 91 / 45 / 42 / 41 |
| Slowest stream's share of an even split, lone | not predicted | 0.81, 0.59, 0.46 at 8, 16, 32 streams |

Against the pass marks (10% since 2026-11-29; 6% and 5% as first written):

| Metric (confirmatory) | 8 streams | 16 streams | 32 streams |
|---|---:|---:|---:|
| A off the B-C line | -19.5% | +12.8% | +19.8% |
| Bandwidth needed at p90 against `B_N` | -5.7% | -7.3% | -10.6% |
| Gap between the two lone passes (the yardstick) | 3.9% | 9.5% | 4.0% |

- 2026-11-30, after the rerun's result, asked for by Andrew: the rerun's
  queued stage is repeated at another time of day (about 01:00 UTC) at 16
  streams, and run for the first time in steady state at 8 streams, while no
  job is on the A100s or TPUs. Same stages and loads; rows in
  `results/rerun-1130/`. It answers two things the result left open: how far
  the link's level moves, and whether the pipe holds at another stream count.
  Prediction, before running (Claude's; Andrew stated none): at both stream
  counts and both loads the bandwidth the pipe needs at p90 is within 5% of
  the sustained rate. No level is predicted for the link: between 6 and
  10 Gb/s at 16 streams and 3.5 and 5.3 Gb/s at 8 would repeat what has been
  seen. False if the pipe needs more than 10% less than the sustained rate.

## Rerun of the queued stage, observed values (2026-11-29, 20:59 to 21:03 UTC; interpretation pending)

Run by `run.sh --rerun` once no job was on the A100s or the TPUs; 16 streams,
rows in `results/rerun/cross-16.jsonl`, scored by `score.py results/rerun`.
The GPU host's load was 0.4 at the start and 1.7 at the end. Figure:
`../link-story/figures/queue.png`.

| Quantity | Predicted | Observed |
|---|---|---|
| Sustained rate (12 transfers back to back) | 9.0 to 9.6 Gb/s | 7.00 Gb/s |
| Lone rate, both passes (pass 1 / pass 2) | not predicted (9.96 in the morning) | 6.73 Gb/s (7.00 / 6.48), fixed cost 44 ms |
| Each size against the line through all three, A / B / C | | +3.2% / +0.4% / -1.5% |
| Realised `rho`, first arrival to last | 0.8 and 0.9 | 0.798 and 0.898 |
| Bandwidth the pipe needs at p90, over the sustained rate | within 5% | 0.980 at `rho` 0.8, 0.985 at 0.9 |
| The same from the mean delay | | 0.983 and 0.993 |
| Rate between back-to-back deliveries in the replay, against the burst | within 5% | 6.66 and 6.96 Gb/s: -4.8% and -0.6% |
| Delay p50, measured / model | | 0.77 / 0.69 s at 0.8; 1.26 / 1.44 s at 0.9 |
| Delay p90, measured / model | | 1.61 / 1.46 s at 0.8; 2.98 / 2.61 s at 0.9 |
| Transfers that waited, measured / model | | 80 / 78% and 89 / 89% |
| Single transfers within 20% of the model's delay | not predicted | 168 of 300 at 0.8; 152 of 300 at 0.9 |
| Delay along the run (every 30th transfer, s) | steady | 0.8: 0.35, 1.06, 0.67, 1.02, 0.59, 0.51, 2.67, 1.11, 0.74, 0.89; 0.9: 0.39, 2.07, 1.94, 0.94, 2.24, 0.47, 4.26, 0.88, 0.84, 1.10 |

- Checks: `ack_t - done_t` 16.6 ms; network card bytes over payload 1.047;
  chunks received equal chunks sent, none bad, none unfinished.
- Retransmitted segments: 4,429 in the first lone pass, 164 in the burst,
  31,327 in the two replays, 830 in the second lone pass.
- Gaps between the burst's deliveries (ms): 364, 332, 335, 363, 332, 364,
  333, 358, 333, 361, 307, that is 10 or 11 round trips of 33.1 ms.
- The link delivered about 7 Gb/s over 16 streams in this run and about
  10 Gb/s in the morning's. The cause was not looked for.

## Repeat at 16 and 8 streams, observed values (2026-11-30, 00:54 to 01:03 UTC; interpretation pending)

`RERUN_DIR=rerun-1130 RERUN_STREAMS="16 8" run.sh --rerun`, no job on the
A100s or TPUs (host load 0 to 1.2). Rows in `results/rerun-1130/`.

| Quantity | Predicted | 16 streams | 8 streams |
|---|---|---|---|
| Lone rate, both passes (pass 1 / pass 2) | 6 to 10; 3.5 to 5.3 Gb/s | 9.89 (10.51 / 9.34) | 5.64 (5.73 / 5.56) |
| Sustained rate (burst) | | 9.29 Gb/s | 5.91 Gb/s |
| Each size against the line through all three | | within 1.9% | within 1.8% |
| Realised `rho` | 0.8 and 0.9 | 0.789 and 0.888 | 0.799 and 0.898 |
| Bandwidth the pipe needs at p90, over the sustained rate | within 5% | 0.965 and 0.998 | 0.971 and 0.909 |
| Rate between back-to-back deliveries in the replay, against the burst | within 5% | -3.8% and -2.3% | -2.2% and -8.6% |
| Delay p50, measured / model (s) | | 0.59 / 0.53 and 0.80 / 0.93 | 1.08 / 0.80 and 5.06 / 1.69 |
| Delay p90, measured / model (s) | | 1.27 / 1.08 and 1.91 / 1.86 | 1.99 / 1.70 and 7.41 / 3.08 |
| Single transfers within 20% of the model's delay | | 232 and 227 of 300 | 183 and 10 of 300 |

- Delay along the run, every 30th transfer (s). 16 streams: 0.29, 1.23,
  1.18, 0.61, 0.48, 0.34, 1.39, 0.64, 0.62, 0.68 at load 0.8 and 0.28, 1.81,
  2.03, 0.91, 0.46, 0.37, 2.02, 0.85, 0.81, 0.66 at 0.9. 8 streams: 0.42,
  1.57, 1.11, 0.97, 0.72, 0.57, 2.95, 1.19, 1.70, 1.15 at 0.8 and 0.52,
  3.43, 5.35, 5.45, 6.65, 5.74, 8.79, 5.06, 2.51, 1.64 at 0.9; the last
  transfers took 0.87 and 0.86 s.
- Checks: `ack_t - done_t` 20.1 ms (16 streams) and 16.6 ms (8); network
  card bytes over payload 1.047; chunks equal, none bad, none unfinished.
- Retransmitted segments in the two replays: 12,475 (16 streams) and 4,360
  (8 streams).

<!-- The result section is appended here by results-interpretation. -->

## 6. Result

Interpreted 2026-11-29. Andrew asked to be told the reading directly; the
wording below is Claude's and Andrew agreed to it the same day. It covers the
first run (07:30 UTC) and the rerun of the queued stage (20:59 UTC). Figures:
`figures/pilot.png` (first run) and `../link-story/figures/queue.png` (rerun).

### Can the measurement be trusted?

| Check | Expected | Observed | Holds? |
|---|---|---|---|
| Rerun: load actually offered | 0.8 and 0.9 of the sustained rate | 0.798 and 0.898 | yes |
| Rerun: queue in steady state | delay not growing along the run | rises and falls; last transfers 0.79 and 0.73 s | yes |
| First run: load actually offered | 0.9 | 1.10, 1.13, 1.10 of the lone rate; delay rose for the whole stage | no |
| `ack_t - done_t` | 16.3 ms within 1 ms | 16.6 ms (rerun); 16.6 or 20.2 ms by route (first run) | yes, given two routes |
| Network card bytes over payload | about 1.05 | 1.047 in every run | yes |
| Chunks received, bad, unfinished | equal, none, none | equal, none, none | yes |
| Loopback | `L` under 2 ms, far above 21 Gb/s | 1.3 and 0.9 ms; 110 and 252 Gb/s | yes |

- Regime during the run: the rerun ran while no job was on the A100s or TPUs
  (host load 0.4 to 1.7). The first run's queued stage was above capacity and
  is not used as a test of the queue.

### Did the claim hold?

| Metric (confirmatory) | Predicted | Measured | Noise floor |
|---|---|---|---|
| A off the line through B and C | within 10% | -19.5, +12.8, +19.8% (first run); -16.7% (rerun) | gap between lone passes 4 to 10% |
| Bandwidth the pipe needs at p90, over the rate given to the model | within 10% | 0.980 at load 0.8, 0.985 at 0.9 (rerun, 16 streams) | one run per load |

- Verdict: the queueing half held, under these conditions. The lone-transfer
  half did not hold as written. Against the line through all three sizes
  every size is within 3.4% (first run) and 3.2% (rerun), but that metric was
  chosen after seeing the data, so the original counts as not held; the
  original stretches two points 38 MB apart over 170 MB.

### Deviations

| Deviation | Size (x noise) | Class | Mechanism | Confirming measurement |
|---|---|---|---|---|
| Single transfers scatter around the model: 168 and 152 of 300 within 20%; p90 delay 10 and 14% above the model's, p50 12% below at load 0.9 | not sized; one run | model omission (slow episodes, on the card's list) | the pipe gives every transfer the same time; the real rate wanders, and a slow transfer delays everything queued behind it | not done; the per-transfer times are in the rows |
| The link gave 10 Gb/s over 16 streams in the morning and 7 Gb/s at night | far above the 4 to 10% between passes | new effect | not known | not done; probes spread over a day would show it |
| Sustained rate against lone rate: 5 to 13% below in the first run, not below in the rerun (7.00 against 6.73 Gb/s) | within the passes' own gap in the rerun | not classified | not known; rests on one session | not done |
| Fixed cost of a lone transfer 44 to 59 ms, where 16.6 ms was assumed | | wrong input | transfer times step in whole round trips of 33 ms | partly: the counts under the first run's observed values |

### Finding

- Finding (one sentence): on our real link at about 7 Gb/s over 16 streams,
  cache-sized transfers queued at 80% and 90% load wait as a
  first-come-first-served pipe predicts; in bandwidth terms the real link
  costs about 2% more than the pipe.
- Scope: one night, one run per load, 16 streams, TPU VM to GPU host, host
  memory to host memory, no serving. Not tested: 20 to 29 Gb/s, where the
  thresholds sit; other stream counts in steady state; the other direction.
  The evidence is one run, so "is consistent with".
- Take-away line and figure, for a later story: the queueing that sets the
  threshold behaves on the real link as the shared pipe says
  (`../link-story/figures/queue.png`).

### Exploratory observations (hypotheses, not findings)

- "Our link" is not one number: 10 Gb/s and 7 Gb/s on the same day.
- 32 streams delivered no more than 16 (10.5 against 10.0 Gb/s) although
  iperf3 reached 21.
- The burst's deliveries are 10 or 11 round trips apart; new connections take
  one of two routes, 33.1 or 36.7 ms.

### Retro

- Predicted wrongly, and what would have let me predict it. Claude: a
  sustained rate of 9.0 to 9.6 Gb/s for the rerun (it was 7.0), by carrying
  the morning's level to the evening; a link probed once has no known level.
  And in the first run, that a seeded draw of 100 gaps gives the nominal
  rate; computing the realised rate before reading the result would have
  caught it. Andrew made no prediction for this experiment.
- First reading of the results that changed, and what changed it: the first
  run's points sat above "measured = model" and read as the pipe failing
  under load; the realised arrival rate showed the stage was above capacity.

### Next

- Per-transfer times from the rerun's rows, to confirm or reject slow
  episodes as the cause of the scatter.
- The same rerun at another time of day, to learn how far the link's level
  moves.
