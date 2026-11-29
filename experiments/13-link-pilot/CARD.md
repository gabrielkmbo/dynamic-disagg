# Is the real link the model's pipe? A host-memory pilot (TPU VM to GPU host)

Status: designed; two smoke passes at 8 streams; not yet run. Owner: Andrew. 2026-11-29. Base: branch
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

<!-- The result section is appended here by results-interpretation. -->
