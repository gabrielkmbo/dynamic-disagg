# A prefill/decode split is bound by bandwidth; a drafter split is bound by round trip

Status: draft for Andrew, 2026-11-29. Wording of the findings is his to settle.
Figures: `story.py` and `plot.py`. Real-KV comparison: `real_kv.py`.
How the simulator hides the real link (clock lag, dispatch lead, late messages) is
method, not story: `docs/kv-sim/DESIGN.md` and `CALCULATOR.md`.

## 1. What the hardware gives us

| Fact | Value |
|---|---|
| KV cache | 147,456 bytes per prompt token: 85 MB (A), 255 MB (B), 293 MB (C) |
| Workloads (prompt / answer tokens) | A 576 / 1,472, B 1,728 / 320, C 1,984 / 64 |
| Link between the sites | 33 ms round trip; 0.7 Gb/s per TCP stream, about 10 Gb/s over 16 |
| One drafter call | about 100 bytes each way (assumed; to be logged) |
| Decoding without a drafter | 13.2 ms per token |

## 2. The link model everyone uses

    transfer time = latency + bytes / bandwidth

Transfers between two sites share one pipe, first come first served, so a transfer
also waits for the ones ahead of it. That wait is the queueing; it is replayed from
the actual arrivals, not taken from a formula.

![](figures/link.png)

## 3. From the link model to a cost per output token

A split sends `m` messages of `b` bytes for a request that produces `n` output tokens.
Divide the link model by `n`:

    link cost per output token = (m / n) x round-trip time  +  (m x b / n) / bandwidth
                                  round trips per token         bits per token

Every split is then two numbers.

| Split | Messages | Round trips per token | Bits per token |
|---|---|---|---|
| Prefill/decode | one KV cache per request | 0.0003 to 0.008 | 0.5 to 37 Mbit |
| Drafter (SD) | one small exchange per round | 0.19 to 0.44 | a few hundred bits |
| Drafter (SSD) | up to 1.75 exchanges per round | up to 0.35 on A | a few hundred bits |

![](figures/per_token.png)

## 4. What the model predicts

- **Prefill/decode is bound by bandwidth.** It pays only when the link carries the
  byte demand, `rate x KV bits`: 19 Gb/s for B, 25 Gb/s for C, plus headroom for
  queueing. Latency adds 0.05 to 0.26 ms per token at 33 ms: nothing.
- **A drafter is bound by round trip.** Every round trip is paid once per round, so
  it pays only below `13.2 ms x accepted tokens per round - 27 ms`. Bandwidth adds
  microseconds: nothing.

## 5. Three rungs of evidence

Every claim is climbed the same way, and every figure uses the same three marks.

| Rung | Mark | What is real | Prefill/decode | Drafter |
|---|---|---|---|---|
| 1. Predicted | line | compute, measured alone | curves for A, B, C | lines for A, B, C |
| 2. Real chips, link emulated | dot | compute running together | 34 runs along the lines (24 A100, 10 with v6e prefill), 16 at the crossing | 37 A100 points |
| 3. Real link, real bytes | diamond | everything | 9 serving runs with real KV, at both ends of the range; queued caches on the real link | a v6e drafter across the 33 ms link |

## 6. Prefill/decode: bandwidth

Rungs 1 and 2. Real compute behind the modelled link, 10% under and 10% over the line
at 12 bandwidths (experiment 14), and at the colocated rate around the crossing
(experiment 08). The link in these runs is the model's own pipe, so they do not test the
queueing itself:

![](figures/bandwidth.png)

Rung 3, both ends. Real caches moved in real serving, across our link (it fails) and
on-node (it works), and both land on the model. The two ends are anchors: the slow end
shows throughput is bandwidth / cache size, the fast end shows the compute timings are
right. Neither tests what sets the threshold in the middle, which is how long caches
wait when the link is nearly full. That is tested on the real link by experiment 13's rerun:
cache-sized transfers queued at 80% and 90% of the rate the link sustains. Observed
values are on its card; the reading is Andrew's to make.

![](figures/queue.png)

![](figures/bracket.png)

## 7. Drafter: round trip

Rungs 1, 2 and 3 in one figure:

![](figures/latency.png)

The three workloads look different, but the workload is not the variable. Requests of
A, B and C overlap; accepted tokens per round put all thirty on one line.

![](figures/acceptance.png)

## 8. Conclusion

Where each split pays, on the plane of the two link properties. The prefill/decode
boundary is vertical and the drafter boundary is horizontal, for every workload.

![](figures/map-simple.png)

## 9. Where the results deviate from the model

| Result | Model | Measured | Deviation |
|---|---|---|---|
| Prefill/decode threshold, B | 19.4 Gb/s | 19.7; real chips fail at 17, pass at 23 | +2%: queueing headroom |
| Prefill/decode threshold, C | 25.0 Gb/s | 29.3; real chips fail at 26, pass at 32 | +17%: short answers leave less slack for queueing |
| Threshold at a 200 ms round trip | unchanged | +0.5% (B), +3.4% (C) | none |
| Real KV serving, 9 runs | delays from one shared pipe | TTFT and TPOT medians within 5% on 8 runs | A over direct TCP: 17 to 22% |
| Drafting with injected delay, 9 points | colocated + calls x round trip | 0.6 to 6.1% slower | chips run 2.5 to 3 ms per round slower after waiting; cause not established |
| Drafter break-even, A / B / C | 43.6 / 23.7 / 6.6 ms | 41.1 / 21.6 / 6.3 ms | -5 to -9%, same cause |
| Real v6e drafter, A / B / C | 11.2 / 15.7 / 25.1 ms per token | 12.0 / 16.4 to 17.4 / 25.2 | +1 to +11% |
| SSD against SD on A | 1.75 times the slope | 1.73 times | none |

## 10. Open

- The real-KV runs across the link get the bandwidth each run delivered, so their
  length agrees by construction; the test is on the delays.
- A drafter call's size is assumed, not logged.
- "Indifferent to latency" holds given the bandwidth; over TCP a longer round trip
  lowers the rate per stream.
