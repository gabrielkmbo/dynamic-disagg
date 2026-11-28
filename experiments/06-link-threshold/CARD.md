# Link threshold for prefill/decode disaggregation (workload C)

Status: run, awaiting interpretation. Owner: Andrew. 2026-11-26. Base commit
`7ffe3a6` (kv-sim fast-forwarded to main) plus the shared-link hook of
CALCULATOR.md decision C8, uncommitted.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): specialised hardware is not
  available in every datacentre, and using it can mean crossing a link with a
  33 ms round trip. Someone deciding whether to split prefill and decode across
  that link needs to know how much link the split requires before it stops
  beating colocation.
- Claim (one sentence, could be false, has a quantity): on workload C at
  11.5 req/s with 2P/2D on A100s, disaggregation reaches 90% attainment, which
  colocation does not at this rate, only above a bandwidth X; X is 30 Gb/s
  (28 to 32), and a 16.6 ms one-way latency moves X by less than 1 Gb/s.
- Take-away if it holds: the link a split needs is set by byte demand
  (arrival rate x KV bytes) plus about 10% queueing headroom; distance, as
  latency, does not matter for prefill/decode.
- Take-away if it fails: either queueing near saturation costs far more than
  10% headroom, or latency matters for bulk handoff after all. Both change
  what link a remote accelerator needs.
- Shared conventions (workload, metric definitions, thresholds, units):
  Jan's workload C (input 1,984, output 64 tokens, 11.5 req/s, 690 requests,
  seed 1234). Attainment is the fraction of requests with TTFT <= 508.68 ms
  and TPOT <= 26 ms, as in `experiments/04-workload-split-flash2`. TTFT ends
  at the first token (end of prefill); TPOT is (last - first) / (output - 1).
  Bandwidth in Gb/s, KV size 147,456 bytes per prompt token.

## 2. Model and prediction

- Simple model: one pipe between the prefill site and the decode site.
  Transfer time S = KV bytes / bandwidth = 2.34 Gbit / B. Link utilisation
  rho = arrival rate x S, which reaches 1 at B = 27 Gb/s. Handoff delay
  (queue wait + S) is spread over 63 tokens, and the on-node TPOT p90 is
  15.3 ms, so the limit of 26 ms leaves about 670 ms of handoff delay at p90.
  With steady service and random arrivals the mean wait is
  rho x S / (2 (1 - rho)): 0.28 s at rho = 0.88, 0.35 s at 0.90, 0.78 s at
  0.95. The p90 crosses 670 ms near rho = 0.9, so X = 27 / 0.9 = 30 Gb/s.
  Latency adds 16.6 ms once per handoff, 0.26 ms of TPOT.
- Leaves out, on purpose: tails and cold starts on a real link; host-side
  per-byte cost (pack, checksum, admission); throughput that depends on
  latency through protocol windows (the SSH cap is window / round trip);
  bandwidth split among concurrent transfers instead of one at a time;
  handshake round trips; the finite 60 s trace, which softens a cliff just
  above rho = 1.
- Reference, and why it is trusted: Jan's real four-A100 runs. 2P/2D at 11
  and 12 req/s gave 98.6% and 95.1%; colocated at 10 and 11 req/s gave 95.5%
  and 87.4%. Real hardware and the real on-node link, one seed each, so their
  own run-to-run spread is unknown.
- First guess (2026-11-26, before discussion): Andrew: X about 30 Gb/s, above
  27 because added latency lowers the effective bandwidth. Claude: within 20%
  of 27 Gb/s, latency shift under 10%.
- Agreed prediction (2026-11-26, before running, joint): X = 30 Gb/s (28 to 32) from queueing headroom, the same within 1 Gb/s at
  50 us and at 16.6 ms.
- If the claim were false we would see: the two latency series separating by
  several Gb/s (latency matters), or the 90% crossing far from rho = 0.9,
  for example above 40 Gb/s.

## 3. Design

- Varies: inter-site bandwidth. 1, 2, 5, 10, 15, 20, 24, 26, 27, 28, 29, 30,
  31, 32, 34, 36, 40, 50, 100 Gb/s, and a zero-cost link.
- Series: latency 50 us and 16.6 ms one-way; link sharing first-in-first-out
  (primary) and independent (optimistic bound).
- Held fixed: workload C, 11.5 req/s, 690 requests, 2P/2D, A100 prefill and
  decode profiles, 64 decode slots, `MAX_PENDING_SENDS` = 16, round-robin
  placement.
- Baselines (reference / model / bound): Jan's measured colocated and 2P/2D
  runs as horizontal lines; the rho = 0.9 model as a vertical line at
  30 Gb/s; the zero-cost link as the upper bound.
- Confounds (removed, or accepted with direction): the colocated reference is
  at 11 req/s, not 11.5; attainment falls with rate, so the true colocated
  line is at or below 87%, which favours the claim's "colocation does not
  reach 90%". Jan's C runs are at 11 and 12 req/s, bracketing 11.5.
- Noise floor (identical runs differ by): the calculator is deterministic, so
  the spread is across arrival seeds. Five seeds per point; the band is their
  range. ASSUMED: the arrival seed can change without re-measuring compute,
  because prefill cost depends on the request only.
- Runs: 20 bandwidths x 2 latencies x 2 sharing rules x 5 seeds = 400
  calculator runs, CPU only, minutes in total.
- Command, seed, environment, output path: `source ~/andrew/gpu_env.sh;
  CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 47 python
  experiments/06-link-threshold/sweep.py`, arrival seeds 1234 to 1238. Output:
  `results/runs.csv` (one row per run) and `results/requests.csv.gz` (one row
  per request per run). Figures: `~/andrew/plot-venv/bin/python
  experiments/06-link-threshold/plot.py`. Compute inputs: the A100 profiles
  for C in `inputs/pd-profiles.json.gz`, copied from Gabe's branch at
  `56aca85` (sha256 `858db370...`); confirmed to hold 690 per-request prefill
  costs and decode costs for batch sizes 0 to 64.

## 4. Target figure

```
attainment %
100 |                    o o o o o   disaggregated 2P/2D, FIFO link
 90 |- - - - - - - - - o - - - - -   target
 87 |=========================== =   colocated (Jan, measured at 11 req/s)
    |                o
  0 |o o o o o o o o
    +-----|------|----|--|------|--> bandwidth, Gb/s (log)
          1      10  27 30     100
                      |  model: rho = 0.9
                      rho = 1
```

- Caption (the take-away): disaggregation beats colocation on workload C only
  above about 30 Gb/s, the byte demand plus 10% headroom; a 33 ms round trip
  does not move the threshold.
- False-claim version would show: the 16.6 ms series crossing 90% several
  Gb/s to the right of the 50 us series, or both crossing far right of the
  model line.

## 5. Checks

- Known-answer (null, hand-computable, injected):
  1. On-node settings (674 Gb/s, 0.145 ms, independent) reproduce Jan's real
     2P/2D runs: attainment between 95% and 99%, TPOT p90 about 15.3 ms.
  2. Gabe's cliff with seed 1234: a 91.2 ms transfer gives about 31/690
     passes, a 76.7 ms transfer gives about 675/690.
  3. By hand: at 1 Gb/s, rho = 27 and almost every request fails.
  4. Injected: adding 100 ms of latency raises the median handoff by 100 ms.
- Accounting (parts to log, and the sum they should give): per request,
  (last - first) = link wait + transfer + admission wait + decode time. Link
  busy fraction equals rho and never exceeds 1. 690 requests in, 690 out.
- Raw data kept: every request's timeline for every run.
- Regime, and how the run confirms it: loaded, steady. Confirm the link queue
  is not still growing at the end of any run counted as passing. Near the
  threshold, failures should be TPOT failures, not TTFT: TTFT only suffers
  once 16 sends are pending, which needs more than 1.2 s of backlog.
- Confirmatory metrics: X for each latency under the FIFO link.
  Exploratory: curve shape, the independent-link series, the TTFT/TPOT split.

## Separate validation check: the link formula against real handoffs

Added 2026-11-26. The sweep's agreement with Gabe's replay is not independent
evidence: it shares his hook and his compute profiles. This check uses his
physical GPU/TPU runs, which moved real KV bytes over the SSH link.

- Claim: `latency + bytes / bandwidth`, fitted on workloads B and C (198 to
  293 MB), predicts workload A's cross-host handoff times (66 and 85 MB)
  within the noise floor.
- Noise floor: within one direction, the B and C groups imply bandwidths that
  differ by 4% to 6%. A deviation on A has to exceed 6% to count.
- Line (fixed latency 33.2 ms, the measured round trip): GPU to TPU
  0.357 Gb/s, TPU to GPU 0.382 Gb/s. Predicted for A: GPU to TPU target
  1,935 ms, draft 1,512 ms; TPU to GPU target 1,811 ms, draft 1,416 ms.
- Predictions, written before opening any workload A file:
  Andrew: A is slower than the line, because fixed overhead is a larger share
  of a small transfer. Claude: A is within 6% of the line, because Gabe's
  no-model probes show only about 18 ms of fixed cost beyond the round trip.
- Confound, with direction: A has 1,472 output tokens, so one request's
  drafter round trips overlap the next request's KV transfer on the same SSH
  stream. That would push A above the line for a reason other than fixed
  overhead. The first request of each trace has the link to itself and is
  reported separately.
- What this check cannot show: anything about the 30 Gb/s threshold. The real
  link is about 70 times slower. It tests one ingredient of the model, the
  transfer-time formula, outside the sizes it was fitted on. The endpoints
  are a GPU and a TPU, so device-side pack and admission cost is included in
  every measured handoff.
- Command: `python3 experiments/06-link-threshold/validate_handoffs.py
  --open-a`. Gabe's sweep was still running; the result names how many A
  files were present.
- Measured (2026-11-26 21:27 UTC, all 40 workload A files; interpretation
  pending): GPU to TPU target 1,896 ms (-2.0%), draft 1,654 ms (+9.4%); TPU to
  GPU target 1,758 ms (-2.9%), draft 1,372 ms (-3.1%). Three of four paths are
  within the 6% noise floor; the GPU to TPU draft cache is slower than the
  line. First-request-only values differ from these by under 0.5 points on
  three paths; on the GPU to TPU target path the first request is +5.1%.

## Planned follow-ups, not part of this card

- A GPU spot-check with the live simulator at two or three bandwidths around X
  once the A100s are free.
- Workload B near 12 req/s (output 320 tokens, so the same delay costs five
  times less TPOT and X should sit closer to rho = 1), and workload A as a
  control where colocation should win at every bandwidth.
- TPU prefill to A100 decode.

## Design changes after the pilot or after seeing data

- 2026-11-26, pilot: the injected-latency check reads +98.6 ms on the median
  handoff, not exactly +100 ms, because the extra delay also shifts when the
  decode loop notices each transfer. The check stays, read as "about 100".
- 2026-11-26, pilot: raw data keeps each request's timeline (arrival, prefill,
  first token, send, link start and end, admission, done) but not all 64
  token timestamps, to keep the output at 13 MB on a disk that is 88% full.
- 2026-11-26, after the first full sweep: added 3 and 4 Gb/s, because the
  independent-link series (exploratory) crossed between 2 and 5 Gb/s and the
  grid could not place it. The confirmatory series was not affected.

<!-- The result section is appended here by results-interpretation. -->
