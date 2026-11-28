# Which split survives which link (workloads A, B, C)

Status: both stages run; result drafted, the finding awaits Andrew's wording. Owner: Andrew. 2026-11-27. Base
commit `7ffe3a6` plus the shared-link hook (CALCULATOR.md C8), uncommitted, as
in experiments 06 and 07. Follows `06-link-threshold` and `07-link-goodput`.

## 1. Purpose and claim

- Purpose (who cares, what changes for them): specialised hardware is not in
  every datacentre, so using it can mean splitting a serving pipeline across a
  link that may span sites. Two kinds of traffic can cross that link: one KV
  cache per request (prefill/decode split), or one small message exchange per
  drafting round (drafter/verifier split). Someone choosing a split needs to
  know which property of the link each one needs.
- Claim (one sentence, could be false, has a quantity): each split is bounded
  by one link property and is indifferent to the other. The prefill/decode
  split beats colocation only above a bandwidth (A never, B 20 Gb/s, C
  29 Gb/s) that one-way latency up to 100 ms moves by less than 10%. The
  remote drafter beats same-chip greedy only below a round trip (A 44 ms, B
  25 ms, C 7 ms) that bandwidth between 0.1 and 100 Gb/s moves by less than
  1 ms.
- Take-away if it holds: cache handoff needs bandwidth and token exchange
  needs proximity, and Jan's workloads say which one you are buying:
  prompt-heavy work (C) gains from the cache split and needs a fat link,
  answer-heavy work (A) gains from drafting and needs a near one.
- Take-away if it fails: the two link properties interact (latency eats into
  the cache split, or message size matters for drafting), and a split cannot
  be judged from one number about the link.
- Shared conventions (workload, metric definitions, thresholds, units): Jan's
  workloads: A 576 in / 1,472 out, B 1,728 / 320, C 1,984 / 64, seed 1234.
  TTFT ends when prefill produces the first token (`system/metrics.py`), so
  link cost appears in TPOT = (last - first) / (output - 1) and in
  attainment, not in TTFT. Bandwidth in Gb/s; latency is one-way, round trip
  is twice that. KV size 147,456 bytes per prompt token. Each split is judged
  against its own baseline, because the two halves run on different engines:
  - prefill/decode: goodput (rate at 90% attainment of Jan's limits, TPOT
    26 ms) divided by Jan's measured colocated goodput, as in experiment 07.
    Batched flash2 engine, each workload's best split (1P/3D, 2P/2D, 3P/1D).
  - drafter: decode time per output token for one request that has the
    decode lane to itself, same-chip greedy divided by drafting. Batch-one
    engine with one decode lane, two target-prefill chips, one whole drafter,
    one verifier, draft depth 5, Qwen3-8B target and 0.6B drafter. This is a
    claim about the speed of one stream, not about throughput: the engine
    serves one request at a time, so under Jan's arrival rates it passes at
    most 4 of 10 requests whatever the link, and the ordinary batched engine
    serves the same ten requests concurrently (TTFT 57 to 142 ms; TPOT 13.6,
    14.3, 17.6 ms on A, B, C). The batched engine's TPOT is drawn as a second
    baseline, so the drafter is also judged against ordinary serving.

## 2. Model and prediction

- Simple model: added time per output token =
  (latency + KV bytes / bandwidth + queue wait) / (output - 1), paid once per
  request, plus round trip / tokens per round, paid once per round.
  - Cache term: experiments 06 and 07. The link is one shared
    first-in-first-out pipe; the split stops paying when byte demand
    (rate x KV bits) reaches about 90% of the bandwidth.
  - Token term: drafting takes (draft + verify + round trip) per round and
    emits e tokens; greedy takes e x t_g for the same tokens. They are equal
    at round trip = e x t_g - (draft + verify). Measured on four A100s (Gabe,
    medians over ten requests): t_g = 13.2 ms per token on all three; e = 5.38,
    3.87, 2.49 tokens per round; round = 27.0, 26.6, 25.8 ms. Budget: 43.8,
    24.7, 7.4 ms.
- Leaves out, on purpose: everything on experiment 06's list (tails, cold
  starts, host-side per-byte cost, window-limited throughput, handshakes);
  SSD, whose forecast can hide part of a round trip behind verification;
  a drafter on different hardware (enters as a longer draft time, tested as
  an exploratory series); message loss and jitter; combining both splits.
- Reference, and why it is trusted: real runs at the two ends of the link
  range. On-node (674 Gb/s, 0.15 ms): Jan's measured goodput and Gabe's
  four-A100 drafting runs. One SSH stream (0.36 Gb/s, 33.2 ms round trip):
  Gabe's physical handoffs (within -3% to +4% of the line on 11 of 12 paths)
  and his per-round overhead, 33.5 ms in serving against 32.4 to 33.2 ms
  probed. Ten requests per workload on the drafter side, one seed on Jan's.
- First guess (2026-11-27, before discussion): Andrew: bandwidth matters very
  little for drafting, because the messages are small and frequent; the
  remote drafter stops paying when the round trip exceeds the time taken to
  draft (about 12 ms per round on all three workloads). Claude: agrees on
  bandwidth; the budget is what drafting saves per round, not the draft
  time: 44, 25 and 7 ms.
- Agreed prediction (2026-11-27, before running): the numbers in the claim,
  from the model. Written by Claude from the measured inputs; Andrew agreed
  the design and metrics and has not yet reviewed these numbers.
  The two guesses separate on A at a 25 ms round trip (Andrew: drafting
  loses; model: wins) and on C at 9 ms (Andrew: wins; model: loses). Stage 1
  cannot decide between them, because the replay adds one round trip per
  round by construction; stage 2 can.
- If the claim were false we would see: a cache line that leans (crossing
  moves by several Gb/s between 50 us and 100 ms), a drafter line that leans
  (break-even round trip changes by milliseconds between 0.1 and 100 Gb/s),
  or, in stage 2, a measured break-even far from the budget because the real
  engine hides or multiplies round trips.

## 3. Design

- Varies: stage 1, the link in the model. Drafter side: round trip 0 to
  100 ms at 10 Gb/s, and bandwidth 0.1, 0.36, 1, 10, 100 Gb/s at each
  workload's predicted break-even. Cache side: bandwidth near each crossing
  at one-way latency 50 us (experiment 07's results, reused), 16.6 ms and
  100 ms. Stage 2 repeats a few of these points on real A100s with the link
  emulated.
- Held fixed: workloads, splits, engines, draft depth 5, arrival seed 1234
  (drafter) and seeds 1234 to 1238 (cache), A100 compute on both sides of the
  link so that only the link varies.
- Baselines (reference / model / bound): colocated (cache) and same-chip
  greedy (drafter) at 1.0; the budget formula; the on-node link as the bound;
  the SSH link as the real far point.
- Confounds (removed, or accepted with direction): tokens per round differ by
  workload (5.4, 3.9, 2.5) and depend on prompt content as well as answer
  length; Jan's prompts are synthetic, and on a real coding prompt Gabe
  measured 4.7. So the drafter lines for A, B and C are specific to these
  prompts, direction unknown. The two halves use different engines and
  different metrics; each line is a break-even against its own baseline and
  the figure says so. The greedy baseline keeps the drafter's chip idle,
  which favours drafting less than a baseline that used all four chips.
- Noise floor (identical runs differ by): drafter: Gabe's order-reversed
  repeats changed TPOT by a median 0.2%, at most 4.2%. Cache: range across
  five arrival seeds, about 1 Gb/s at the crossing in experiment 06.
- Runs: stage 1: about 100 replays of ten requests (seconds) and about 150
  goodput searches (minutes), one low-priority CPU core. Stage 2: see below.
- Command, seed, environment, output path: from the repository root,
  `CUDA_VISIBLE_DEVICES= PYTHONPATH=. nice -n 19 python
  experiments/08-link-map/drafter.py`, the same for `cache.py`, then
  `~/andrew/plot-venv/bin/python experiments/08-link-map/plot.py`. Outputs: `results/drafter.csv`,
  `results/cache.csv`, `figures/map.png`. Inputs, read only: Gabe's
  `a100-verifier.zip` (`lt-serving/*/{sequential,selected}-raw.jsonl`),
  experiment 07's `results/goodput.csv` and `sweep.py`, experiment 06's
  `inputs/pd-profiles.json.gz`.

### Stage 2, on real A100s (needs reserved hours and two agreed seams)

"Mostly what exists": real compute, emulated link, predictions from stage 1
written first.

- Drafter side: Gabe's loaded four-A100 job (`lt-serving/run.sh`) with one
  sleep of the chosen round trip added to each drafter call (start, propose,
  evict). Points per workload: 0, one on each side of the predicted
  break-even by at least 25%, and the two separating points (A at 25 ms, C at
  10 ms). Seam to agree with Andrew and Gabe: a wrapper around the drafter
  role in our own runner script, no edit to his files. His `loaded_lt.py`
  already patches one function at run time and then runs `loaded_entry.py`;
  our entry would do the same and also wrap the drafter worker's three calls
  with a sleep. It needs his pinned engine tree (`3b38397`), his built
  cuBLASLt library, his Python environment and a slot in his GPU allocation
  guard (`CS349E_ALLOCATION`), so Gabe has to agree to the launch.
- Cache side: the live simulator (`run_experiment.py --sim-inter`) on B and C
  at two bandwidths on each side of the crossing, at 50 us and 16.6 ms. Seam
  to agree: the live simulator needs the shared-link rule the calculator has
  (C8); today its transfers are independent (DESIGN.md D3), which moves the
  threshold from 30 to under 4 Gb/s in experiment 06.
- Both seams agreed by Andrew on 2026-11-27: D3 was rewritten to make the
  link between hosts shared and the live simulator implements it; Gabe and
  Andrew share the team's permission to run his job from our entry script.
  Launchers, each refusing to start while any GPU is in use:
  `drafter_gpu.py --out ~/andrew/link-map-gpu` (then `--score` on the same
  directory) and `cache_gpu.sh`. Neither has run on a GPU yet; only their
  dry runs, the delay wrapper and the shared pipe were checked on the CPU.
- Four chips are needed; all four were in use by another team on 2026-11-27.
- Predictions for the stage 2 points (2026-11-27, from stage 1, before any
  GPU run). Drafter, median decode ms per token, greedy 13.2 to 13.3:

  | Workload | Round trip (ms) | Predicted ms per token | Drafting wins? |
  |---|---:|---:|---|
  | A | 0 / 25 / 33.2 / 60 | 5.0 / 9.7 / 11.2 / 16.2 | yes / yes / yes / no |
  | B | 0 / 12 / 20 / 33.2 | 6.9 / 10.1 / 12.2 / 15.8 | yes / yes / yes / no |
  | C | 0 / 4 / 10 / 15 | 10.3 / 12.1 / 14.7 / 16.9 | yes / yes / no / no |

  A at 25 ms and C at 10 ms are the points where Andrew's rule (round trip
  against draft time, about 12 ms) and the budget disagree.
  Cache, attainment at the colocated goodput rate, seed 1234, the same at
  50 us and 16.6 ms within 1.5 points:

  | Workload, split, rate | Bandwidth (Gb/s) | Predicted attainment |
  |---|---:|---:|
  | B, 2P/2D, 9.50 req/s | 14 / 17 / 23 / 26 | 7% / 11% / 100% / 100% |
  | C, 3P/1D, 10.68 req/s | 23 / 26 / 32 / 36 | 3% / 47% / 100% / 100% |

## 4. Target figure

```
        A  short prompt, long answer   B                 C  long prompt, short answer
one-way
latency
100 ms |                          |        |          |             |
       |                          |        | cache    |             | cache
 22 ms |======================    |        | split    |             | split
 12 ms |  drafter pays            |========|=======   |             | pays
  4 ms |  (cache split never      | drafter| both     |=============|======
       |   beats colocation)      |        |          |  drafter    | both
       +------------------------  +--------|--------  +-------------|------> bandwidth
       0.1                  100           20                        29   Gb/s (log)
   x one SSH stream (0.36 Gb/s, 16.6 ms)     o on-node link (674 Gb/s, 0.15 ms)
```

- Caption (the take-away): cache handoff needs bandwidth, token exchange
  needs proximity; from answer-heavy to prompt-heavy work the region where a
  split pays turns from a low-latency band into a high-bandwidth band.
- False-claim version would show: lines that lean instead of running along
  the axes.

## 5. Checks

- Known-answer (null, hand-computable, injected):
  1. Drafter replay with no link reproduces Gabe's measured TTFT and TPOT for
     every request (the schedule is rebuilt from the scheduler's rules, not
     copied), within 2%.
  2. By hand: at a 33.2 ms round trip A's drafting costs
     (27.0 + 33.2) / 5.38 = 11.2 ms per token against 13.2 for greedy, so A
     still wins; B costs 15.5 and loses.
  3. Injected: adding 10 ms per round raises each request's decode time by
     10 ms x (rounds + 2).
  4. Cache: at 50 us the new runs reproduce experiment 07's goodput exactly
     (same seeds, same code).
  5. Real link (added 2026-11-27 after the drafter replay, before computing
     it; one request's row had been seen): Gabe ran the same ten requests per
     workload with the drafter on a v6e across the SSH link and the same
     sequential verifier (`true-mixed-k5`, GGTG direct). The model says each
     request's decode time exceeds its all-A100 run by a fixed cost per
     drafter call: 33.2 ms of round trip plus about 14 ms of slower drafting
     (6.45 against 3.40 ms per emitted token on Gabe's coding prompt, 4.7
     tokens per round), so about 48 ms per call with no fixed offset, for all
     30 requests from 28 to about 380 calls. Null: in greedy mode nothing
     crosses the link, so the same comparison should give zero.
- Accounting (parts to log, and the sum they should give): per request,
  decode time = measured decode time + calls x round trip + message bytes /
  bandwidth; ten requests in, ten out.
- Raw data kept: one row per request per link setting (drafter); one row per
  goodput search (cache).
- Regime, and how the run confirms it: drafter side is one stream at a time
  (low load). The measured runs are a ten-request burst through one decode
  lane, so the replay also reports the TPOT that nine of ten requests meet
  under that queue; its break-even must agree with the unloaded one within
  2 ms, since both arms wait in the same queue. Cache side is at goodput, the
  edge of the limits, as in experiment 07.
- Confirmatory metrics: the bandwidth where B and C cross 1.0 at each
  latency; the round trip where A, B and C cross 1.0 at each bandwidth.
  Exploratory: SSD; a drafter 1.9 times slower (the v6e/A100 draft-time ratio
  Gabe measured on the coding prompt); TTFT; curve shapes.

## Design changes after the pilot or after seeing data

- 2026-11-27, before any run: the drafter metric agreed in discussion was
  loaded TPOT against same-chip greedy. It is now unloaded decode time per
  token, with the batched engine's TPOT as a second baseline, because the
  loaded comparison sets drafting against a one-request-at-a-time baseline
  that ordinary batched serving beats by a wide margin. The loaded figure is
  kept as a check. Predictions are unchanged: the budget formula already
  used unloaded per-token times.
- 2026-11-28, after both stages: the map's latency axis is now the round
  trip, not the one-way latency this card's sketch and claim use. The
  probes measured round trips and the drafter runs injected them, and the
  latency figure and the tables already used them, so the same limit read
  as two numbers (22 ms one way on the map, 44 ms round trip elsewhere).
  The link model's latency parameter stays one way. The map also gained
  the SSD line from experiment 09 and the real-link outcome from
  experiment 11.
- 2026-11-27, stage 1: SSD was not replayed. Its forecast overlaps
  verification, which a replay that adds one round trip per call in series
  cannot represent. Left for stage 2.
- 2026-11-27, stage 1: check 5 (real link) was added after the drafter
  replay and before its numbers were computed.

## Stage 1, observed values (2026-11-27, CPU; interpretation pending)

Regenerate with `drafter.py`, `cache.py`, `anchor.py`, `plot.py`; figure
`figures/map.png`.

- Cache split, bandwidth where goodput crosses colocated, mean of five seeds
  [seed range], at one-way latency 50 us / 16.6 ms / 100 ms: B 19.7 / 19.7 /
  19.8 Gb/s [18.9, 21.5]; C 29.3 / 29.4 / 30.3 Gb/s [28.3, 31.5]; A never
  (0.85 at every latency).
- Remote drafter, round trip where median decode time per token equals
  same-chip greedy: A 43.6, B 23.8, C 6.8 ms, the same within 0.1 ms from 0.1
  to 100 Gb/s. Against the batched engine's TPOT: 45.8, 27.8, 16.6 ms.
- Per request, the same break-even ranges from 17.7 to 50.8 ms on A, 8.1 to
  48.7 on B and -1.9 to 39.7 on C; tokens per round range from about 2 to 6
  within each workload. Under the ten-request queue the nine-of-ten TPOT
  breaks even at 26.7, 18.8 and 3.3 ms.
- Checks. 1: the no-link replay reproduces measured TPOT within 0.6% on A
  and B and 2.1% on C drafting (limit 2%), and TTFT within 2.5% except C
  drafting at 8.3%. 3: exact. 4: exact. Regime: the loaded and unloaded
  break-evens differ by 3.5 to 17 ms, more than the 2 ms the card allowed.
  5, real link: over 30 requests with 13 to 441 drafter calls the extra
  decode time is 38.9 ms per call - 273 ms (R^2 0.9992); per call A 38.2, B
  33.6, C 31.9 ms against 33.2 ms of round trip, so the v6e drafter adds 0
  to 5 ms per round, not the predicted 14; 5 of 30 requests took a different
  number of rounds; greedy across the two placements differs by -0.4%.
- To take up at interpretation, once live results exist (Andrew,
  2026-11-27): the drafter limits for A, B and C each rest on ten prompts
  whose per-request limits mostly overlap, so they may reflect which prompts
  were sampled and not the workload's shape. One way to show it: plot the
  limit against accepted tokens per round, with A, B and C as points. The
  figure is kept as it is until then.
- Exploratory: with a drafter 1.9 times slower the break-evens are 32.2 and
  13.1 ms on A and B and drafting never pays on C. Below the crossing the
  cache split also fails TTFT on B (437 to 487 of 570 requests at 14 and
  17 Gb/s), because the link backlog stalls prefill.

<!-- The result section is appended here by results-interpretation. -->

## 6. Result

Interpreted 2026-11-27, in draft: the tables are observed values; the finding
and the retro are Claude's wording and wait for Andrew's. Stage 2 ran on four
A100s from 22:08 to 23:05 UTC, from commit `6ebded1`. Raw files:
`~/andrew/link-map-gpu/drafter/` (drafter side) and `results/linkmap-*.jsonl`
(cache side). Scored by `gpu_check.py`; figures `figures/map.png` and
`figures/tokens.png`.

Data in the repository, tracked although `results/` is ignored: the eight
summary tables in `results/*.csv` that the figures are drawn from, and
`results/gpu-runs.tar.gz` (2.9 MB), the 33 stage 2 run files with their
names and fields unchanged apart from the token arrays (`tokens`,
`token_times`, `token_ids`, and the per-round `inputs`), which are dropped;
68 MB with them. To score again: `tar -xzf results/gpu-runs.tar.gz -C <dir>`,
then `gpu_check.py --drafter <dir>/drafter --cache <dir>/cache`.

### Can the measurement be trusted?

| Check | Expected | Observed | Holds? |
|---|---|---|---|
| Drafter at round trip 0 reproduces Gabe's run | 5.02, 6.90, 10.31 ms per token | 5.02, 6.90, 10.27 | yes, within 0.4% |
| Outputs match the greedy reference | all 150 streams | all 150 | yes |
| Rounds per request equal Gabe's run | equal | equal (3,071, 862, 247 drafter calls) | yes |
| Each drafting row records its round trip | the requested value | the requested value | yes |
| Nobody else on the GPUs between arms | none | none | yes |
| Cache, every worker on one site | 100% | 100% on B and C | yes |
| Pipe carries one cache at a time | busiest 50 deliveries at least 1 transfer time apart | 0.996 to 1.084 | yes, within the 0.4% that late noticing allows |
| Control messages late, forward path | none | 3 `HANDOFF`, at most 0.25 ms | yes |
| Control messages late, backward path | only where DESIGN.md section 5 expects them | 1,299 `KV_DONE`, at most 118 ms, in the on-node runs and C at 32 to 36 Gb/s; none in an overloaded run | yes |
| Stage 1: no-link replay reproduces Gabe's TPOT within 2% | within 2% | within 0.6% on A and B; C drafting 2.1%, and its TTFT 8.3% | no, for C |
| Stage 1: loaded and unloaded break-even agree within 2 ms | within 2 ms | differ by 3.5 to 17 ms | no |

- Regime during the run: drafter side, ten requests through one decode lane,
  judged on decode time per token for one stream. Cache side, 60 s at each
  workload's colocated goodput rate.
- The first pipe check written (closest two deliveries) read 0.76 to 0.90. It
  compared the times at which the decode loop noticed deliveries, which can be
  one decode step late, and was replaced by the 50-delivery version above.

### Did the claim hold?

| Metric (confirmatory) | Predicted | Measured | Difference | Noise floor |
|---|---|---|---|---|
| B, bandwidth where the cache split crosses colocated, at 50 us / 16.6 ms / 100 ms | 20 Gb/s, moved under 10% | calculator 19.7 / 19.7 / 19.8; A100s: fails at 17, passes at 23, at both latencies | +0.5% at 100 ms | seeds, about 1.3 Gb/s |
| C, the same | 29 Gb/s, moved under 10% | calculator 29.3 / 29.4 / 30.3; A100s: 46% at 26, 99.8% at 32, at both latencies | +3.4% at 100 ms | seeds, about 1.3 Gb/s |
| A, the same | never | never (0.85 at every latency) | none | |
| Cache attainment at the 16 A100 points | 7, 11, 100, 100% (B); 3, 47, 100, 100% (C) | 7.0, 10.4, 100, 100%; 3.0, 46.2, 99.8, 100% | at most 0.9 points | not measured; one seed |
| Drafter break-even round trip, A / B / C | 44 / 25 / 7 ms (replay 43.6 / 23.8 / 6.8) | A100s: 41.1 / 21.6 / 6.3 ms | -6% / -9% / -7% | at most 4.2% (Gabe's repeats) |
| Drafter wins or loses at the 12 A100 points | as in the stage 2 table | 12 of 12 as predicted | none | |
| Bandwidth moves the drafter break-even | under 1 ms | under 0.1 ms in the replay; not run on A100s | | |

- Verdict: held, under these conditions. The cache split is bounded by
  bandwidth and the drafter by round trip, and every A100 point fell on the
  predicted side. The drafter break-evens are 6 to 9% below the predicted
  numbers, outside the noise floor, with the cause measured (below). The part
  of the claim that gave A, B and C different drafter limits is an effect of
  acceptance, not of the workload's shape as such: see the note on position
  in the answer under the exploratory observations.

### Deviations

| Deviation | Size (x noise) | Class | Mechanism | Confirming measurement |
|---|---|---|---|---|
| Drafting is 0.1 to 0.6 ms per token (0.8 to 6.0%) slower than predicted whenever a round trip is present (9 of 9 points) | 0.2 to 1.4 | model omission | compute slows after the chips wait: per round, drafting goes from 11.2 to 12.9 ms and verifying from 14.05 to 14.9 ms | done, from the stage timings; at 4 ms the rise is 0.7 and 0 ms. Why a chip slows after waiting is not established |
| The v6e drafter adds 0 to 5 ms per round across the real link, not the predicted 14 | | wrong input | the 1.9 times ratio came from a different prompt | done: 38.2, 33.6, 31.9 ms per call against 33.2 ms of round trip. Part of the 5 ms may be the slowdown above; not separated |
| Per-request break-evens span 18 to 51, 8 to 49 and -2 to 40 ms | far above | model omission | the limit follows tokens emitted per round, about 2 to 6 within every workload | done: `figures/tokens.png`, thirty requests on one line |
| Loaded break-even is 3.5 to 17 ms below the unloaded one | | instrument | the nine-of-ten statistic lands on the low-acceptance requests | consistent with the row above; not tested separately |

### Finding

- Finding (one sentence, Claude's draft): a prefill/decode split across a
  link needs bandwidth, 20 Gb/s on B and 29 Gb/s on C with a shared link, and
  does not care about distance up to 100 ms, while a remote drafter needs a
  short round trip, about 13 ms of budget per token it emits each round minus
  27 ms, and does not care about bandwidth; real A100 runs with the link
  emulated fell on the predicted side at all 28 points.
- Scope: tested with A100s on both sides, an emulated link (a delay per
  drafter call; a first-come-first-served pipe in the live simulator), Jan's
  A, B and C, ten synthetic prompts per workload on the drafter side, draft
  depth 5, one seed on the A100 cache runs. Not tested: a real link faster
  than one SSH stream, a v6e on either side in stage 2, SSD, bandwidth on the
  drafter side on A100s, a drafter that serves requests concurrently, sharing
  rules other than first come first served, real prompts.
- Take-away line and figure, for a later story: cache handoff needs
  bandwidth, token exchange needs proximity (`figures/map.png`); how near is
  set by how many drafted tokens are accepted (`figures/tokens.png`).

### Exploratory observations (hypotheses, not findings)

- Why A, B and C differ on the drafter side (added 2026-11-28). The formula
  holds nothing about the workload except tokens emitted per round. Prompt
  length does not move the per-round costs: verifying takes 14.0 to 14.1 ms
  and drafting 11.3 to 13.1 ms on all three. Acceptance depends on position
  in the answer: in the first 63 output tokens the three workloads emit 3.05,
  2.51 and 2.49 tokens per round (medians); after that A emits 5.70 and B
  4.63. C's answers are 64 tokens long, so they never reach the stretch that
  drafts well. Whether acceptance rises along a real answer, or only along
  these synthetic ones, is not known; Gabe's real coding prompt averaged 4.7
  over 1,024 tokens.
- Colocated drafting is faster than remote drafting at every round trip and
  on every workload. At 33.2 ms: A 11.7 (measured) against 5.0 ms per token
  colocated; B 16.2 (measured) against 6.9; C 24.8 (replay) against 10.3.
- With an A100-speed drafter, workload A's drafting still beat greedy at a
  33.2 ms round trip, the latency of our SSH link (11.7 against 13.2 ms per
  token).
- Below the crossing the cache split fails differently on B and C: on B the
  backlog reaches prefill and TTFT fails (p50 8.5 s at 14 Gb/s); on C TTFT
  stays at 130 ms and TPOT fails.
- From the measured profiles, v6e prefill is about twice as fast as A100
  prefill and v6e decode cannot meet the 26 ms TPOT limit. One calculator
  run puts C with v6e prefill and A100 decode at 2.43 times colocated on a
  fast link, which would need about 60 Gb/s.

### Retro

- Predicted wrongly, and what would have let me predict it. Andrew: that the
  drafter stops paying when the round trip exceeds the draft time (about
  12 ms). On A at 25 ms drafting still won (10.2 against 13.2 ms per token);
  on C at 10 ms it lost (15.1 against 13.3). Counting what a round saves, not
  what it costs, gives both. Claude: the 14 ms for a v6e drafter, by carrying
  a ratio from another prompt; the 2 ms agreement between loaded and unloaded
  break-evens, by ignoring that requests differ; and no slowdown after
  waiting.
- First reading of the results that changed, and what changed it: Andrew's,
  to be written.

### Next

- A heterogeneous series: v6e prefill to A100 decode on C, if Andrew agrees.
- More than ten prompts per workload, and real ones, on the drafter side.
- Bring the calculator's link sharing in line with D3 once experiments 06
  and 07 and the calculator hook are committed.
