# Review of the link story: challenges and Andrew's answers

Started 2026-12-01. The published page (`STORY.md`, "Link Story Draft") was audited
twice: once against the cards and scripts, once by a reader given only the page.
Each challenge is taken in turn. Andrew's answers are recorded as he gave them;
Claude's challenges are marked as such. A challenge is closed only when Andrew says so.

| # | Challenge | Status |
|---|---|---|
| 1 | Motivation and contribution framing | open |
| 2 | The queue test: verdict, one-sided bias, B's crossing at 98% load | not started |
| 3 | "Pays" means two things (goodput against colocation; one stream against no drafting) | not started |
| 4 | Numbers that do not reconcile (C at 25 / 29 / 29.3; "Measured" column; 33 against 50 to 59 ms) | not started |
| 5 | "At any distance" | not started |
| 6 | The drafter evidence (workload against acceptance; real v6e runs without a noise floor) | not started |

## 1. Motivation and contribution framing

What the audits found: the page opens with its answer and never states the question,
why there are two sites, or why a link model is used instead of measurement. The
reader given only the page ranked "the headline threshold is never tested on a real
link" as the most damaging challenge, so the simulator reads as a gap, not as the
contribution.

### Andrew, 2026-12-01

- We want to test disaggregation, not only the usual prefill/decode split but also
  SD and SSD, by seeing whether specialised hardware can run specialised parts of
  LLM inference.
- We do not have much variety in hardware, and we have only two nodes, a fixed
  latency apart.
- That drives the first motivation on the comms side: to provide a simple model of
  the link between two devices.

### Claude's challenges, 2026-12-01

1. **The step from specialised hardware to a link is missing.** Specialised hardware
   only forces a link if it is not beside the general hardware. Card 08 has the
   premise ("specialised hardware is not in every datacentre, so using it can mean
   splitting a serving pipeline across a link that may span sites"); the statement
   above does not. Without it the first question is "why not put the chips side by
   side?".
2. **The statement gives the constraint, not the question.** "Two nodes, a fixed
   latency apart" explains why a model is needed. The motivation a reader needs is
   the decision: for a link with a given bandwidth and round trip, which split pays?
3. **What is fixed is misnamed.** For prefill/decode the binding limit of the real
   link is bandwidth, not latency: it delivers at most about 10 Gb/s and the
   thresholds are at 20 and 29 Gb/s. Bandwidth can be varied downwards (stream
   count) and delay can be added, so the unreachable region is above 10 Gb/s and
   below 33 ms. For the drafter the real link is informative as it is: 33 ms lies
   between A's limit (41 ms) and B's (22 ms).
4. **The link model is not the contribution.** The page itself calls it "the link
   model everyone uses". What is ours: the cost per output token (round trips per
   token, bits per token), which classifies any split; and the simulator that puts
   real compute behind the modelled link, so a threshold can be located where no
   link exists.
5. **The motivation is heterogeneous hardware; most of the evidence is not.** 24 of
   the 34 walk-the-line runs, the 16 crossing runs and every injected-delay drafter
   run have A100s on both sides (card 07: "so that only the link varies"). Only the
   v6e prefill line (10 runs, workload C) and the v6e drafter (three workloads, one
   round trip) use the specialised chip. The v6e is about twice as fast at prefill
   but slower at drafting than an A100, so "specialised hardware" motivates the
   prefill/decode split better than the drafter split.

### Why the hardware sits across a link (closed by Andrew, 2026-12-01)

- Andrew: the specialised hardware sits at some remote place. Two reasons: we may
  not be able to put chips next to each other on demand; and splitting across
  sites allows more flexible use of resources.
- Claude, no objection, two consequences noted:
  - The first reason settles the drafter's baseline. A remote drafter is slower
    than a colocated one at every round trip, so it only makes sense when a
    colocated drafter is not on offer; the comparison is then against no drafting,
    which is what the page uses. To be carried into challenge 3.
  - The second reason does not need specialised hardware: flexibility applies to
    identical chips too. It is the motivation that the A100-on-both-sides runs
    serve directly (challenge 5 above).

### The question the page answers (Andrew, 2026-12-01)

- Andrew: it is a simple transition. Given the hardware we have, can we fit a
  model that predicts, given a latency and RTT, whether we should split or not.
- Claude's challenges:
  - **"A latency and RTT" names one property twice.** The two inputs are bandwidth
    and round trip. This is the same slip as challenge 3 above, and it matters
    because bandwidth is the property that decides prefill/decode.
  - **The model is not fitted.** Its compute timings are measured with each part
    running alone and the link has two parameters; the model then predicts, and
    the real-chip runs test the prediction. "Fitted" invites the reply that a
    fitted model agrees with its own data. Bandwidth is supplied from a
    measurement in only two places: the link pilot (the rate a burst sustained
    just before each run) and the real-KV runs across the link (the bandwidth
    each run delivered), and the page says so for both.
  - **"Given the hardware we have" limits the numbers, not the form.** The cost
    per output token holds for any hardware; 20 and 29 Gb/s hold for four A100s
    at Jan's rates. To be carried into challenge 4.
- Wording Claude proposes, for Andrew to accept or change: "For a link with a
  given bandwidth and round trip, does a split pay? We have one real link, so we
  build a model from measured parts to answer it for links we do not have."
- The page already ends on this question's answer (the map). It does not open
  with the question.

### What the contribution is (Andrew, 2026-12-01)

- Andrew: all three, in this order. The link model, which is the basis of the
  analysis; it drives the creation of the simulator (compute is measured, the
  model is end to end); and then ultimately the cost per output token.
- Claude's challenges:
  - **A basis is not a contribution.** The formula (latency + bytes / bandwidth,
    one first-come-first-served pipe) is textbook, and the page calls it "the link
    model everyone uses". What is ours in it: choosing the shared pipe over
    independent transfers, and checking on the real link that queued caches wait
    as the pipe says (experiment 13).
  - **The order given is the order of building, and it is not a chain.** The cost
    per output token follows from the link model alone, by dividing by the answer
    length; it does not need the simulator. The two do different jobs. The
    per-token form says which link property binds and gives the floor
    (rate x KV bits: 19.4 and 25.0 Gb/s). The simulator says how much, because the
    threshold also holds queueing inside the latency limits (19.7 and 29.3 Gb/s;
    17% above the floor on C).
  - **"The simulator" is two instruments, and the description fits only one.**
    The calculator (`CALCULATOR.md`) measures prefill and decode each alone and
    merges the logs in virtual time: "compute is measured, model end to end".
    It draws every line (rung 1). The live simulator (`DESIGN.md`) runs the
    workers together on real chips and replaces only the KV transfer. It makes
    the dots (rung 2). The page names neither.
  - **The simulator is a prefill/decode instrument.** The drafter side uses a
    budget formula and a delay injected per drafter call; neither the calculator
    nor the live simulator. And the calculator cannot model colocation: the
    baseline every ratio is divided by is Jan's measurement.
- Order Claude proposes to claim, for Andrew to accept or change:
  1. the cost per output token: the idea a reader can carry to other hardware;
  2. the calculator and the live simulator: the instruments that locate a
     threshold where no link exists;
  3. the link model: borrowed, with our part being its check on the real link.
  The order of telling on the page (link model, per-token form, evidence) can
  stay as it is.

- Andrew, 2026-12-01: agreed, the link model is the basis, not a claimed
  contribution.

### What data supports the link model (Andrew's question, 2026-12-01)

Andrew asked what data we have that the link model is accurate, stated as plainly
as possible. Claude's answer, from the cards; Andrew has not yet judged it.

The model makes two claims. Only experiment 13 (the link pilot) tests either one
on real bytes over the real link, and only up to about 10 Gb/s.

| Claim | Data | Result |
|---|---|---|
| A lone transfer takes a fixed delay plus bytes / bandwidth | Cache-sized buffers of 85, 255 and 293 MB sent one at a time over 8, 16 and 32 streams, on three occasions | Every size within 3.4% of one straight line. The fixed delay is 44 to 59 ms, where 16.6 ms was assumed |
| Transfers share one pipe, first come first served | Six runs of 300 cache-sized transfers queued at 80% and 90% load, at 5.9 to 9.3 Gb/s | The bandwidth the pipe needs to reproduce the measured p90 delay is 0.98, 0.98, 0.97, 1.00, 0.97 and 0.91 of the rate the link sustained: inside the 10% mark every time, and below 1 every time |

Weaker support: Gabe's six serving runs that moved real caches across the link
(0.57 to 1.24 Gb/s) match the shared-pipe calculator within 5% on five. They are
far over capacity and are given the bandwidth each run delivered, so they check
the bookkeeping of a full pipe, not the model.

What does not count: the 50 real-chip runs with the link emulated. Their link is
the model's own pipe.

What the data does not cover:

- Nothing above about 10 Gb/s; the thresholds are at 20 and 29.
- The model is given the link's rate measured just before each run. The same 16
  streams sustained 7.0 Gb/s in the evening and 9.3 at night, and the one poor
  run is the one where the rate fell 8.6% during the run.
- The straight-line result uses a yardstick chosen after seeing the data; the
  one written beforehand (A against the line through B and C) failed, at 13 to
  20%.
- Loads of 80% and 90% only; B's crossing sits at about 98%.
- One direction, memory to memory, no serving and no chips involved.

Wording Claude proposes: "up to 10 Gb/s the real link behaves as the model's pipe
to within 10% in bandwidth, provided the model is given the rate the link is
delivering at the time." This leads into challenge 2.

### With or without queueing, and how to draw it (Andrew's questions, 2026-12-01)

- Andrew asked whether the link model in the table above is with or without
  queueing. Claude: both. The first row tests it without (one transfer at a
  time); the second with. The model used for every prediction is the one with
  queueing: a cache starts once it has arrived, the latency has passed and the
  cache ahead of it has finished; it then takes bytes / bandwidth.
- Andrew asked for the best way to visualise a link model with latency, queueing
  and bandwidth. Claude's recommendation, not yet judged by Andrew: cumulative
  bytes against time, with two curves.
  - Offered: a step up by one cache at each arrival.
  - Delivered: flat while the pipe is idle, rising at a slope equal to the
    bandwidth while it is busy.
  - Each ingredient is then a shape: bandwidth is the slope, latency is the fixed
    shift before the delivered curve starts to rise, and queueing is the
    horizontal gap between the curves, which widens when arrivals bunch.
  - The measured delivered curve can be laid over the model's. The link pilot's
    rows hold each transfer's arrival and last-byte time (`replay.csv`,
    `cross-*.jsonl`), so it can be drawn from real data.
- Alternatives Claude set aside: a timeline of bars (clear for five transfers,
  cannot carry measured against model for 300); delay against load (shows why a
  nearly full link is sensitive, but it is a consequence of the model, not the
  model); the delay distributions now in `queue.png` (an outcome, with no
  mechanism visible).
- Claude's challenge: one figure cannot both explain the model and prove it.
  Step 2 should explain it on a short window of real transfers; the verdict
  (bandwidth needed over sustained rate) stays in step 6.

### Draft figures, and explaining against testing (2026-12-01)

Andrew asked for the cumulative figure drawn from the real pilot data, to see it
before deciding, and to discuss what is fundamentally different between
explaining the model and proving it.

- Drawn by `pipe_draft.py` from experiment 13's `replay.csv` and `summary.csv`
  (drafts, not in the story): `figures/draft-pipe-explain.png` and
  `figures/draft-pipe-test.png`. Published privately for Andrew as "Link Model
  Figures".
- `draft-pipe-explain.png`: cumulative caches against time for the first 20
  caches of the 16-stream night run at 90% load (chosen by rule, not by fit).
  Offered staircase, the model's delivered line at 9.3 Gb/s, measured last bytes
  as diamonds. Observed: the diamonds lie on the line; the last ones are about
  0.15 s late. The fixed delay (47 ms) is too small to see at this scale.
- `draft-pipe-test.png`: delay of every queued cache, in arrival order, for all
  six runs (1,800 caches), measured against the model. Observed: in five panels
  the measured delay rises and falls where the model's does, with higher peaks;
  in the 8-stream run at 90% load the measured delay is 5 to 9 s from about 15 s
  to 95 s into the run while the model stays at 1 to 4 s, and the two meet again
  by about 100 s.
- Claude's position on the difference, for Andrew to accept or change:
  - Explaining answers "what do you mean by the model?". It is a definition made
    visible. It cannot come out against us; the example may be chosen for
    clarity.
  - Testing answers "why should I believe it?". It sets the model's prediction
    against data the model was not given, on all of it, with a yardstick fixed
    beforehand, and it has to be able to fail.
  - "Proving" is too strong: the six runs did not break the model, within 10% in
    bandwidth, up to 10 Gb/s and at 80% and 90% load. Beyond that range the
    model is extrapolated, which is neither explaining nor testing.
  - The trap: an explanation drawn on real data reads as a test. Twenty caches
    on a line are an illustration, not evidence.
  - On the page now: step 2's figure is titled as a test and placed as an
    explanation; step 5 reads as a test of the link and cannot fail on the ramp;
    step 6 holds the test and gives no verdict.
- Questions put to Andrew: does the 8-stream run at 90% load break the model, or
  the rate the model was given; and should the explaining figure carry measured
  points at all.

### The derivation, link model to shared link (2026-12-01)

- Andrew: the draft article is still not clean and elegant enough. Start with the
  link model equation, then walk through how it gives the "cache finishes at"
  equation.
- Done in the draft article ("Link Model Figures"), as three aligned lines:
  1. `transfer time = latency + bytes / bandwidth`: one cache, idle link.
  2. `finish = arrival + latency + bytes / bandwidth`: the same on a clock; the
     first byte can land at arrival + latency.
  3. `finish = max(arrival + latency, previous finish) + bytes / bandwidth`: a
     shared link carries one cache at a time in arrival order, so the first byte
     also cannot land before the cache ahead has finished.
- Two cases of line 3: the cache ahead has finished, and line 3 is line 2 again;
  the cache ahead is still on the link, and `finish = previous finish + bytes /
  bandwidth`, where latency drops out.
- This is `sim/link.py`'s `Pipe` and `score.py`'s `pipe` exactly. The figure's
  labels now use the equation's terms; the comparison table of explaining against
  testing was removed from the article and stays in this file.
- Claude's note: the "latency" fitted on the drawn run is 47 ms, where the one-way
  ping is 16.6 ms; the article says so under the figure.

### The simulated link as three rules (2026-12-01)

- Andrew: the derivation and the cumulative figure are still not intuitive, and
  the step from the smooth line to the jagged line is unexplained ("was that one
  replay of the cache?"). The link exists because we have no access to other real
  links, so he took the simplest link he could think of: latency, bandwidth, and
  requests have to queue. The article overcomplicates that. Refine it, with a
  fresh agent as critic.
- Claude's answer to the question: the two figures plotted different quantities
  and the article never said so. The smooth line was caches delivered over time;
  the jagged line was the delay of each cache, one point per cache, jagged
  because arrivals are random. Each panel was one replay: the arrival times of a
  real run fed through the rule.
- Claude: the cumulative figure was Claude's recommendation and was the wrong
  choice for this job; it has to be decoded before it says anything.
- The article is rebuilt on Andrew's three ingredients, in the order a cache
  meets them:
  1. Wait: one cache crosses at a time, in the order they arrive.
  2. Cross: crossing takes bytes / bandwidth.
  3. Land: the last byte lands one latency later.
  `delay = wait + bytes / bandwidth + latency`; alone on the link the wait is
  zero and this is the usual link model. The wait has no formula: it comes from
  taking the caches one by one. This is the same rule as `sim/link.py`'s `Pipe`
  (`finish = max(arrival + latency, previous finish) + bytes / bandwidth`),
  read from the sender's side.
- Figures (`pipe_draft.py`; the two cumulative drafts were deleted):
  `figures/draft-link-rules.png`, one row per cache for the first 12 caches of
  the 16-stream night run at 90% load, each row showing wait, cross and land,
  with the real last byte as a diamond; `figures/draft-link-test.png`, one dot
  per cache for all six runs, delay on the real link against the delay the
  rules give.
- First fresh critic (given only the article's link): verdict "no". The model
  half nearly met the bar; the test half asked "does the real link follow the
  rules?" and never answered. Its main points, and what was done:
  - No stated answer and no yardstick. Done: the answer is the section heading
    and the figure title, with numbers.
  - Six panels with their own scales, "streams", "evening/night" and Gb/s to
    decode. Done: one panel, one scale, all 1,800 caches; the run that departs
    is the only one in colour.
  - No bridge between the figures; "delay" was never marked on the first. Done:
    the key brackets the whole row as "delay", and the second figure says each
    dot is one row.
  - The measured diamonds on the first figure showed a perfect fit that the
    second then contradicted, and hid the latency segment. Done: removed; the
    first figure now shows only the rules. (This settles, on the critic's
    advice, the question put to Andrew earlier; he can reverse it.)
  - The key sat in the data area at another scale. Done: moved above the plot,
    with the two numbers used (0.25 s to cross, 47 ms latency).
  - The equation block and "the wait has no formula" restated the rules a third
    and fourth time, and "caches sharing" read as splitting bandwidth. Done:
    removed; one sentence ties the rules to the usual link model.
  - Missing: what the link is and what crosses it. Done, in the opening lines.
- Wording Claude chose for the answer, from the measurements, for Andrew to
  accept or change: "In five runs of six, yes. In the sixth, the link slowed
  down." Behind it: the bandwidth the rules need to reproduce the measured p90
  delay is 0.965 to 0.998 of the rate given in five runs and 0.909 in the sixth,
  where the rate between back-to-back deliveries was 8.6% below the burst
  measured just before. Whether that run counts against the model or against
  its input is still Andrew's judgement.
- Second fresh critic, on the refined article: verdict "nearly". The half that
  explains the simulated link meets the bar. The check did not: "a link 0 to 4%
  slower" needed decoding, and "the link ran about 9% slower" was asserted, not
  shown. It proposed replaying the sixth run at the slower speed.
- That replay, done 2026-12-01 on experiment 13's committed tables (exploratory:
  thought of after seeing the data, not on the card). The rules are given, in
  place of the rate a burst sustained just before the run, the rate between
  back-to-back deliveries during the run (`gbps_back_to_back`: the same
  measurement, taken during the run). Caches within 20% of the rules' delay, of
  300, before and after:

  | Run | Speed before, during (Gb/s) | Within 20%: before | Within 20%: during |
  |---|---|---:|---:|
  | 16 streams, evening, load 0.8 | 7.00, 6.66 (-4.8%) | 168 | 220 |
  | 16 streams, evening, load 0.9 | 7.00, 6.96 (-0.6%) | 152 | 170 |
  | 16 streams, night, load 0.8 | 9.29, 8.94 (-3.8%) | 232 | 247 |
  | 16 streams, night, load 0.9 | 9.29, 9.07 (-2.3%) | 227 | 199 |
  | 8 streams, night, load 0.8 | 5.91, 5.78 (-2.2%) | 183 | 232 |
  | 8 streams, night, load 0.9 | 5.91, 5.41 (-8.6%) | 10 | 266 |
  | All | | 972 of 1,800 (54%) | 1,334 of 1,800 (74%) |

  In the sixth run the rules' median and p90 delay become 4.84 and 7.11 s against
  5.06 and 7.48 s measured (they were 1.69 and 3.13 s). One run gets worse (16
  streams, night, load 0.9). The link ran slower during every run than in the
  burst before it.
- What this means for the question put to Andrew (does the sixth run break the
  model, or the rate it was given): the data points to the rate. Claude's
  reading, for Andrew to accept or change: the rules describe the queue; what
  they need is the link's speed, and at 90% load that has to be right to within
  a few percent. By the card's own second criterion (rate during the replay
  within 5% of the burst) the sixth run still fails: the link was not steady.
- Other changes after the second critique: the key is drawn to scale in its own
  box; rule 1 says the next cache starts when the one ahead has crossed; the
  check is two panels on one scale (speed before, speed during) with the share
  of caches within 20% in each; the article says the real link also sent one
  cache at a time.

### The sixth run, the graph and the formula (Andrew, 2026-12-01)

- Andrew: "I think this is congestion." Note in the presentation that the bad
  run is excluded. One simple graph is enough: measured delay on y, modelled
  delay on x. For the formula, start with the alpha-beta model of messages, then
  add queueing latency in its most classical form.
- Done in the draft article ("Link Model Figures"):
  - Formula. `T = alpha + beta n` (the alpha-beta model: alpha latency, beta
    seconds per byte, n bytes). On a shared link `T_i = W_i + alpha + beta n_i`.
    The wait is Lindley's recursion (1952) for a single first-come-first-served
    queue: `W_(i+1) = max(0, W_i + beta n_i - (a_(i+1) - a_i))`, with `a_i` the
    arrival times. This is exactly `sim/link.py`'s `Pipe` read from the sender's
    side (latency delays delivery and does not occupy the link). Its classical
    average for equal sizes and random arrivals is Pollaczek-Khinchine for M/D/1:
    `W = rho / (2 (1 - rho)) x beta n`, which is 2, 4.5 and 9.5 crossing times at
    80, 90 and 95% load; card 13 already uses it.
  - Graph. `figures/draft-link-test.png`: one panel, measured against modelled
    delay, 1,500 caches of five runs, the model given the rate measured before
    each run (as the card specified). 962 of 1,500 (64%) are within 20% of the
    line.
  - Note. The article says one of six runs is left out, why, and what it
    showed: the link delivered 8.6% less during the run than just before, the
    limit for a steady link was 5%, and its delays were two to three times the
    modelled ones.
- Claude's challenges, for Andrew:
  - **"Congestion" is not supported by the run's own log, so the article does
    not use the word.** That run has the fewest retransmitted segments of the
    six (1,328, about 4 per cache, against 10 to 57 per cache in the others),
    and the gap between back-to-back deliveries is 0.433 s in each third of the
    run: a steadily lower rate for the whole run, not an episode. 0.433 s is 13
    round trips of 33.1 ms where the burst before took 12 (card 13 found that
    transfers step in whole round trips), or 12 round trips on the 36.7 ms
    route. Cause not established.
  - **The exclusion needs a rule stated before the data, and it has one.** Card
    13 said beforehand that the claim is false if the rate during a replay
    differs from the burst's by more than 5%. Read as a steadiness condition,
    that rule leaves out exactly this run (the others: -4.8, -0.6, -3.8, -2.3,
    -2.2%; one is close to the limit). On the card itself the run still counts
    as a failure of that criterion.
  - **Leaving it out narrows the claim.** What the graph supports is: on a link
    that holds its speed, delays follow the model. It does not show that a real
    link holds its speed, and one run in six did not. For the thresholds this
    means a bandwidth has to be dependable, not nominal.
  - The replay with the speed measured during the run (table above) is no longer
    on the article; it remains the evidence that the model fits that run once
    given the right speed.

### Figure wording (Andrew, 2026-12-01)

- Andrew: the row-per-cache figure is good for showing how the model works.
  Changes he asked for, all made:
  - The rows are the caches of requests: the y axis reads "Cache of request",
    numbered 1 to 12, and the rows are packed closely.
  - In the key the left end is "sent" (when the model has the sender send it)
    and the right end is "received", not "arrives". The article's text and the
    formula's `a_i` now say "sent" as well.
  - On the measured-against-modelled graph the diagonal is a dotted line with no
    label.
- Claude's note on "the caches for requests": in the link pilot each transfer is
  a buffer the size of workload C's cache (293 MB), sent from host memory to
  host memory; no request was served. Each stands for one request's cache, which
  is what the model treats it as, so the label is right for the model. The
  figure's subtitle keeps "real send times of twelve 293 MB caches".

### Is the simulator's link Lindley's recursion? (Andrew's check, 2026-12-01)

Andrew asked to confirm that the simulator and the link model use Lindley's
recursion. Checked in the code:

- Yes in substance, in all three places a queued link is computed. Each keeps
  the time the link frees and applies `free = max(ready, free) + bytes /
  bandwidth`, then adds latency to the delivery: the live simulator
  (`sim/link.py`, `Pipe.reserve`), the calculator's shared link
  (`experiments/07-link-goodput/sweep.py`, `schedule` with `fifo`), and the
  pilot's scoring (`experiments/13-link-pilot/score.py`, `pipe`). With
  `W = start - ready` that is `W_(i+1) = max(0, W_i + beta n_i - (a_(i+1) -
  a_i))`.
- Not in name: "Lindley" appears nowhere in the code or design documents. The
  rule was written as "one pipe, first come first served" (DESIGN.md, D3); the
  name was attached in this review.
- Where the simulator is more than the textbook queue:
  - `a_i` is when both ends are ready (the handoff is sent and the decode
    worker has posted its receive), not when the request arrives.
  - Only the link between hosts queues. Transfers on the same host do not share
    a link.
  - The queue feeds back: prefill stalls at `MAX_PENDING_SENDS` (16) pending
    sends, and a receive is posted only when a decode slot is free. In the
    textbook queue arrivals do not depend on the queue.
  - The Pollaczek-Khinchine average is not used anywhere to compute a result;
    card 13 uses it only to reason about sensitivity. Every delay comes from the
    recursion.

### "Sent" and "received" in terms of the workers (Andrew, 2026-12-01)

- Andrew's understanding, which he asked to have confirmed: the sender has to
  post the cache and the receiver has to have an empty slot, so it is an
  agreement of both sides; then the crossing is simulated; then the compute on
  the decode side is added.
- Confirmed in the code. `sim/client.py`, `recv_kv_async`: `ready = max(when the
  send was posted, now on the decode worker)`, and the decode worker posts a
  receive only when it has a free slot (`system/worker.py`). The link then gives
  the delivery time (`kv_done_t`). The decode worker admits the cache and
  decodes after that.
- One refinement, Claude's: the decode-side compute is not a term the link model
  adds. In the live simulator it is real compute (the worker admits a synthetic
  cache of the right shape and decodes on the chip); in the calculator it is the
  measured admit and step costs.
- Note added to the article under the row figure: "Sent is when both workers are
  ready: the prefill worker has posted the cache, and the decode worker has a
  free slot and has posted its receive. Received is when the last byte is
  delivered. The decode worker then admits the cache and decodes, which is
  compute, not link."

## Part 2: from the link model to a prediction (started 2026-12-01)

### What Andrew asked for

- The equation, the model and the measurement show how a link we do not have can
  be simulated. Next: how the simulator gives predictions of what the link does
  to a prefill/decode split.
- A teammate did not follow the old step 5 figure (`figures/bandwidth.png`): it
  shows the division by workload well, but he did not get the dots and the
  diamonds. With the simulation's legitimacy established, show only the blue
  line, with a simple description of how it is calculated.
- How the line is obtained, and how the y axis is measured and obtained, must be
  explained very clearly. Use a fresh agent to audit.

### What the line is (from experiment 07's code and card)

- Compute is measured once on real A100s, each part alone: each request's
  prefill and pack time, and the time of a decode step, an admission and an
  eviction at every batch size (`06-link-threshold/inputs/pd-profiles.json.gz`).
- For a bandwidth and a request rate, the calculator replays the requests
  (Poisson arrivals, 180 s for A, 60 s for B and C): measured prefill, the
  modelled link (first come first served, latency 50 us), measured decode with
  64 slots. That gives each request's TTFT and TPOT.
- Limits (Jan's): TTFT 171, 443 and 509 ms for A, B and C; TPOT 26 ms. TTFT
  ends when prefill produces the first token, so the link's delay falls on TPOT.
- Sustainable rate (Jan's goodput): the rate at which the share of requests
  within both limits falls through 90%, interpolated between the last passing
  rate and the first failing one.
- y is that rate over Jan's measured colocated goodput on four A100s (6.64,
  9.50, 10.68 req/s). The calculator cannot model colocation, so the numerator
  is calculated and the denominator is measured.
- Each plotted point is the median over five arrival seeds. Splits: A 1P/3D,
  B 2P/2D, C 3P/1D.

### Drafts (in the article, as Part 2)

- `predict_draft.py`; `--compute` runs the calculator (CPU only) for workload B
  at 10, 17 and 29 Gb/s over rates 3 to 14 req/s, seed 1234, into
  `results/predict_curves.csv`.
- `figures/draft-predict-point.png`: how one point is made. Left, the share of
  requests within the limits against the request rate, for the split at three
  bandwidths and for colocated as measured; each crosses 90% at its sustainable
  rate (4.6, 8.1, 12.5; colocated 9.5). Right, those rates over 9.5 are three
  points on B's line (0.48x, 0.85x, 1.32x).
- `figures/draft-predict-lines.png`: the lines alone for A, B and C, with the
  colocated level and the crossing (B 20 Gb/s, C 29 Gb/s; A levels off at
  0.86x).
- Claude's challenge to "legitimacy is established, so only the line": what
  Part 1 established is the link model, up to 10 Gb/s on a steady link. The
  line also rests on the calculator composing compute that was measured alone.
  That was what the dots showed (experiment 14: 24 real-chip runs, all on the
  predicted side). The dots are off the figure; the article keeps one sentence
  for them, and one for the gap at the plateau (real split on a fast on-node
  link 0.84x, 1.29x, 1.72x; the lines level off at 0.86x, 1.33x, 1.87x).
- First fresh audit of Part 2: lines figure simple, "met"; how the line is
  calculated and what the y axis is, both "nearly". Its points, and what was
  done:
  - The page never said the line is calculated in software. Done: "The line is
    calculated, not run: after step 1 no GPU is involved", and both figures say
    which side is calculated and which measured.
  - Workloads and "the same four GPUs" were used before being introduced. Done:
    a setup paragraph and a table (tokens, cache size, split, first-token limit,
    colocated rate) come first.
  - The y axis was defined before any number. Done: defined with B's numbers
    (8.1 / 9.5 = 0.85x at 17 Gb/s).
  - The replay's rules were missing. Done, in one note: Poisson arrivals, run
    length, one request at a time per prefill GPU, 64 decode slots, one shared
    link, latency near zero.
  - The point figure had its own dots-and-diamond clutter and panel numbers that
    did not match the steps. Done: one mark type, panels numbered 3 and 4, and
    26 Gb/s in place of 29 so it is not confused with C's crossing.
  - "Checked on real chips" did not say what was checked. Done: a section "What
    is checked, and what is not" (compute checked by 24 runs; flat part within
    9%; link checked up to 10 Gb/s, so the crossings are predictions; crossings
    move about 1.3 Gb/s between arrival sequences).
  - 0.48x in the figure against 0.49x in the text (one seed against the median).
    Done: the text now says "about half" and "about a quarter".
- Questions the auditor expects from a sceptic, for Andrew to have answers to:
  - The time-per-token limit is an average over a request, so a stall of a
    second after the first token can still pass. Is that acceptable?
  - The ratio has a calculated numerator and a measured denominator.
  - Why these limits and why 90%; do the crossings move if they change?
  - Is colocated tuned as carefully as the splits?
- Second fresh audit of the revised Part 2: lines figure "met"; the two
  explanation goals still "nearly". Its points, and what was done:
  - Where the bottom of the ratio comes from was one grey sentence. Done: the y
    axis section now says the top is calculated and the bottom measured, and
    gives Jan's colocated ladder for B (100% at 8.4, 98% at 9.3, 70% at 10
    req/s; passes 90% at 9.5, read between the last two runs).
  - The rule that makes bandwidth matter (first token comes from prefill, so the
    link's delay counts against the 26 ms) was buried. Done: it is in the
    definition of "within the limits".
  - The replay's rules were in a grey note. Done: they are in the numbered
    steps, with the numbers used (Poisson arrivals; 60 s or 180 s; latency
    50 us; 64 decode slots; rates narrowed to 0.25 req/s; five arrival
    sequences; 23 bandwidths).
  - Where the first-token limits come from. Done: three times a reference
    prefill time for the prompt length (`04-workload-split-flash2/slo.py`).
  - "On the rise the rate is close to what the link can carry" is true for B and
    false for C. Done: the article gives both. At 10 Gb/s the link carries 4.9
    caches/s and B sustains 4.6; it carries 4.3 for C and C sustains 2.5,
    because 64-token answers leave under a second for a cache to wait and cross.
  - "The link: checked up to 10 Gb/s" overstated Part 1. Done: "tested at 6 to
    9 Gb/s ... with 293 MB caches, at 80% and 90% busy: five of six runs follow
    it. Not tested above 10 Gb/s, or busier than 90%, and B's rise runs the link
    at about 94%."
  - 20 and 29 Gb/s were quoted as exact. Done: "about 20 Gb/s (19 to 21 across
    the five arrival sequences)" and "about 29 Gb/s (28 to 31)"; per seed the
    values are 18.9 to 21.4 and 28.3 to 30.6.
  - "12 bandwidths ... all 12 runs" read as 36 or 12. Done: "at 12 points on the
    lines (2 for A, 5 for B, 5 for C), each run twice".
  - In the point figure the derived 90% mark looked like a measured run. Done:
    rings for where a curve passes 90%, solid dots for real runs.
  - "Crossing" meant two things. Done: a cache crosses the link; a split breaks
    even at a bandwidth.
- Andrew, 2026-12-01, on the Part 2 figures (all made):
  - The prediction figure's y axis should be a clean mathematical expression fit
    for a research report. Now: goodput ratio `G_split / G_coloc`, ticks as
    plain numbers.
  - "Pays above" as text is too verbose: draw a dotted line where the curve
    reaches the colocated level and label it on the x axis. Now: a dotted drop
    and a bold 20 and 29 on the axis.
  - Unify the x-axis labels. Now: one "Link bandwidth (Gb/s)" under the three
    panels.
  - The how-the-line-is-made figure: less verbose, a legend for the colours, six
    points including colocated, "goodput" and the explanation of the sustainable
    rate on the y axis in line with Jan's experiments, RPS on the bottom. Now:
    five bandwidths (5, 10, 14, 17, 26 Gb/s) and colocated, each goodput ringed
    and listed in the legend; axes "Request rate (RPS)" and "SLO attainment".
- Third fresh review (figures for slides): y axis, break-even marks and unified
  x axis "met"; the how figure and the goodput wording "nearly". Done after it:
  the legend says which curves are calculated and gives each goodput (so
  8.1 / 9.5 = 0.85 can be read off the figure); one definition of goodput
  everywhere ("the highest request rate at which at least 90% of requests meet
  the SLO", with "the sustainable request rate" as its gloss); `A(lambda)` in
  place of `a(lambda)`, which clashed with `a_i` of Part 1; larger and darker
  figure text; the right-hand line of the how figure in grey so it is not read
  as the 17 Gb/s curve; "colocated" above its line in both figures; log minor
  ticks; "at 2 Gb/s and below" for C's zero stretch; bits and bytes written out
  (1.25 GB/s over 255 MB); a line on how coarse the measured `G_coloc` is.

## Part 3: the drafter split (started 2026-12-01)

Andrew asked for the same treatment for the SD and SSD drafter section.

### What the lines are (from cards 08, 09 and 11 and their tables)

- Measured once on four A100s with the drafter beside the verifier (Gabe's
  engine: two chips prefill the Qwen3-8B target, one holds the 0.6B drafter, one
  verifies; draft depth 5; one request at a time; the same ten synthetic
  requests per workload): decode time per output token with no drafting
  (13.2 ms), with SD (5.0, 6.9, 10.3 ms) and with SSD (3.1, 5.6, 10.4 ms), and
  each request's drafter calls (0.19, 0.27, 0.44 per output token for SD).
- SD line: each request's decode time plus its drafter calls times the round
  trip; median over the ten requests. So `t(R) = t_0 + c R`, and break-even at
  `R* = (t_greedy - t_0) / c`. SSD (speculative speculative decoding) is
  replayed round by round by `09-ssd-link/ssd.py`, because a forecast overlaps
  verification.
- From `09-ssd-link/results/predicted.csv`: break-even against no drafting, SD
  43.6, 23.8, 6.8 ms and SSD 30.2, 20.5, 6.6 ms; SSD falls below SD at 13.6 ms
  (A) and 12.5 ms (B); speedup beside the verifier 2.62 and 4.27 on A.
- Checks: 32 A100 runs with the delay injected per call are 1% faster to 6%
  slower than the lines; measured SD break-evens 41.1, 21.6, 6.3 ms. A real v6e
  drafter 33.2 ms away (SD): 12.0, 16.4 to 17.4, 25.2 ms per token against
  11.2, 15.7, 24.8.

### Drafts (in the article, as Part 3)

- `drafter_draft.py`. `figures/draft-drafter-point.png`: workload A, SD; decode
  time per token against round trip (intercept `t_0`, slope `c`, the no-drafting
  level, break-even marked on the axis), and the same as a speedup.
  `figures/draft-drafter-lines.png`: speedup `t_greedy / t_draft` against round
  trip for A, B and C, SD and SSD, break-evens dropped to the axis.
- Claude's choice, for Andrew to accept or change: the y axis is a speedup
  ratio, so that, as in Part 2, 1 is break-even and above 1 pays. The old figure
  plotted milliseconds per token.
- The article states two limits beside the prediction: this is the speed of one
  request at a time, not goodput; and the comparison is against no drafting,
  since a drafter beside the verifier is faster at every round trip.
- Fresh audit of Part 3: prediction figure "met"; how SD is calculated, the y
  axis, the how figure and consistency with Part 2 all "nearly"; how SSD is
  calculated "not met". Its points, and what was done:
  - `R = 2 alpha = 33 ms` contradicted Part 1's `alpha` of 47 ms. Done: `R` is
    defined as the round trip of a small message (33 ms by ping); Part 1's 47 ms
    is the fixed cost of starting a 293 MB transfer, and the article says so.
  - SSD was one dense sentence. Done: a formula row, `t_0 + c_s R + c_f max(0,
    R - delta)` (calls in series pay `R`; a forecast pays only what outlasts its
    verification, which is `09-ssd-link/ssd.py`'s rule), and SSD's measured
    inputs in the table: forecasts in 67, 34 and 10% of rounds; 1.08 + 0.67,
    1.05 + 0.34 and 1.09 + 0.10 calls per round in series and as forecasts;
    about nine forecasts in ten right; `delta` under 1 ms.
  - The table's rounded values gave break-evens of 43 and 23, not 44 and 24, and
    "tokens per round" did not match `c`. Done: three digits in the table
    (13.17, 5.02, 0.187 and so on), which give 43.6, 23.8 and 6.8; `c` is the
    slope of the plotted median line (straight to within 0.01%); the
    tokens-per-round numbers were dropped.
  - "Decode time per output token" was never defined. Done: time from the start
    of decoding to the last token over output tokens minus one; one request's
    TPOT with nothing else running.
  - No worked example. Done: SD on A at 33 ms, 5.02 + 0.187 x 33.2 = 11.2 ms and
    13.17 / 11.2 = 1.17.
  - The headline quoted the model where runs exist. Done: the text gives the
    injected-delay break-evens (41, 22, 6 ms) beside the lines' (44, 24, 7), and
    the measured 1.10 on the real link beside the line's 1.17.
  - "Colocated" and "split" meant other things in Part 2. Done: Part 3 says
    "beside the verifier" and "remote drafter".
  - When the drafter would ever be remote. Done, with Andrew's reason: when the
    chips cannot be put side by side.
  - Spread hidden behind medians. Done: per request the SD break-even runs 18 to
    51, 8 to 49 and -2 to 40 ms on A, B and C (card 08), and the requests are
    synthetic.
  - Figures: the ring at `t_0` removed (a ring means a goodput in Part 2); `c`
    and `t_0` defined in the subtitle; on C the SD line is drawn thin over a
    wide SSD line so both show.
- Questions the auditor expects, for Andrew: does any of this survive several
  requests at once; how does 13.2 ms per token sit against the 26 ms TPOT SLO;
  are 4.3x and the high acceptance on A artefacts of the synthetic prompts.
- The final Part 3 has not been through a second audit.

## Wording consistency (Andrew, 2026-12-01)

- Andrew: fix inconsistent wording. "Split" against "coloc" should be "disagg"
  against "coloc". Find the other inconsistencies and present them for his call.
- Done: every "split" in Part 2 is now "disaggregated" (prose) or "disagg"
  (subscripts and legend), against "colocated" and "coloc": `G_disagg / G_coloc`,
  the legend, both figure titles, the setup, the table header ("Disaggregated
  layout") and the checks. No "split" is left on the page.
- Found, not changed, awaiting Andrew's call (Claude's pick in brackets):
  1. What the lines are called: "modelled" (Part 1), "calculated" (method text
     and subtitles), "Predicted" (figure titles), "replay" (steps). [link is
     "modelled"; a line is "predicted"; drop "calculated"]
  2. "Pays" (headings, figure titles) against "breaks even" (text). ["breaks
     even at" for the point, "pays above / within" for the region]
  3. "Latency" has three values: alpha = 47 ms in Part 1's figure, 50 us in
     Part 2's replay, and the 33 ms round trip in Part 3. [call alpha the "fixed
     delay"; keep "latency" for the one-way 16.6 ms and R for the round trip]
  4. Hardware and role words: "worker" (Part 1), "GPU" (Part 2), "A100",
     "chip", "machine". ["worker" for the role, "A100" and "v6e" for the
     hardware, no "chip" or bare "GPU"]
  5. Part 3's baseline: "no drafting" in text and on the figures, `t_greedy` as
     the symbol, "greedy decoding" once. [one of them throughout]
  6. Where the drafter sits: "beside the verifier" against "remote"; Part 2 uses
     "colocated" for something else. ["local" against "remote"]
  7. Part 3's metric: "decode time per output token" (axis), "time per token"
     (text), "TPOT" (said to be the same; Part 2's term). [TPOT in words, t as
     the symbol]
  8. "SLO" against "limit(s)" in Part 2. [SLO throughout]
  9. Symbols that collide with workload letters: `A(lambda)` and workload A,
     `c` and workload C; `b` for bandwidth beside `beta` = 1 / bandwidth. [keep,
     or rename attainment]
  10. The same quantity quoted differently: the link at "9.3 Gb/s", "6 to
      9 Gb/s" and "up to about 10 Gb/s"; the cache "about 300 MB" and "293 MB";
      the round trip "33 ms" and "33.2". [one figure for each]
  11. Structure: Part 1 has no "Part 1" label, a statement as its heading where
      Parts 2 and 3 have questions, and section names of its own. [label it and
      align the section names]
  12. Voice: "we" in Part 1, passive in Parts 2 and 3. ["we"]
- Andrew's calls, 2026-12-01, all applied to the article and the figures:
  1. "Modelled" (his choice, not Claude's pick): the link, the lines and
     `G_disagg` are all "modelled"; figure titles begin "Modelled:"; no
     "calculated", "predicted" or "replay" is left. The result sections are
     headed "The result".
  2. Claude's pick: "breaks even at" for the point, "pays above / within" for
     the region.
  3. Keep the latency term: alpha stays "latency". Part 3 now reads "Part 1's
     latency of 47 ms is larger because a 293 MB cache also pays to start its
     transfer".
  4. "Worker" for the role, "A100" and "v6e" for the hardware; no "chip" or
     bare "GPU".
  5. "Greedy" throughout Part 3, on the figures too.
  6. "Local drafter" against "remote drafter".
  7. "TPOT" in words, `t` as the symbol; the y axis is "TPOT speedup".
  8. "SLO" throughout Part 2. ("Limit" remains only for the 5% steadiness limit
     of Part 1, which is not an SLO.)
  9. Keep `A(lambda)`, `c` and `b`.
  10. The link "delivers up to about 10 Gb/s", and the six test runs ran "at
      5.9 to 9.3 Gb/s"; the cache is 293 MB; the round trip is 33 ms.
  11. Part 1 is labelled, headed with a question ("What does a link do to a KV
      cache?"), and its sections are "The model", "The model, drawn" and "What
      is checked, and what is not", as in Parts 2 and 3.
  12. "We" throughout.

## Part 4: conclusion (started 2026-12-01)

- Andrew: one last suggestion and audit pass. A concluding page is needed that
  summarises the latency and bandwidth findings for PD disagg and SD/SSD on the
  latency against bandwidth diagram. The old one (`figures/map-simple.png`) has
  the readability problems already pruned elsewhere; do the same, and let a
  fresh agent scan it.
- Draft: `map_draft.py`, `figures/draft-map.png`. One panel per workload, link
  bandwidth (log, 0.3 to 100 Gb/s) against round trip (0 to 60 ms), with only:
  the vertical line where PD disagg breaks even (B 20, C 29 Gb/s; none on A),
  the horizontal lines where a remote SD and SSD drafter break even (44 and 30,
  24 and 20, 7 and 7 ms), and our link (10 Gb/s, 33 ms). No run markers and no
  shading; the legend says which side of each line pays; break-evens are bold
  on the axes, as in Parts 2 and 3.
- Text: why the two differ, from the link model (a cache is hundreds of MB once
  per request, so `beta n` and `W`; a drafter call is about 100 bytes many times
  with nothing queued, so the round trip), and one table: what each needs, where
  it breaks even, how little the other link property matters (100 ms of latency
  moves the PD break-even under 4%; 0.1 to 100 Gb/s moves the SD break-even
  under 0.1 ms, card 08), what happens on our link, what "pays" means for each,
  and what was checked.
- Claude's caution, on the page: the two columns use different yardsticks
  (goodput ratio under load; TPOT speedup of one request), so the map shows
  where each breaks even, not which is better.
- Final fresh scan (Part 4 and the whole page). Part 4: summary on one plane
  "nearly", simple figure "nearly", every statement traceable "not met, though
  close". Applied:
  - Figure: "PD disagg never pays" written in panel A (a missing line read as
    "no requirement"); units on the break-even labels (the two "20"s on B are
    now "20 ms" and 20 Gb/s); the dot labelled "our link" once and given its
    values in the legend; y ticks at 0, 20, 40, 60; the legend says "pays above
    this bandwidth" and "pays within this round trip", as Parts 2 and 3 do.
  - Statements that did not trace back: "hundreds of megabytes" is now "85 to
    293 MB"; the drafter message size is "we assume about 100 bytes"; the claim
    that bandwidth moves the SD break-even by under 0.1 ms now first appears in
    Part 3, flagged as modelled with the assumed size; "about 20 Gb/s (19 to
    21)" and "about 29 Gb/s (28 to 31)" keep their ranges; "PD disagg" and
    "SD/SSD disagg" are defined in Parts 2 and 3; the "24 runs" appear in Part 2;
    "within 10%" (a rate bracket) is no longer set beside "within 6%" (an error)
    as if the same kind of number; the real-bytes row separates "inside one
    machine" from "across machines"; A's 0.86 of coloc is given for our link.
  - Part 3's spread is carried into Part 4: "SD pays on A only, for the median
    request", with the per-request ranges; "SSD pays on none (modelled)".
  - Whole page: Part 1 now says what our link is (between the A100 machine and
    a v6e TPU machine, up to about 10 Gb/s, 33 ms round trip), answers its title
    in a sentence, and gives alpha as 31 to 47 ms in its text; TPOT has one
    definition; the worked example uses 33.2 ms so that 13.17 / 11.23 = 1.17;
    "checked" throughout (no "tested"); "A(lambda) >= 90%" in formula and
    figure; the how-figure's line is blue again, as in the result figure;
    break-even dots added to the Part 3 result figure; "How one point of a line
    is made" in both parts; remaining passives turned to "we"; "v6e" and Jan's
    experiments introduced where first used.
  - Added to Part 4, Claude's wording, for Andrew to accept or strike: the PD
    break-evens are extrapolated to two to three times the fastest link checked
    and to a busier link, and since the real link was slower than the model more
    often than faster, 20 and 29 Gb/s are more likely too low than too high;
    the two kinds are not modelled on one link together (a drafter call would
    queue behind caches); and "on our link, one case pays: a remote SD drafter
    on A, by about 10%".
- Not changed, for Andrew's call: the browser title "Link Model Figures"; SSD's
  line cannot be recomputed from the Part 3 table (the article now says so).
- Questions the scan expects from a sceptic, not answered on the page: how far
  the PD break-evens move with real link variability; whether a 20 to 100 Gb/s
  link is still one serial pipe with the same latency; whether charging the
  link's delay to TPOT is the right SLO accounting for C; the drafter result
  under load, in goodput; when a local drafter is not possible.
- The page after these corrections has not been scanned again.
- Andrew, 2026-12-01: the Part 4 legend is too verbose; make clear what the
  lines mean, and give the black point as a coordinate. Done: "PD disagg
  break-even", "SD break-even", "SSD break-even", "our link (10 Gb/s, 33 ms)".
  Which side of a line pays is now one sentence in the figure's subtitle.
- Andrew, 2026-12-01: the next step is drafting Google Slides decks, so each
  diagram also needs a copy without its title and annotation text. Done:
  `figsave.py` saves every figure twice. The `-plot.png` copy has no figure
  title or subtitle, no explanatory panel headings and no notes; axis labels,
  legends, workload panel titles and the labels of marks stay.

## Figures, for the slides

All in `figures/`. Each has a full copy and a plot-only copy (`-plot.png`). The
published article, whose source is `page.html`, uses the full copies in Parts 1
to 4 and shows the plot-only copies, with their file names, in an appendix
(Andrew, 2026-12-01: they should all be on the published site, since the slides
will be made from them). All fourteen files are published with the page under
the same `figures/` paths.

| Part | Full copy | Plot only | Shows | Script |
|---|---|---|---|---|
| 1 | `draft-link-rules.png` | `draft-link-rules-plot.png` | the link model on twelve real caches: sent, wait, cross, latency, received | `pipe_draft.py` |
| 1 | `draft-link-test.png` | `draft-link-test-plot.png` | measured against modelled delay, 1,500 caches of five real runs | `pipe_draft.py` |
| 2 | `draft-predict-point.png` | `draft-predict-point-plot.png` | how one point of the PD disagg line is made: goodput at five bandwidths and colocated, workload B | `predict_draft.py` |
| 2 | `draft-predict-lines.png` | `draft-predict-lines-plot.png` | goodput ratio `G_disagg / G_coloc` against link bandwidth, A, B, C | `predict_draft.py` |
| 3 | `draft-drafter-point.png` | `draft-drafter-point-plot.png` | how the SD line is made: TPOT and TPOT speedup against round trip, workload A | `drafter_draft.py` |
| 3 | `draft-drafter-lines.png` | `draft-drafter-lines-plot.png` | TPOT speedup over greedy against round trip, SD and SSD, A, B, C | `drafter_draft.py` |
| 4 | `draft-map.png` | `draft-map-plot.png` | the break-evens on link bandwidth against round trip, with our link | `map_draft.py` |

To redraw: `~/andrew/plot-venv/bin/python experiments/link-story/<script>`.
`predict_draft.py --compute` (under `gpu_env.sh`, CPU only) rewrites
`results/predict_curves.csv` first.

- Andrew, 2026-12-01: make the graphs look more like scientific publishing by
  adding vertical and horizontal guides too. Done on all seven figures: major
  guides on both axes; faint minor guides on the log bandwidth axes; on the
  round-trip axes of Part 3 a guide every 10 ms, with labels kept at 0, 60 and
  the break-evens. No other styling was changed.

### Still open

- Which instrument does he mean by "the simulator", and should the page name the
  calculator and the live simulator separately?
- Is the A100-on-both-sides design a deliberate control, and should the page say
  so? (Asked 2026-12-01, not yet answered.)
