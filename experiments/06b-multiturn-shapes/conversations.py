"""Multi-turn workload: conversation shape, arrivals, think times, and what each policy prefills.

Pure Python, deterministic (workload-experiments.md, "Experiment 6" and "Experiment 6b"):
- a shape is (first prompt, user message, output per turn) over 4 turns; each process calls set_shape() with the
  plan's shape before using any length below;
- conversations arrive as a Poisson process (seed 1234, the workloads.md code), n = ceil(duration * rate);
- a turn arrives an exponential think time (mean 3 s, separate RNG seeded 1235) after the previous one ends.

Prompt content is random token ids; generated tokens are not fed back (only lengths and KV shapes matter).
"""

import functools
import math
import random

# name: (FIRST, USER, OUT). mtA/mtB/mtC hold exactly one request of workload A/B/C (final context 2048);
# orig is experiment 6's shape.
SHAPES = {"mtA": (384, 64, 368), "mtB": (1536, 64, 80), "mtC": (1792, 64, 16), "orig": (640, 128, 192)}
TURNS = 4
VOCAB = 151936
POLICIES = ("R", "BF", "PK")
SHAPE = None
FIRST = USER = OUT = None


def set_shape(name):
    global SHAPE, FIRST, USER, OUT
    if name != SHAPE:
        SHAPE, (FIRST, USER, OUT) = name, SHAPES[name]
        _ids.cache_clear()


def prompt_len(turn):
    """Whole history at this turn: FIRST + turn * (OUT + USER)."""
    return FIRST + turn * (OUT + USER)


def cached_len(policy, turn):
    """KV a store hit finds at this turn.

    BF holds what decode wrote: the previous prompt plus OUT - 1 outputs, because the last generated token's KV is
    never written by decode (so it is prefilled again with the new message). PK holds P's own copy of the
    previous prompt."""
    if policy == "R" or turn == 0:
        return 0
    return prompt_len(turn - 1) + (OUT - 1 if policy == "BF" else 0)


def prefill_len(policy, turn, hit=True):
    """Tokens actually prefilled: the whole history on a miss, else USER + 1 (BF) or OUT + USER (PK) from turn 2 on."""
    return prompt_len(turn) - (cached_len(policy, turn) if hit else 0)


def rid(conv, turn):
    """Request id of one turn; conv = rid // TURNS, turn = rid % TURNS."""
    return conv * TURNS + turn


def arrivals(rate, duration=240.0, seed=1234):
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(math.ceil(duration * rate)):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def conversations(rate, duration=240.0, think_mean=3.0):
    """[{conv, arrival_s, think_s}]: think_s[t - 1] is the pause before turn t, drawn in (conversation, turn)
    order from its own RNG so the think times do not depend on the rate's arrival draws."""
    rng = random.Random(1235)
    return [dict(conv=c, arrival_s=a, think_s=[rng.expovariate(1 / think_mean) for _ in range(TURNS - 1)])
            for c, a in enumerate(arrivals(rate, duration))]


@functools.lru_cache(maxsize=512)
def _ids(conv):
    rng = random.Random(1_000_000 + conv)
    return tuple(rng.randrange(10, VOCAB - 10) for _ in range(prompt_len(TURNS - 1) + OUT))


def tokens(conv, start, end):
    """Token ids for history positions [start, end) of one conversation (the same ids on every rank)."""
    return list(_ids(conv)[start:end])


if __name__ == "__main__":
    for s in SHAPES:
        set_shape(s)
        for p in POLICIES:
            print(s, p, [prompt_len(t) for t in range(TURNS)], [prefill_len(p, t) for t in range(TURNS)],
                  "final", prompt_len(TURNS - 1) + OUT)
