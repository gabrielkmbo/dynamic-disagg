"""Workload B arrival schedules for experiment 5b, generated on demand: one per (CV, seed, rate), n = 1000.

Exactly experiment 5's make_traces.py, per seed: gaps are gamma(k = 1/CV^2, scale = CV^2/rate) from
numpy default_rng(seed), or random.Random(seed).expovariate at CV 1; the schedule is then scaled so the last arrival is
at exactly n/rate. The same seeds serve both layouts and every rate, so comparisons are paired.

    python experiments/05b-goodput-cv/make_traces.py      # print n, factor, realized CV and hash for the seeds
"""

import hashlib
import json
import random

import numpy as np

ISL, OSL, N = 1728, 320, 1000
SEEDS = (1234, 2345)


def arrival_hash(arrivals):
    """sha256 of the arrival schedule as JSON (as in experiment 5)."""
    return hashlib.sha256(json.dumps(list(arrivals)).encode()).hexdigest()


def gap_cv(arrivals):
    gaps = np.diff([0.0, *arrivals])
    return float(gaps.std() / gaps.mean())


def schedule(rate, cv, seed, n=N):
    if cv == 1:
        rng, t, out = random.Random(seed), 0.0, []
        for _ in range(n):
            t += rng.expovariate(rate)
            out.append(t)
    else:
        out = list(np.cumsum(np.random.default_rng(seed).gamma(1 / cv ** 2, cv ** 2 / rate, n)))
    factor = (n / rate) / out[-1]
    return [float(t * factor) for t in out], factor


def trace(rate, cv, seed, n=N):
    """(rows, info): rows {rid, prompt_len, output_len, arrival_s}; info has the hash, factor and realized gap CV."""
    arr, factor = schedule(rate, cv, seed, n)
    rows = [dict(rid=i, prompt_len=ISL, output_len=OSL, arrival_s=t) for i, t in enumerate(arr)]
    return rows, dict(arrival_sha256=arrival_hash(arr), norm_factor=factor, realized_gap_cv=gap_cv(arr),
                      realized_rate=n / arr[-1], n=n, seed=seed, cv=cv, rate=rate)


if __name__ == "__main__":
    for cv in (1, 2, 4):
        for seed in SEEDS:
            _, info = trace(8.0, cv, seed)
            print(f"cv {cv} seed {seed}: factor {info['norm_factor']:.4f} realized CV {info['realized_gap_cv']:.3f} "
                  f"hash {info['arrival_sha256'][:12]}")
