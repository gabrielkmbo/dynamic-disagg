"""Write the 15 burstiness traces (workload A/B/C x CV) and arrivals.json.

Gaps are gamma(k = 1/CV^2, scale = CV^2/rate) from numpy default_rng(1234); CV 1 uses the
workloads.md random.Random(1234).expovariate code instead. Every schedule is then scaled so the
last arrival is at exactly n/rate, which keeps the gap CV and gives every CV the same offered rate.
"""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 1234
CVS = [0.5, 1, 2, 4, 8]
WORKLOADS = {  # name: (isl, osl, rate, duration_s)
    "A": (576, 1472, 5.0, 400),
    "B": (1728, 320, 8.5, 240),
    "C": (1984, 64, 11.5, 180),
}


def arrival_hash(arrivals):
    """sha256 of the arrival schedule as JSON; run.py recomputes it from the trace."""
    return hashlib.sha256(json.dumps(list(arrivals)).encode()).hexdigest()


def gap_cv(arrivals):
    gaps = np.diff([0.0, *arrivals])
    return float(gaps.std() / gaps.mean())


def schedule(rate, n, cv):
    if cv == 1:
        rng, t, out = random.Random(SEED), 0.0, []
        for _ in range(n):
            t += rng.expovariate(rate)
            out.append(t)
    else:
        k = 1 / cv ** 2
        out = list(np.cumsum(np.random.default_rng(SEED).gamma(k, cv ** 2 / rate, n)))
    factor = (n / rate) / out[-1]
    return [float(t * factor) for t in out], factor


def main():
    info = {}
    for name, (isl, osl, rate, dur) in WORKLOADS.items():
        n = math.ceil(rate * dur)
        for cv in CVS:
            arr, factor = schedule(rate, n, cv)
            path = HERE / "traces" / f"{name}_cv{cv:g}.jsonl"
            path.parent.mkdir(exist_ok=True)
            path.write_text("".join(json.dumps(dict(rid=i, prompt_len=isl, output_len=osl, arrival_s=t)) + "\n"
                                    for i, t in enumerate(arr)))
            real = gap_cv(arr)
            info[path.stem] = dict(workload=name, cv=cv, isl=isl, osl=osl, rate=rate, duration_s=dur, n=n,
                                   norm_factor=factor, realized_gap_cv=real, realized_rate=n / arr[-1],
                                   arrival_sha256=arrival_hash(arr))
            flag = "" if cv > 4 or abs(real / cv - 1) <= 0.10 else "  ** outside 10% **"
            print(f"{path.stem:8s} n={n} factor={factor:.4f} realized CV={real:.3f}{flag}")
    (HERE / "arrivals.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
