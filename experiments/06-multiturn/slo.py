"""SLOs, copied from experiment 4: TTFT is 3x the staff HF prefill quadratic at the whole history's length.
TPOT is the fixed 26 ms rule (2 x the flash2 batch-1 step) instead of the staff 97.2 ms."""

import numpy as np

from constants import TRACES, TTFT_MULT

TPOT_SLO = 0.026
COEF = (1.61038190e-02, 6.83145436e-05, 4.55237540e-09)


def _fit():
    xs = [t["prompt_len"] for t in TRACES.values()]
    ys = [t["p50_prefill_s"] for t in TRACES.values()]
    c2, c1, c0 = np.polyfit(xs, ys, 2)
    return c0, c1, c2


_c = _fit()
assert np.allclose(_c, COEF, rtol=1e-6), (_c, COEF)


def p50_hf(isl):
    c0, c1, c2 = COEF
    return c0 + c1 * isl + c2 * isl * isl


def slos(isl):
    return {"ttft_slo_s": TTFT_MULT * p50_hf(isl), "tpot_slo_s": TPOT_SLO}


if __name__ == "__main__":
    for L in (1024, 1536, 1792, 2000):
        print(L, round(slos(L)["ttft_slo_s"] * 1e3, 1))
