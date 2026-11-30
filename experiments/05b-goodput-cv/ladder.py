"""The 5b rate ladder for one series (workload-experiments.md, "Experiment 5b", Ladder per series).

Modelled on experiments/06b-multiturn-shapes/ladder.py:
1. Start at the center, step 0.15 x center: up while rates pass, down while they fail, within 0.4x-1.6x center.
2. Once bracketed (last pass P, first fail F), bisect once: resolution 0.075 x center.
3. Rates are rounded to 2 significant figures; a rate that rounding makes repeat is skipped.

walk() is stateless: it replays the ladder over `passed` = {rate: bool} and returns the next rate to run, so a resumed
launch needs only the finished runs on disk. A series still unbracketed at a limit is reported as a bound.
"""

UP_MAX, DOWN_MIN, STEP, BISECTIONS = 1.6, 0.4, 0.15, 1


def sig2(x):
    return float(f"{x:.2g}")


def walk(center, passed):
    """(next rate or None when done, last pass P or None, first fail F or None)."""
    r = sig2(center)
    if r not in passed:
        return r, None, None
    up = passed[r]
    P, F = (r, None) if up else (None, r)
    k = 1
    while (F is None) if up else (P is None):
        f = 1.0 + (STEP * k if up else -STEP * k)
        if (up and f > UP_MAX + 1e-9) or (not up and f < DOWN_MIN - 1e-9):
            return None, P, F
        r = sig2(f * center)
        k += 1
        if r in (P, F):
            continue
        if r not in passed:
            return r, P, F
        P, F = (r, F) if passed[r] else (P, r)
    for _ in range(BISECTIONS):
        m = sig2((P + F) / 2)
        if m in (P, F):
            continue
        if m not in passed:
            return m, P, F
        P, F = (m, F) if passed[m] else (P, m)
    return None, P, F


if __name__ == "__main__":
    for center, true in ((9.5, 11.0), (9.5, 7.0), (4.0, 2.0), (4.0, 99.0), (12.0, 12.5)):
        passed = {}
        while (r := walk(center, passed)[0]) is not None:
            passed[r] = r <= true
        print(f"center {center} true {true}: runs {list(passed)} -> {walk(center, passed)[1:]}")
