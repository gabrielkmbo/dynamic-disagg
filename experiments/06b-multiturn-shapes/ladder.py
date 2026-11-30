"""The 6b rate ladder for one series (workload-experiments.md, "Experiment 6b", Ladder).

1. Start at 1.0 x center, step 0.2 x center: up while runs pass; if 1.0 fails, down to 0.4 x center.
2. Once bracketed (last pass P, first fail F), bisect twice: (P + F) / 2, then the midpoint of the half holding the
   crossing.
3. Rates are rounded to 2 significant figures; a rate that rounding makes repeat is skipped.

walk() is stateless: it replays the ladder over the results so far and returns the next rate to run. A resumed
launch therefore needs only the finished runs on disk. `given` = (P, F) starts at the bisection (shape orig, from
experiment 6's brackets). Pass = at least 90% of scored turns meet both SLOs (early-stopped runs fail).
"""

UP_MAX, DOWN_MIN, STEP, BISECTIONS = 2.0, 0.4, 0.2, 2


def sig2(x):
    return float(f"{x:.2g}")


def walk(center, att, given=None, bisections=BISECTIONS):
    """(next rate or None when done, last pass P or None, first fail F or None) from att = {rate: attainment %}.
    bisections=0 stops once bracketed (the coarse pass); a later call with 2 resumes from the same results."""
    ok = lambda r: att[r] >= 90  # noqa: E731
    if given:
        P, F = given
    else:
        P = F = None
        r = sig2(center)
        if r not in att:
            return r, None, None
        up = ok(r)
        P, F = (r, None) if up else (None, r)
        k = 1
        while (P is None) if not up else (F is None):
            f = 1.0 + (STEP * k if up else -STEP * k)
            if (up and f > UP_MAX + 1e-9) or (not up and f < DOWN_MIN - 1e-9):
                return None, P, F   # unbracketed: passes at UP_MAX x center, or fails down to DOWN_MIN x center
            r = sig2(f * center)
            k += 1
            if r in (P, F):
                continue
            if r not in att:
                return r, P, F
            if ok(r):
                P = r
            else:
                F = r
    for _ in range(bisections):
        m = sig2((P + F) / 2)
        if m in (P, F):
            continue
        if m not in att:
            return m, P, F
        P, F = (m, F) if ok(m) else (P, m)
    return None, P, F


def crossing(att, P, F):
    """Rate where attainment crosses 90%, linear between the bracketing rates (None if unbracketed)."""
    if P is None or F is None:
        return None
    a, b = att[P], att[F]
    return P + (F - P) * (a - 90) / (a - b) if a != b else P


if __name__ == "__main__":
    def sim(center, true_rate, given=None, known=None):
        att = dict(known or {})
        while True:
            r, P, F = walk(center, att, given)
            if r is None:
                return att, P, F
            att[r] = 100.0 if r <= true_rate else 50.0
    for center, true, given in ((5.0, 6.3, None), (5.0, 3.1, None), (5.0, 1.0, None), (5.0, 20.0, None),
                                (3.9, 4.4, (3.9, 5.2))):
        known = {3.9: 95.7, 5.2: 6.0} if given else None
        att, P, F = sim(center, true, given, known)
        print(f"center {center} true {true}: runs {sorted(set(att) - set(known or {}))} -> P {P} F {F}")
