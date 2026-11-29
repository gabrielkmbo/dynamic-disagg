"""Experiment 13: read the pilot's rows against the pipe model. Prints the card's tables.

    python3 experiments/13-link-pilot/score.py [results directory]

Writes summary.csv (one row per run and replayed load) and replay.csv (one row per
replayed transfer: measured and modelled handoff delay) beside the rows. Where a run
has a burst stage, the pipe model is given the rate that stage sustained back to back;
otherwise the rate fitted from the lone transfers.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

ONE_WAY_MS = 16.3   # half of the 32.5 ms ping round trip


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    by = {}
    for r in rows:
        by.setdefault(r["stage"], []).append(r)
    return by


def seconds(r):
    return r["done_t"] - r["start_t"]


def fit(rows):
    """Least squares of transfer time on bytes: (seconds per byte, intercept)."""
    xs, ys = [r["bytes"] for r in rows], [seconds(r) for r in rows]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my / mx, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, my - slope * mx


def gbps(per_byte):
    return 8e-9 / per_byte


def pct(values, q):
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (pos - lo)


def pipe(arrivals, nbytes, per_byte, latency):
    """Handoff delays under sim/link.py's Pipe: first come first served, latency outside the pipe."""
    done, delays = 0.0, []
    for a in arrivals:
        done = max(a + latency, done) + nbytes * per_byte
        delays.append(done - a)
    return delays


def needed(arrivals, nbytes, per_byte, latency, target, stat):
    """The bandwidth at which the pipe model's `stat` of delay equals the measured one."""
    lo, hi = 0.2, 5.0   # multiples of per_byte
    for _ in range(60):
        mid = (lo + hi) / 2
        if stat(pipe(arrivals, nbytes, per_byte * mid, latency)) < target:
            lo = mid
        else:
            hi = mid
    return gbps(per_byte * (lo + hi) / 2)


def score(path):
    by = load(path)
    lone = by.get("lone1", []) + by.get("lone2", [])
    per_byte, latency = fit(lone)
    out = dict(run=path.stem, streams=by["config"][0]["streams"], lone_transfers=len(lone),
               gbps=gbps(per_byte), latency_ms=latency * 1e3)
    sizes = sorted({r["size"] for r in lone})
    med = {s: statistics.median(seconds(r) for r in lone if r["size"] == s) for s in sizes}
    for s in sizes:
        ts = [seconds(r) for r in lone if r["size"] == s]
        out[f"{s}_ms"] = med[s] * 1e3
        out[f"{s}_cv_pct"] = 100 * statistics.pstdev(ts) / statistics.mean(ts)
    if len(sizes) == 3:
        (a, b, c) = [(next(r["bytes"] for r in lone if r["size"] == s), med[s]) for s in "ABC"]
        slope = (c[1] - b[1]) / (c[0] - b[0])
        out["A_off_BC_line_pct"] = 100 * (a[1] / (b[1] + slope * (a[0] - b[0])) - 1)
        out["gbps_pass1"], out["gbps_pass2"] = (gbps(fit(by[k])[0]) for k in ("lone1", "lone2"))
        for size, (nbytes, t) in zip("ABC", (a, b, c)):   # against the line through all three sizes
            out[f"{size}_off_fit_pct"] = 100 * (t / (latency + per_byte * nbytes) - 1)
    else:   # one size: the rate of a whole transfer, latency included
        s = sizes[0]
        out["gbps"], out["latency_ms"] = lone[0]["bytes"] * 8e-9 / med[s], float("nan")
    out["ack_minus_done_ms"] = statistics.median(1e3 * (r["ack_t"] - r["done_t"]) for r in lone)
    # A stream that keeps up carries 1 / streams of a transfer; the slowest one's share of that.
    out["slowest_stream_share"] = statistics.median(
        min(r["stream_bytes"]) * out["streams"] / r["bytes"] for r in lone)
    if by.get("idle"):
        out["idle_over_warm"] = statistics.median(seconds(r) for r in by["idle"]) / med[by["idle"][0]["size"]]

    stages = ("warm", "lone1", "idle", "burst", "replay", "lone2")
    ordered = [r for k in stages for r in by.get(k, [])]
    last = 0
    for k in stages:
        if by.get(k):
            out[f"retrans_{k}"] = by[k][-1]["retrans"] - last
            last = by[k][-1]["retrans"]
    recv, nic = by["receiver"][0], by["nic"][0]
    out["bad_chunks"], out["unfinished"] = recv["bad_chunks"], recv["unfinished"]
    out["chunks_ok"] = recv["chunks"] == sum(-(-r["bytes"] // by["config"][0]["chunk"]) for r in ordered)
    out["nic_over_payload"] = nic["rx_bytes"] / recv["payload_bytes"]
    out["receiver_load"] = recv["load"]

    load_per_byte = per_byte
    if by.get("burst"):   # deliveries back to back are one transfer apart: the rate under load
        burst = by["burst"]
        load_per_byte = statistics.median(y["done_t"] - x["done_t"] for x, y in zip(burst[1:], burst[2:])) / burst[0]["bytes"]
        out["gbps_sustained"] = gbps(load_per_byte)

    loads = {}
    for r in by.get("replay", []):
        loads.setdefault(r.get("rho"), []).append(r)
    scored, replay = [], []
    for rho, rows in loads.items():
        t0, nbytes = rows[0]["arrival_t"], rows[0]["bytes"]
        arrivals = [r["arrival_t"] - t0 for r in rows]
        measured = [r["done_t"] - r["arrival_t"] for r in rows]
        model = pipe(arrivals, nbytes, load_per_byte, latency)
        p90 = lambda v: pct(v, 0.9)
        rate = next(f["rate"] for f in by["fit"] if f.get("rho") == rho)
        one = dict(
            out, gbps_model=gbps(load_per_byte),
            rho=rate * nbytes * load_per_byte,
            rho_realised=(len(rows) - 1) / arrivals[-1] * nbytes * load_per_byte,
            delay_p50_ms=pct(measured, 0.5) * 1e3, model_p50_ms=pct(model, 0.5) * 1e3,
            delay_p90_ms=p90(measured) * 1e3, model_p90_ms=p90(model) * 1e3,
            delay_mean_ms=statistics.mean(measured) * 1e3, model_mean_ms=statistics.mean(model) * 1e3,
            gbps_needed_p90=needed(arrivals, nbytes, load_per_byte, latency, p90(measured), p90),
            gbps_needed_mean=needed(arrivals, nbytes, load_per_byte, latency, statistics.mean(measured),
                                    statistics.mean),
            queued_share=statistics.mean(r["start_t"] - r["arrival_t"] > 0.002 for r in rows),
            model_queued_share=statistics.mean(d > latency + nbytes * load_per_byte + 0.002 for d in model),
        )
        gaps = [b["done_t"] - a["done_t"] for a, b in zip(rows, rows[1:]) if b["start_t"] - b["arrival_t"] > 0.002]
        if gaps:
            one["gbps_back_to_back"] = nbytes * 8e-9 / statistics.median(gaps)
        one["needed_over_lone_p90"] = one["gbps_needed_p90"] / one["gbps"]
        one["needed_over_model_p90"] = one["gbps_needed_p90"] / one["gbps_model"]
        scored.append(one)
        replay += [dict(run=path.stem, streams=out["streams"], rho=round(one["rho"], 3), i=i, arrival_s=a,
                        measured_s=m, model_s=q) for i, (a, m, q) in enumerate(zip(arrivals, measured, model))]
    return scored or [out], replay


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results")
    runs = sorted(folder.glob("*.jsonl"), key=lambda p: (p.stem.startswith("cross"), int(p.stem.rsplit("-", 1)[1])))
    results = [score(p) for p in runs]
    scored = [(s, rs) for ss, rs in results for s in ss]
    keys = list(dict.fromkeys(k for s, _ in scored for k in s))
    with open(folder / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in s.items()} for s, _ in scored)
    replay = [r for _, rs in results for r in rs]
    if replay:
        with open(folder / "replay.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(replay[0]))
            w.writeheader()
            w.writerows({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()} for r in replay)
    for k in keys:
        cells = [s.get(k, "") for s, _ in scored]
        print(f"{k:22s}" + "".join(f"{(f'{c:.4g}' if isinstance(c, float) else str(c)):>14s}" for c in cells))
    print(f"\none-way latency from ping: {ONE_WAY_MS} ms (ack_minus_done_ms should equal it on the cross runs)")


if __name__ == "__main__":
    main()
