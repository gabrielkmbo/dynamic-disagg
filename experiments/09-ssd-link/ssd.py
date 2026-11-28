"""SSD against SD with the drafter behind a link: the model's prediction, and the scoring of GPU runs.

Compute times are Gabe's measured colocated four-A100 runs. Every call to the drafter
pays one round trip. In SSD the forecast runs beside verification, so only the part of
it that outlasts verification delays the round; propose and resolve are in series.
CPU only; see CARD.md.

    PYTHONPATH=. python experiments/09-ssd-link/ssd.py                       # predictions
    PYTHONPATH=. python experiments/09-ssd-link/ssd.py --score ~/andrew/link-map-gpu/ssd
"""

import argparse
import csv
import json
import statistics
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08-link-map"))
from drafter import ARCHIVE, WORKLOADS  # noqa: E402

# Round trips in ms. A: either side of where SSD should stop beating SD (12) and of SSD's
# break-even against greedy (28). B: the same, less sharply. C: SSD rarely forecasts.
POINTS = {"C": [0, 4, 10], "B": [0, 8, 25], "A": [0, 6, 20, 33.2]}
GRID = [0, 1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 33.2, 40, 50, 60]
median = statistics.median


def archived(workload, engine, mode):
    with zipfile.ZipFile(ARCHIVE) as z:
        lines = z.read(f"lt-serving/{workload}/{engine}-raw.jsonl").decode().splitlines()
    return sorted((r for r in map(json.loads, lines) if r["mode"] == mode), key=lambda r: r["rid"])


def measured(path):
    rows = sorted(map(json.loads, Path(path).read_text().splitlines()), key=lambda r: r["rid"])
    assert len(rows) == 10 and all(r["matches_reference"] for r in rows), path
    return rows


def parts(rows):
    """Per request: decode time, tokens, drafter calls in series, and for each forecast how
    long it outlasted its verification (negative when it finished first)."""
    out = []
    for r in rows:
        drafter = r["role_chip_ids"][2]
        events = sorted(r["stage_events"], key=lambda e: e["submitted_ms"])
        verifies = [e for e in events if e["op"] == "verify"]
        calls = [e for e in events if e["slot"] == drafter and not e.get("skipped")] if r["mode"] != "ar" else []
        overhang = []
        for e in calls:
            if e["op"] == "forecast":
                beside = max((v for v in verifies if v["submitted_ms"] <= e["submitted_ms"]),
                             key=lambda v: v["submitted_ms"])
                overhang.append(e["end_ms"] - beside["end_ms"])
        out.append(dict(decode=r["last_ms"] - r["decode_start_ms"], tokens=r["osl"] - 1,
                        series=sum(e["op"] != "forecast" for e in calls), overhang=overhang,
                        rounds=len(verifies), hits=r.get("hits", 0)))
    return out


def ms_per_token(reqs, round_trip=0.0, base=0.0):
    """Median decode ms per token if every drafter call took `round_trip` longer than at `base`."""
    def decode(p):
        beside = sum(max(0.0, o - base + round_trip) - max(0.0, o) for o in p["overhang"])
        return p["decode"] + (round_trip - base) * p["series"] + beside
    return median(decode(p) / p["tokens"] for p in reqs)


def crossing(curve_a, curve_b):
    """First round trip at which a(rt) stops being below b(rt), on a fine grid; None if never."""
    previous = None
    for i in range(0, 1001):
        rt = i / 10
        gap = curve_a(rt) - curve_b(rt)
        if gap >= 0:
            return None if previous is None else rt
        previous = gap
    return None


def predict():
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results/predicted.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["workload", "round_trip_ms", "greedy_ms_per_token", "sd_ms_per_token", "ssd_ms_per_token"])
        for w in WORKLOADS:
            greedy = ms_per_token(parts(archived(w, "sequential", "ar")))
            sd, ssd = parts(archived(w, "selected", "sd")), parts(archived(w, "selected", "ssd"))
            for rt in GRID:
                out.writerow([w, rt, f"{greedy:.3f}", f"{ms_per_token(sd, rt):.3f}", f"{ms_per_token(ssd, rt):.3f}"])
            rounds, series = sum(p["rounds"] for p in ssd), sum(p["series"] for p in ssd)
            forecasts, hits = sum(len(p["overhang"]) for p in ssd), sum(p["hits"] for p in ssd)
            print(f"{w}: SSD forecasts in {100 * forecasts / rounds:.0f}% of rounds ({100 * hits / max(forecasts, 1):.0f}% "
                  f"right); drafter calls per round: SD {sum(p['series'] for p in sd) / sum(p['rounds'] for p in sd):.2f}, "
                  f"SSD {series / rounds:.2f} in series + {forecasts / rounds:.2f} beside verification")
            flat = lambda _rt: greedy
            for name, reqs in (("SD", sd), ("SSD", ssd)):
                even = crossing(lambda rt: ms_per_token(reqs, rt), flat)
                print(f"   {name}: {ms_per_token(reqs):.2f} ms per token colocated; breaks even with greedy "
                      f"({greedy:.2f}) at " + (f"{even:.1f} ms round trip" if even else "no round trip up to 100 ms"))
            if ms_per_token(ssd) >= ms_per_token(sd):
                print("   SSD does not beat SD at any round trip")
            else:
                over = crossing(lambda rt: ms_per_token(ssd, rt), lambda rt: ms_per_token(sd, rt))
                print("   SSD stops beating SD at " + (f"{over:.1f} ms round trip" if over else "no round trip up to 100 ms"))
            print("   at the GPU points: " + "; ".join(
                f"{rt:g} ms: SD {ms_per_token(sd, rt):.2f}, SSD {ms_per_token(ssd, rt):.2f}" for rt in POINTS[w]))


def score(out):
    rows = []
    for w in WORKLOADS:
        if not (out / w / "greedy-raw.jsonl").exists():
            continue
        greedy = ms_per_token(parts(measured(out / w / "greedy-raw.jsonl")))
        basis = {"sd": parts(archived(w, "selected", "sd")), "ssd": parts(archived(w, "selected", "ssd"))}
        print(f"{w}: greedy {greedy:.2f} ms per token")
        for rt in POINTS[w]:
            got = {}
            for mode, stem in (("sd", "drafting"), ("ssd", "ssd")):
                path = out / w / f"{stem}-rt{rt:g}-raw.jsonl"
                if not path.exists():
                    continue
                run = measured(path)
                assert all(r["link_map_round_trip_ms"] == rt and r["mode"] == mode for r in run)
                got[mode] = ms_per_token(parts(run))
                predicted = ms_per_token(basis[mode], rt)
                rows.append(dict(workload=w, round_trip_ms=rt, mode=mode, measured_ms_per_token=f"{got[mode]:.3f}",
                                 predicted_ms_per_token=f"{predicted:.3f}", greedy_ms_per_token=f"{greedy:.3f}"))
            print(f"   round trip {rt:5.1f} ms: " + "; ".join(
                f"{m.upper()} measured {v:6.2f} (predicted {ms_per_token(basis[m], rt):6.2f}, "
                f"{100 * (v / ms_per_token(basis[m], rt) - 1):+.1f}%)" for m, v in got.items())
                + (f"; SSD is {100 * (got['ssd'] / got['sd'] - 1):+.1f}% against SD" if len(got) == 2 else ""))
        # Between the two points that bracket it, by a straight line.
        value = {(r["mode"], float(r["round_trip_ms"])): float(r["measured_ms_per_token"])
                 for r in rows if r["workload"] == w}
        gap = lambda rt, mode, against: value[mode, rt] - (greedy if against == "greedy" else value[against, rt])
        for mode, against in (("sd", "greedy"), ("ssd", "greedy"), ("ssd", "sd")):
            points = [rt for rt in POINTS[w] if (mode, rt) in value and (against == "greedy" or (against, rt) in value)]
            where = next(((a, b) for a, b in zip(points, points[1:])
                          if gap(a, mode, against) < 0 <= gap(b, mode, against)), None)
            label = f"{mode.upper()} stops beating {'greedy' if against == 'greedy' else against.upper()}"
            if where:
                a, b = where
                at = a + (0 - gap(a, mode, against)) * (b - a) / (gap(b, mode, against) - gap(a, mode, against))
                print(f"   {label} at about {at:.1f} ms (between the points at {a:g} and {b:g})")
            elif all(gap(rt, mode, against) < 0 for rt in points):
                print(f"   {label} beyond {points[-1]:g} ms, the last point run")
            else:
                print(f"   {label}: no single crossing between the points run "
                      f"(differences {', '.join(f'{gap(rt, mode, against):+.2f}' for rt in points)} ms per token)")
        ssd_runs = [measured(out / w / f"ssd-rt{rt:g}-raw.jsonl") for rt in POINTS[w]]
        counts = {(sum(r["forecasts"] for r in run), sum(r["hits"] for r in run)) for run in ssd_runs}
        base = archived(w, "selected", "ssd")
        print(f"   forecasts and hits at every round trip: {sorted(counts)}; in Gabe's colocated run: "
              f"({sum(r['forecasts'] for r in base)}, {sum(r['hits'] for r in base)})")
    with open(HERE / "results/measured.csv", "w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", type=Path, help="output directory of run_gpu.py")
    args = ap.parse_args()
    score(args.score.expanduser()) if args.score else predict()
