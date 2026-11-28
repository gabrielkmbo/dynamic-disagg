"""Compare workload A on the same 1P/3D split. Pack a completed physical run with --pack RUN_DIR."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from experiment_paths import RUNS, communication_outputs, input_path

from score import presets, summarize, write_table
from zone_transport import cache_hashes, measurements


def pack(folder, target):
    receipt = json.loads((folder / "eligible.json").read_text())
    if (
        receipt["offers"] != 900
        or receipt["requests_sha256"] != sha256((folder / "requests.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("incomplete or changed request log")
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for name in ("requests.jsonl", "kv-1.jsonl", "kv-2.jsonl", "kv-3.jsonl", "eligible.json"):
            z.write(folder / name, "direct-A-16/" + name)


def check_streams(z, reference):
    name = "direct-A-16"
    with z.open(name + "/requests.jsonl") as f:
        cfg = json.loads(next(f))["config"]
        ranks = {r["rid"]: r["decode_rank"] for r in map(json.loads, f)}
    receipt = json.loads(z.read(name + "/eligible.json"))
    if (
        cfg.get("kv_streams") != 16
        or receipt["offers"] != 900
        or receipt["completed"] != 900
        or receipt["requests_sha256"] != sha256(z.read(name + "/requests.jsonl")).hexdigest()
    ):
        raise ValueError("unexpected serving configuration or original receipt")
    if cache_hashes(z, name) != reference:
        raise ValueError("KV contents changed from frozen three-stream serving")
    intervals = []
    for rank, width in enumerate((6, 5, 5), 1):
        peers = {}
        with z.open(f"{name}/kv-{rank}.jsonl") as f:
            for r in map(json.loads, f):
                rid, lane, peer = r["rid"], r["lane"], r["peer_port"]
                if (
                    ranks[rid] != rank
                    or rank != 1 + rid % 3
                    or lane != (rid // 3) % width
                    or r["port"] != 34602 + rank
                    or peers.setdefault(lane, peer) != peer
                    or r["verified_ns"] <= r["payload_start_ns"]
                ):
                    raise ValueError(f"invalid KV route or timestamp for request {rid}")
                intervals.append((r["payload_start_ns"], r["verified_ns"]))
        if set(peers) != set(range(width)) or len(set(peers.values())) != width:
            raise ValueError(f"expected {width} used TCP connections on decode rank {rank}")
    if len(intervals) != 900:
        raise ValueError("missing KV intervals")
    events = sorted((t, sign) for a, b in intervals for t, sign in ((a, 1), (b, -1)))
    active = peak = 0
    for _, sign in events:
        active += sign
        peak = max(active, peak)
    if active or not 1 <= peak <= 16:
        raise ValueError("invalid overlap")
    return dict(
        peak_active_receives=peak,
        mean_active_receives=sum(b - a for a, b in intervals) / (events[-1][0] - events[0][0]),
        median_payload_ms=median(b - a for a, b in intervals) / 1e6,
    )


def decode_gaps(z, key):
    first, later = [], []
    with z.open(key + "/requests.jsonl") as f:
        next(f)
        for row in map(json.loads, f):
            ts = row["token_times"]
            first.append(1000 * (ts[1] - ts[0]))
            later.append(1000 * (ts[-1] - ts[1]) / (len(ts) - 2))
    return dict(median_first_gap_ms=median(first), median_later_gap_ms=median(later))


def analyze(archive):
    with (
        ZipFile(RUNS / "communication/physical-pd.zip") as native,
        ZipFile(RUNS / "communication/zone-transport.zip") as stock,
        ZipFile(archive) as new,
    ):
        overlap = check_streams(new, cache_hashes(stock, "direct-A"))
        arms = []
        for z, key, arm in (
            (native, "native-A", "native"),
            (stock, "direct-A", "direct"),
            (new, "direct-A-16", "direct"),
        ):
            points, ids, summary = measurements(z, key, "A", arm)
            arms.append((points, ids, {**summary, **decode_gaps(z, key)}))
    p = presets()["A"]
    base = arms[0][2]
    t, d = base["joint90_ttft_ms"], base["joint90_tpot_ms"]
    rows = []
    for (points, ids, summary), name in zip(arms, ("all-A100", "mixed-3", "mixed-16"), strict=True):
        _, frontier = summarize(points, p["ttft"], p["tpot"])
        ft, companion_d = min(frontier)
        fd, companion_t = min((b, a) for a, b in frontier)
        rows.append(
            dict(
                run=name,
                **summary,
                below_ttft=sum(r["ttft_ms"] < t for r in points),
                below_tpot=sum(r["tpot_ms"] < d for r in points),
                below_both=sum(r["ttft_ms"] < t and r["tpot_ms"] < d for r in points),
                at_or_below_both=sum(r["ttft_ms"] <= t and r["tpot_ms"] <= d for r in points),
                min90_ttft_ms=ft,
                companion_tpot_ms=companion_d,
                min90_tpot_ms=fd,
                companion_ttft_ms=companion_t,
                first_matches_native=sum(a[0] == b[0] for a, b in zip(ids, arms[0][1], strict=True)),
                full_matches_native=sum(a == b for a, b in zip(ids, arms[0][1], strict=True)),
                first_matches_mixed3=sum(a[0] == b[0] for a, b in zip(ids, arms[1][1], strict=True)),
                full_matches_mixed3=sum(a == b for a, b in zip(ids, arms[1][1], strict=True)),
                **{k: v if name == "mixed-16" else "" for k, v in overlap.items()},
            )
        )
    return rows


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.75), layout="constrained", sharey=True)
    fig.suptitle("Workload A on four chips · 900 requests at 5/s", fontsize=16, weight="bold")
    labels = ["All-A100", "Mixed · 3 streams", "Mixed · 16 streams"]
    colors = ["#556670", "#a76331", "#006f69"]
    for ax, key, title in zip(
        axes,
        ("joint90_ttft_ms", "joint90_tpot_ms", "below_both"),
        ("TTFT (ms, log scale)", "TPOT (ms/token)", "Beating both all-A100 bounds"),
    ):
        for i, r in enumerate(rows):
            x = r[key]
            if key == "below_both":
                x = 100 * (r["at_or_below_both"] if i == 0 else r[key]) / r["offered"]
            ax.scatter(x, 2 - i, color=colors[i], s=48, zorder=3)
            label = f"{x:,.2f}" if key != "below_both" else f"{x:.1f}%" + (" reference" if i == 0 else "")
            ax.annotate(
                label, (x, 2 - i), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9
            )
        ax.set_yticks([2, 1, 0], labels)
        ax.set_ylim(-0.58, 2.62)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if key == "joint90_ttft_ms":
            ax.set_xscale("log")
            ax.margins(x=0.25)
        elif key == "below_both":
            ax.set_xlim(-8, 108)
            ax.set_xticks([0, 25, 50, 75, 90])
            ax.axvline(90, color="#777", linestyle="--", lw=1)
        else:
            ax.margins(x=0.32)
    fig.supxlabel(
        "Each latency pair covers at least 810 of that run’s 900 requests. Mixed uses TPU prefill and A100 decode.",
        fontsize=9,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--archive", type=Path, default=RUNS / "communication/a16-serving.zip")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.pack:
        pack(a.pack, a.archive)
    rows = analyze(input_path(a.archive))
    tables, figures = communication_outputs(a.out)
    write_table(tables / "a16-serving.csv", rows)
    plot(rows, figures / "a16-serving.png")
