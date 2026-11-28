"""Audit the concurrent cross-region port probe and compare measured serving with the live simulator."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from experiment_paths import RUNS, communication_outputs, input_path

from live_bandwidth import scores
from parallel_kv import BYTES_PER_TOKEN, DIGESTS, LENGTHS, PORTS, STREAMS
from score import presets, write_table
from zone_transport import cache_hashes, measurements

COLORS = {"A": "#006f69", "B": "#a65c24", "C": "#416e9a"}


def read_cases(archive):
    with gzip.open(archive, "rt") as file:
        cases = json.load(file)
    rows = []
    for case in cases:
        trials = case["trials"]
        w, n = trials[0]["workload"], trials[0]["streams"]
        size = LENGTHS[w] * BYTES_PER_TOKEN
        ports = [34601 + PORTS[w][i % len(PORTS[w])] for i in range(n)]
        if (case["src"], case["dst"]) != ("10.91.0.2", "10.90.0.94"):
            raise ValueError("wrong physical route")
        if [r["repeat"] for r in trials] != [0, 1, 2, 3]:
            raise ValueError("expected a warmup and three measured windows")
        aggregate, per_flow, occupancy, measured_times = [], [], [], []
        total = measured = 0
        for r in trials:
            flows = r["frames_ns"]
            if (
                r["workload"],
                r["streams"],
                r["bytes"],
                r["sha256"],
                r["ports"],
                len(flows),
                r["seconds"],
            ) != (
                w,
                n,
                size,
                DIGESTS[w],
                ports,
                n,
                8,
            ):
                raise ValueError("wrong workload, frame or port assignment")
            for frames in flows:
                if (
                    not frames
                    or any(a < 0 or b <= a for a, b in frames)
                    or any(b > c for (_, b), (c, _) in zip(frames, frames[1:]))
                ):
                    raise ValueError("invalid per-socket timing")
                if r["repeat"] == 0 and len(frames) != 1:
                    raise ValueError("invalid warmup")
                if r["repeat"] and (
                    frames[-1][1] < r["seconds"] * 1e9
                    or any(end >= r["seconds"] * 1e9 for _, end in frames[:-1])
                ):
                    raise ValueError("incorrect duration")
            if max(f[0][0] for f in flows) >= min(f[0][1] for f in flows):
                raise ValueError("the first frames did not overlap across all connections")
            count = sum(map(len, flows))
            total += count
            if r["repeat"]:
                measured += count
                # First start to final ACK includes slower flows draining their last frame.
                wall_ns = max(f[-1][1] for f in flows) - min(f[0][0] for f in flows)
                busy_ns = sum(b - a for f in flows for a, b in f)
                aggregate.append(8 * count * size / wall_ns)
                per_flow.append(8 * count * size / busy_ns)
                occupancy.append(busy_ns / wall_ns)
                measured_times.append(wall_ns * 1e-9)
        if case["receiver"] != {"verified_frames": total, "sha256": DIGESTS[w]}:
            raise ValueError("receiver and sender disagree")
        if case["receiver_nic_bytes"] < total * size:
            raise ValueError("private NIC received fewer bytes than acknowledged")
        rows.append(
            dict(
                workload=w,
                streams=n,
                stock_streams=len(PORTS[w]),
                ports=" ".join(map(str, sorted(set(ports)))),
                frame_mib=size // 2**20,
                measured_frames=measured,
                verified_bytes=total * size,
                measured_s=sum(measured_times),
                aggregate_gbps=median(aggregate),
                aggregate_min=min(aggregate),
                aggregate_max=max(aggregate),
                active_stream_gbps=median(per_flow),
                active_stream_min=min(per_flow),
                active_stream_max=max(per_flow),
                mean_active_streams=median(occupancy),
                pretest_nic_gbps=case["pretest_nic_gbps"],
            )
        )
    if len(rows) != len(STREAMS) * 3 or {(r["workload"], r["streams"]) for r in rows} != {
        (w, n) for w in LENGTHS for n in STREAMS
    }:
        raise ValueError("incomplete or duplicated concurrency grid")
    return sorted(rows, key=lambda r: (r["workload"], r["streams"]))


def real_serving():
    real = {}
    with ZipFile(RUNS / "communication/physical-pd.zip") as old, ZipFile(RUNS / "communication/zone-transport.zip") as direct:
        for w, p in presets().items():
            _, native_ids, base = measurements(old, f"native-{w}", w, "native")
            points, mixed_ids, mixed = measurements(direct, f"direct-{w}", w, "direct")
            with direct.open(f"direct-{w}/requests.jsonl") as f:
                next(f)
                ports = {34602 + 4 * r["prefill_rank"] + r["decode_rank"] for r in map(json.loads, f)}
            if (
                ports != {34601 + x for x in PORTS[w]}
                or mixed["kv_verified_bytes"] != p["n"] * BYTES_PER_TOKEN * p["isl"]
                or cache_hashes(direct, f"direct-{w}")[0] != DIGESTS[w]
            ):
                raise ValueError("direct serving ports or byte receipts changed")
            t, d = base["joint90_ttft_ms"], base["joint90_tpot_ms"]
            passes = sum(r["ttft_ms"] < t and r["tpot_ms"] < d for r in points)
            real[w] = dict(
                passes=passes,
                n=p["n"],
                attainment=100 * passes / p["n"],
                ttft=mixed["joint90_ttft_ms"],
                tpot=mixed["joint90_tpot_ms"],
                aggregate=mixed["measured_kv_gbps"],
                matching_outputs=sum(a == b for a, b in zip(native_ids, mixed_ids, strict=True)),
            )
    return real


def draw(probes, real, simulated, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    fig.subplots_adjust(top=0.76, bottom=0.21, wspace=0.23)
    for ax, field, lo, hi, title in zip(
        axes,
        ("aggregate_gbps", "active_stream_gbps"),
        ("aggregate_min", "active_stream_min"),
        ("aggregate_max", "active_stream_max"),
        ("Total verified payload rate", "Rate per active stream"),
    ):
        for w, color in COLORS.items():
            group = [r for r in probes if r["workload"] == w]
            x = [r["streams"] for r in group]
            ax.fill_between(x, [r[lo] for r in group], [r[hi] for r in group], color=color, alpha=0.14)
            ax.plot(
                x,
                [r[field] for r in group],
                "o-",
                color=color,
                label=f"{w} · {group[0]['frame_mib']} MiB",
                ms=4,
            )
            row = next(r for r in group if r["streams"] == r["stock_streams"])
            ax.scatter(
                row["streams"], row[field], marker="s", s=67, facecolors="none", edgecolors=color, lw=1.7
            )
        ax.set(
            xscale="log",
            xticks=STREAMS,
            xlabel="Simultaneous persistent TCP streams",
            ylabel="Gb/s",
            title=title,
        )
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    for w, color in COLORS.items():
        axes[0].scatter(len(PORTS[w]), real[w]["aggregate"], marker="x", s=52, lw=1.8, color=color, zorder=5)
    axes[0].legend(frameon=False)
    fig.suptitle("Real TPU-host → A100-host KV bandwidth", fontsize=17, weight="bold", y=0.98)
    fig.text(
        0.5,
        0.86,
        "Lines show medians across three timed windows. Shading spans the measured range.",
        ha="center",
    )
    fig.text(
        0.5,
        0.035,
        "Open squares mark the probe at the frozen engine’s stream count. Crosses show bandwidth during full serving runs.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(output / "parallel-ports.png", dpi=155, facecolor="white")
    plt.close(fig)

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 4.9), sharey=True, gridspec_kw={"width_ratios": [1, 3.2]}
    )
    fig.subplots_adjust(top=0.75, bottom=0.22, wspace=0.12, left=0.085, right=0.98)
    for ax in (left, right):
        ax.axhline(90, ls="--", color="#565a59", lw=1)
        ax.set(ylim=(-5, 105), yticks=[0, 25, 50, 75, 90, 100])
        ax.grid(axis="y", alpha=0.13)
        ax.spines[["top", "right"]].set_visible(False)
    for i, (w, color) in enumerate(COLORS.items()):
        pct = real[w]["attainment"]
        left.scatter(i, pct, s=65, marker="D", color=color)
        left.annotate(
            f"{real[w]['passes']}/{real[w]['n']}",
            (i, pct),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        group = sorted((r for r in simulated if r["workload"] == w), key=lambda r: r["bandwidth_gbps"])
        right.plot(
            [r["bandwidth_gbps"] for r in group],
            [100 * r["below_both"] / r["offered"] for r in group],
            "o-",
            color=color,
            ms=3.4,
            lw=1.5,
            label=w,
        )
    left.set(
        xlim=(-0.55, 2.55),
        xticks=[0, 1, 2],
        xticklabels=list("ABC"),
        title="Real direct TCP",
        ylabel="Requests below both all-A100 bounds (%)",
        xlabel="Frozen four-chip placement",
    )
    right.set(
        xscale="log",
        xticks=[0.5, 1, 2, 4, 10, 15, 30, 50, 70, 100, 200],
        title="Andrew’s live simulator",
        xlabel="Configured Gb/s per active KV transfer",
    )
    right.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    right.legend(title="Workload", loc="lower right", frameon=True)
    fig.suptitle("Where does TPU prefill + A100 decode beat all-A100?", fontsize=17, weight="bold", y=0.98)
    fig.text(
        0.53,
        0.86,
        "The same 90% of offered requests must beat both measured TTFT and TPOT bounds.",
        ha="center",
    )
    fig.text(
        0.53,
        0.043,
        "Diamonds are end-to-end runs with real caches. Curves use live compute and a modeled KV transfer.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(output / "real-vs-sim-ports.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=input_path, default=RUNS / "communication/parallel-ports.json.gz")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    probes = read_cases(a.inputs)
    tables, figures = communication_outputs(a.out)
    write_table(tables / "parallel-ports.csv", probes)
    draw(probes, real_serving(), scores(RUNS / "communication/live-bandwidth.zip", False), figures)
