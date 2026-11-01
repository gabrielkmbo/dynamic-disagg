"""Rebuild compact tables and publication-ready figures from raw run records."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from constants import TRACES

OUT = Path("experiments/01-decode")
SELECTED = {
    "chat": {"coloc": "gqa", "1p3d": "gqa", "2p2d": "batch2", "3p1d": "slots128"},
    "summarize": {"coloc": "gqa", "1p3d": "gqa", "2p2d": "gqa", "3p1d": "gqa"},
    "extract": {
        "coloc": "chunk1152",
        "1p3d": "gqa",
        "2p2d": "gqa",
        "3p1d": "channels4",
    },
}
COLORS = {"coloc": "#264653", "1p3d": "#2a9d8f", "2p2d": "#e9a33b", "3p1d": "#c75c48"}
LABELS = {
    "coloc": "4 colocated",
    "1p3d": "1P / 3D",
    "2p2d": "2P / 2D",
    "3p1d": "3P / 1D",
}


def crossing(points):
    points = sorted(points)
    if not points:
        return None, "missing"
    if points[0][1] < 90:
        return points[0][0], "<"
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y0 >= 90 > y1:
            return x0 + (90 - y0) * (x1 - x0) / (y1 - y0), "~"
    return points[-1][0], ">="


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--from-csv",
        action="store_true",
        help="Plot the committed measurements without raw logs",
    )
    args = ap.parse_args()
    rows = []
    request_rows = []
    manifest = {}
    for path in [] if args.from_csv else sorted(Path("results").glob("*.jsonl")):
        with path.open() as f:
            header = json.loads(next(f))
            records = [json.loads(line) for line in f]
        c, s = header["config"], header["summary"]
        n = c["n_requests"]
        if len(records) != n:
            print(f"Skipping {path}: expected {n} records, found {len(records)}")
            continue
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        complete = [
            r
            for r in records
            if len(r["tokens"]) == r["output_len"] and r["done_t"] > 0
        ]
        ok = sum(
            r["ttft"] <= c["ttft_slo_s"] and r["tpot"] <= c["tpot_slo_s"]
            for r in complete
        )
        layout = (
            "coloc"
            if c["colocated"]
            else f"{len(c['prefill_ranks'])}p{len(c['decode_ranks'])}d"
        )
        prefill_groups = Counter(
            (r["prefill_rank"], r["prefill_start_t"], r["prefill_end_t"])
            for r in complete
        )
        first_gaps = sorted(r["token_times"][1] - r["token_times"][0] for r in complete)
        later_gaps = sorted(
            (r["token_times"][-1] - r["token_times"][1]) / (r["output_len"] - 2)
            for r in complete
        )
        row = dict(
            tag=c["tag"],
            engine=c.get("engine", "hf"),
            chunk_size=c.get("chunk_size", 0),
            prefill_batch=c.get("prefill_batch", 1),
            max_slots=c["max_slots"],
            max_p2p_channels=int(c["nccl_max_p2p_nchannels"]),
            source_sha256=c.get("source_sha256", ""),
            model_revision=c.get("model_revision", ""),
            trace=c["trace"],
            topology=layout,
            seed=c.get("seed", 1234),
            rate=c["rate"],
            n=n,
            completed=len(complete),
            attainment_pct=100 * ok / n,
            ttft_pass_pct=100 * sum(r["ttft"] <= c["ttft_slo_s"] for r in complete) / n,
            tpot_pass_pct=100 * sum(r["tpot"] <= c["tpot_slo_s"] for r in complete) / n,
            ttft_p90_ms=s.get("ttft_p90", float("nan")) * 1000,
            tpot_p90_ms=s.get("tpot_p90", float("nan")) * 1000,
            first_gap_p90_ms=(
                first_gaps[int(0.9 * len(complete))] * 1000
                if complete
                else float("nan")
            ),
            after_second_tpot_p90_ms=(
                later_gaps[int(0.9 * len(complete))] * 1000
                if complete
                else float("nan")
            ),
            max_gap_p90_ms=(
                sorted(r["max_gap"] for r in complete)[int(0.9 * len(complete))] * 1000
                if complete
                else float("nan")
            ),
            prefill_queue_mean_ms=sum(
                r["prefill_start_t"] - r["arrival_t"] for r in complete
            )
            * 1000
            / max(len(complete), 1),
            prefill_mean_ms=sum(
                r["prefill_end_t"] - r["prefill_start_t"] for r in complete
            )
            * 1000
            / max(len(complete), 1),
            transfer_mean_ms=s.get("mean_transfer_s", 0) * 1000,
            prefill_batched_pct=100
            * sum(size for size in prefill_groups.values() if size > 1)
            / n,
        )
        rows.append(row)
        for r in records:
            request_rows.append(
                dict(
                    tag=c["tag"],
                    rid=r["rid"],
                    ttft=r["ttft"],
                    tpot=r["tpot"],
                    output_tokens=len(r["tokens"]),
                    expected_tokens=r["output_len"],
                    completed=r["done_t"] > 0,
                    max_gap=r["max_gap"],
                    first_gap=(
                        (r["token_times"][1] - r["token_times"][0])
                        if len(r["token_times"]) > 1
                        else float("nan")
                    ),
                    after_second_tpot=(
                        (r["token_times"][-1] - r["token_times"][1])
                        / (len(r["token_times"]) - 2)
                        if len(r["token_times"]) > 2
                        else float("nan")
                    ),
                    prefill_queue_s=r["prefill_start_t"] - r["arrival_t"],
                    prefill_s=r["prefill_end_t"] - r["prefill_start_t"],
                )
            )
    if args.from_csv:
        text_fields = {
            "tag",
            "engine",
            "source_sha256",
            "model_revision",
            "trace",
            "topology",
        }
        rows = [
            {k: v if k in text_fields else float(v) for k, v in row.items()}
            for row in csv.DictReader((OUT / "serving.csv").open())
        ]
    else:
        if not rows:
            raise SystemExit(
                "No raw runs found; use --from-csv for the committed measurements"
            )
        with (OUT / "serving.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer, fieldnames=request_rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(request_rows)
        (OUT / "requests.csv.gz").write_bytes(
            gzip.compress(buffer.getvalue().encode(), mtime=0)
        )
        (OUT / "raw_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    old = list(csv.DictReader((OUT / "assignment2_metrics.csv").open()))
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    capacities = []
    for ax, trace in zip(axes, TRACES):
        ax.axhline(90, color="#555", linestyle=":", linewidth=1)
        for layout, color in COLORS.items():
            historic = [
                (float(r["rate"]), float(r["attainment_pct"]))
                for r in old
                if r["trace"] == trace
                and r["topology"] == layout
                and r["scenario"] == "default"
            ]
            current = [
                (r["rate"], r["attainment_pct"])
                for r in rows
                if r["trace"] == trace
                and r["topology"] == layout
                and r["engine"] == "graph"
                and r["tag"].startswith(f"graph_{trace}_{layout}_r")
                and r["chunk_size"] == 0
                and r["prefill_batch"] == 1
                and r["seed"] == 1234
                and r["n"] == 300
            ]
            historic.sort()
            current.sort()
            if historic:
                ax.plot(*zip(*historic), "--", color=color, alpha=0.4, linewidth=1)
            if current:
                ax.plot(
                    *zip(*current),
                    "o-",
                    color=color,
                    label=LABELS[layout],
                    linewidth=2,
                    markersize=4,
                )

            for stage, points in [("assignment2", historic), ("graph", current)]:
                value, bound = crossing(points)
                capacities.append(
                    dict(
                        trace=trace,
                        topology=layout,
                        stage=stage,
                        rate=value,
                        bound=bound,
                    )
                )
        ax.set(
            title=trace.capitalize(), xlabel="Offered requests / second", ylim=(-2, 103)
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Requests meeting both SLOs (%)")
    from matplotlib.lines import Line2D

    axes[-1].legend(
        handles=[
            Line2D([0], [0], color=color, label=LABELS[layout])
            for layout, color in COLORS.items()
        ],
        frameon=False,
        loc="lower left",
    )
    fig.suptitle(
        "Four A100s: optimized serving (solid) and assignment 2 history (dashed)",
        fontsize=13,
    )
    fig.savefig(OUT / "serving_initial.png", dpi=180)
    fig.savefig(
        OUT / "serving_initial.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for ax, trace in zip(axes, TRACES):
        ax.axhline(90, color="#555", linestyle=":", linewidth=1)
        for layout, color in COLORS.items():
            label = SELECTED[trace][layout]
            points = sorted(
                (r["rate"], r["attainment_pct"])
                for r in rows
                if r["trace"] == trace
                and r["topology"] == layout
                and r["tag"].startswith(f"{label}_{trace}_{layout}_r")
                and r["seed"] == 1234
                and r["n"] == 300
            )
            if points:
                ax.plot(
                    *zip(*points), "o-", color=color, label=LABELS[layout], linewidth=2
                )
                value, bound = crossing(points)
                capacities.append(
                    dict(
                        trace=trace,
                        topology=layout,
                        stage=label,
                        rate=value,
                        bound=bound,
                    )
                )
            if label != "gqa":
                base = sorted(
                    (r["rate"], r["attainment_pct"])
                    for r in rows
                    if r["trace"] == trace
                    and r["topology"] == layout
                    and r["tag"].startswith(f"gqa_{trace}_{layout}_r")
                    and r["seed"] == 1234
                    and r["n"] == 300
                )
                value, bound = crossing(base)
                capacities.append(
                    dict(
                        trace=trace,
                        topology=layout,
                        stage="gqa",
                        rate=value,
                        bound=bound,
                    )
                )
        ax.set(
            title=trace.capitalize(), xlabel="Offered requests / second", ylim=(-2, 103)
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Requests meeting both SLOs (%)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Four A100s: tuned serving with grouped decode attention · 300 requests / point",
        fontsize=13,
    )
    fig.savefig(OUT / "serving.png", dpi=180)
    fig.savefig(OUT / "serving.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    with (OUT / "capacity.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=capacities[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(capacities)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    tuning = {
        "chat": [
            ("3p1d", "gqa", "3P/1D, 96 slots"),
            ("3p1d", "slots128", "3P/1D, 128 slots"),
            ("2p2d", "gqa", "2P/2D, prefill batch 1"),
            ("2p2d", "batch2", "2P/2D, prefill batch 2"),
        ],
        "summarize": [
            ("coloc", "gqa", "Colocated, whole prefill"),
            ("coloc", "chunk1024", "Colocated, 1024-token chunks"),
            ("coloc", "slots64", "Colocated, 64 slots"),
            ("3p1d", "gqa", "3P/1D, 48 slots"),
            ("3p1d", "slots64", "3P/1D, 64 slots"),
        ],
        "extract": [
            ("coloc", "gqa", "Colocated, whole prefill"),
            ("coloc", "chunk1024", "Colocated, 1024-token chunks"),
            ("coloc", "chunk2048", "Colocated, 2048-token chunks"),
            ("coloc", "chunk1152", "Colocated, 1152-token chunks"),
            ("3p1d", "gqa", "3P/1D, max 1 NCCL channel"),
            ("3p1d", "channels4", "3P/1D, max 4 NCCL channels"),
        ],
    }
    for ax, trace in zip(axes, TRACES):
        ax.axhline(90, color="#555", linestyle=":", linewidth=1)
        for layout, tag, label in tuning[trace]:
            points = sorted(
                (r["rate"], r["attainment_pct"])
                for r in rows
                if r["trace"] == trace
                and r["topology"] == layout
                and r["tag"].startswith(f"{tag}_{trace}_{layout}_r")
                and r["seed"] == 1234
                and r["n"] == 300
            )
            if points:
                ax.plot(*zip(*points), "o-", label=label, linewidth=1.7, markersize=4)
        ax.set(
            title=trace.capitalize(), xlabel="Offered requests / second", ylim=(-2, 103)
        )
        ax.grid(alpha=0.15)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    axes[0].set_ylabel("Requests meeting both SLOs (%)")
    fig.suptitle(
        "Scheduling and capacity ablations · same weights, arrivals, and SLOs",
        fontsize=13,
    )
    fig.savefig(OUT / "scheduling.png", dpi=180)
    fig.savefig(
        OUT / "scheduling.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)

    confirmations = [
        r for r in rows if r["tag"].startswith("confirm_") and r["n"] >= 1000
    ]
    if confirmations:
        from statistics import median

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
        for ax, trace in zip(axes, TRACES):
            ax.axhline(90, color="#555", linestyle=":", linewidth=1)
            series = sorted(
                {
                    (r["topology"], r["prefill_batch"], r["max_slots"])
                    for r in confirmations
                    if r["trace"] == trace
                }
            )
            for layout, batch, slots in series:
                color = COLORS[layout]
                label = LABELS[layout]
                if trace == "chat" and layout == "coloc":
                    label += f", prefill batch {int(batch)}"
                    if batch == 2:
                        color = "#8b5a9f"
                if trace == "summarize" and layout == "coloc":
                    label += f", {int(slots)} slots"
                    if slots == 64:
                        color = "#8b5a9f"
                subset = [
                    r
                    for r in confirmations
                    if r["trace"] == trace
                    and r["topology"] == layout
                    and r["prefill_batch"] == batch
                    and r["max_slots"] == slots
                ]
                rates = sorted(set(r["rate"] for r in subset))
                groups = [
                    [r["attainment_pct"] for r in subset if r["rate"] == rate]
                    for rate in rates
                ]
                centers = [median(g) for g in groups]
                if groups:
                    ax.errorbar(
                        rates,
                        centers,
                        yerr=[
                            [m - min(g) for m, g in zip(centers, groups)],
                            [max(g) - m for m, g in zip(centers, groups)],
                        ],
                        color=color,
                        marker="o",
                        capsize=4,
                        label=label,
                    )
                    for rate, group in zip(rates, groups):
                        ax.scatter(
                            [rate] * len(group), group, color=color, s=13, alpha=0.6
                        )
            ax.set(
                title=trace.capitalize()
                + " · "
                + "/".join(
                    f"{int(n):,}"
                    for n in sorted(
                        {r["n"] for r in confirmations if r["trace"] == trace}
                    )
                )
                + " requests",
                xlabel="Offered requests / second",
                ylim=(-2, 103),
            )
            ax.grid(alpha=0.15)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, fontsize=8)
        axes[0].set_ylabel("Requests meeting both SLOs (%)")
        fig.suptitle(
            "Longer confirmations · median and observed seed range",
            fontsize=13,
        )
        fig.savefig(OUT / "confirmation.png", dpi=180)
        fig.savefig(
            OUT / "confirmation.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    variants = {
        "hf": ("HF baseline", "#555"),
        "static": ("Fixed KV + tiled attention", "#3b7ea1"),
        "fused": ("+ fused operations", "#cf8b29"),
        "graph": ("+ CUDA graphs", "#218c74"),
        "gqa": ("+ grouped / pipelined attention", "#a24492"),
    }
    for ax, trace in zip(axes, TRACES):
        path = OUT / f"decode_{trace}.json"
        if path.exists():
            data = json.loads(path.read_text())
            for variant, (label, color) in variants.items():
                pts = sorted(
                    (r["batch"], r["p50_ms"]) for r in data if r["engine"] == variant
                )
                ax.plot(*zip(*pts), "o-", label=label, color=color, linewidth=2)
        ax.set(
            title=trace.capitalize(), xlabel="Active decode requests", ylim=(0, None)
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Median decode step (ms)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Decode ablations on one A100: same Qwen3-8B BF16 weights", fontsize=13
    )
    fig.savefig(OUT / "decode.png", dpi=180)
    fig.savefig(OUT / "decode.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, trace in zip(axes, TRACES):
        path = OUT / f"prefill_{trace}.json"
        if path.exists():
            data = json.loads(path.read_text())
            for variant, label, color in [
                ("hf", "HF baseline", "#555"),
                ("fused", "Fused prefill", "#218c74"),
            ]:
                pts = sorted(
                    (r["batch"], r["p50_ms"] / r["batch"])
                    for r in data
                    if r["engine"] == variant
                )
                ax.plot(*zip(*pts), "o-", label=label, color=color)
        ax.set(
            title=trace.capitalize(),
            xlabel="Prompts in one forward",
            xticks=[1, 2, 4],
            ylim=(0, None),
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Batch latency / prompt (ms)")
    if axes[0].lines:
        axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Prefill batching: compute time per request (excluding queueing)", fontsize=12
    )
    fig.savefig(OUT / "prefill.png", dpi=180)
    fig.savefig(OUT / "prefill.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Wrote {len(rows)} serving measurements and figures to {OUT}")


if __name__ == "__main__":
    main()
