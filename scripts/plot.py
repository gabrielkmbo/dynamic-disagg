"""Rebuild compact tables and publication-ready figures from raw run records."""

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
    rows = []
    request_rows = []
    manifest = {}
    for path in sorted(Path("results").glob("*.jsonl")):
        with path.open() as f:
            header = json.loads(next(f))
            records = [json.loads(line) for line in f]
        c, s = header["config"], header["summary"]
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        n = c["n_requests"]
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
        row = dict(
            tag=c["tag"],
            engine=c.get("engine", "hf"),
            chunk_size=c.get("chunk_size", 0),
            prefill_batch=c.get("prefill_batch", 1),
            source_sha256=c.get("source_sha256", ""),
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
                    prefill_queue_s=r["prefill_start_t"] - r["arrival_t"],
                    prefill_s=r["prefill_end_t"] - r["prefill_start_t"],
                )
            )
    if not rows:
        raise SystemExit("No 300-request runs yet")
    with (OUT / "serving.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=request_rows[0].keys())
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
    report = [
        "# Measured results",
        "",
        "Goodput below is the interpolated arrival rate at 90% joint TTFT/TPOT attainment.",
        "`>=` and `<` are measured bounds, not extrapolated crossings.",
        "Each new point uses 300 requests. Main curves use seed 1234; repeats are in serving.csv.",
        "",
        "| Workload | Layout | Assignment 2 historical | Optimized, whole prefill |",
        "|---|---|---:|---:|",
    ]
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
                and r["tag"].startswith("graph_")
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

            def fmt(points):
                value, status = crossing(points)
                return "pending" if value is None else f"{status}{value:.2f}"

            report.append(
                f"| {trace} | {LABELS[layout]} | {fmt(historic)} | {fmt(current)} |"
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
    fig.savefig(OUT / "serving.png", dpi=180)
    fig.savefig(OUT / "serving.pdf")
    plt.close(fig)
    report += [
        "",
        "![Serving curves](serving.png)",
        "",
        "Historical and fresh measurements are kept separate. These curves are finite-trace",
        "results, not an infinite-horizon stability guarantee. Transfer duration includes",
        "queueing and polling; it is not isolated NVLink wire time.",
    ]
    (OUT / "results.md").write_text("\n".join(report) + "\n")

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
    fig.savefig(OUT / "decode.pdf")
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
    fig.savefig(OUT / "prefill.pdf")
    plt.close(fig)
    print(f"Wrote {len(rows)} serving measurements and figures to {OUT}")


if __name__ == "__main__":
    main()
