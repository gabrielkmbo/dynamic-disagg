"""Score a matched serving run and plot the measured and simulated Jan controls.

From this directory run:
  python plot_physical_pd.py score A physical path/to/requests.jsonl path/to/summary.csv
  python plot_physical_pd.py plot path/to/summary-directory path/to/comparison.png
  python plot_physical_pd.py rebuild
"""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiment_paths import RESULTS, RUNS, input_path
from score import HERE, presets, summarize, write_table


def score(workload, arm, raw, output):
    p = presets()[workload]
    with raw.open() as f:
        header = json.loads(next(f))
        config = header["config"]
        records = [json.loads(line) for line in f]
    count = p["n"]
    pf = 1 if workload == "A" else 2
    with gzip.open(RUNS / "communication/pd-profiles.json.gz", "rt") as f:
        expected_hash = json.load(f)[workload]["tpu"]["prefill"]["header"]["trace_sha256"]
    if (
        config["prefill_ranks"] != list(range(pf))
        or config["decode_ranks"] != list(range(pf, 4))
        or config["seed"] != 1234
        or config["max_slots"] != 64
        or config["rate"] != p["rate"]
        or config["model_revision"] != "b968826d9c46dd6066d109eabc6255188de91218"
        or config["trace_sha256"] != expected_hash
        or config["workload"] != workload
        or "sim" in config
        or header["summary"]["n_completed"] != count
        or len(records) != count
    ):
        raise ValueError(f"unmatched control or incomplete trace: {raw}")
    expected = {
        "native": None,
        "physical": "real BF16 KV over SSH/TCP",
        "direct": "real BF16 KV over direct TCP",
    }
    physical = arm != "native"
    if config.get("transport") != expected[arm] or (arm == "native" and config.get("engine") != "flash2"):
        raise ValueError("measurement arm does not match the source transport")
    receipts = {}
    if physical:
        for path in raw.parent.glob("kv-*.jsonl"):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r["rid"] in receipts or len(bytes.fromhex(r["sha256"])) != 32:
                    raise ValueError(f"invalid physical KV receipt: {line}")
                receipts[r["rid"]] = r["bytes"]
        if set(receipts) != set(range(count)):
            raise ValueError("missing physical KV receipts")
    points = []
    rng = random.Random(p["seed"])
    expected_arrival = 0.0
    origins = []
    for i, r in enumerate(records):
        times, ids = r["token_times"], r["tokens"]
        if (
            r["rid"] != i
            or r["prompt_len"] != p["isl"]
            or r["output_len"] != p["osl"]
            or len(ids) != len(times)
            or len(times) != p["osl"]
            or times != sorted(times)
            or (physical and receipts[i] != 147456 * p["isl"])
        ):
            raise ValueError(f"invalid completed request {i}")
        expected_arrival += rng.expovariate(p["rate"])
        origins.append(r["arrival_t"] - expected_arrival)
        points.append(
            dict(
                rid=i,
                ttft_ms=1000 * (times[0] - r["arrival_t"]),
                tpot_ms=1000 * (times[-1] - times[0]) / (len(times) - 1),
            )
        )
    result, frontier = summarize(points, p["ttft"], p["tpot"])
    # The native driver timestamps actual dispatch on these Poisson traces.
    # Recover the start time robustly and disclose the observed arrival jitter.
    origin = median(origins)
    max_jitter_ms = 1000 * max(abs(x - origin) for x in origins)

    def median_ms(end, start):
        return 1000 * median(r[end] - r[start] for r in records)

    transfer_span = max(r["transfer_end_t"] for r in records) - min(r["transfer_start_t"] for r in records)
    summary = dict(
        workload=workload,
        arm=arm,
        trace_sha256=config["trace_sha256"],
        source_sha256=sha256(raw.read_bytes()).hexdigest(),
        native_engine_source_sha256=config.get("source_sha256", ""),
        max_arrival_jitter_ms=max_jitter_ms,
        kv_verified_bytes=sum(receipts.values()),
        measured_kv_gbps=8 * sum(receipts.values()) / transfer_span / 1e9 if physical else "",
        prefill_queue_p50_ms=median_ms("prefill_start_t", "arrival_t"),
        prefill_compute_p50_ms=median_ms("prefill_end_t", "prefill_start_t"),
        handoff_p50_ms=median_ms("transfer_end_t", "transfer_start_t"),
        **result,
    )
    write_table(output, [summary])
    return summary, [r["tokens"] for r in records], frontier, points


def simulation():
    with (RESULTS / "communication/pd-scores.csv").open() as f:
        return {
            r["workload"]: r
            for r in csv.DictReader(f)
            if (r["prefill"], r["decode"], r["link"]) == ("tpu", "gpu", "fabric100")
        }


def rebuild(archive, output=None):
    """Rescore all six raw runs, compare tokens by request ID, and regenerate the plot."""
    figure_dir = output or HERE / "figures" / "communication"
    output = output or RESULTS / "communication"
    output.mkdir(parents=True, exist_ok=True)
    simulated = simulation()
    simulated_frontiers = {w: [] for w in "ABC"}
    with gzip.open(RESULTS / "communication/pd-frontiers.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if (r["prefill"], r["decode"], r["link"]) == ("tpu", "gpu", "fabric100"):
                simulated_frontiers[r["workload"]].append((float(r["ttft_ms"]), float(r["tpot_ms"])))
    rows = []
    with ZipFile(archive) as bundle, TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for w in "ABC":
            tokens = {}
            frontiers = {"simulated": simulated_frontiers[w]}
            points = {}
            for arm in ("native", "physical"):
                name = f"{arm}-{w}"
                dest = folder / name
                dest.mkdir()
                files = ["requests.jsonl"]
                if arm == "physical":
                    files += [f"kv-{d}.jsonl" for d in range(1 if w == "A" else 2, 4)]
                for file in files:
                    (dest / file).write_bytes(bundle.read(f"{name}/{file}"))
                summary, tokens[arm], frontiers[arm], points[arm] = score(
                    w, arm, dest / "requests.jsonl", folder / f"{w}.{arm}.summary.csv"
                )
                rows.append(dict(**summary, matching_full_outputs="", matching_first_tokens=""))
            pairs = list(zip(tokens["native"], tokens["physical"], strict=True))
            rows[-1].update(
                matching_full_outputs=sum(a == b for a, b in pairs),
                matching_first_tokens=sum(a[0] == b[0] for a, b in pairs),
            )
            row = {key: simulated[w].get(key, "") for key in rows[-1]}
            row.update(workload=w, arm="simulated", handoff_p50_ms=simulated[w]["observed_handoff_p50_ms"])
            rows.append(row)
            ttft, tpot = (rows[-3][f"joint90_{k}_ms"] for k in ("ttft", "tpot"))
            for r in rows[-3:]:
                arm = r["arm"]
                curve = frontiers[arm]
                r["can_meet_native_joint90_pair"] = int(any(a <= ttft and b <= tpot for a, b in curve))
                r["min_ttft_ms_at_native_tpot"] = min((a for a, b in curve if b <= tpot), default="")
                r["min_tpot_ms_at_native_ttft"] = min((b for a, b in curve if a <= ttft), default="")
                r["passing_native_pair"] = (
                    sum(p["ttft_ms"] <= ttft and p["tpot_ms"] <= tpot for p in points[arm])
                    if arm in points
                    else ""
                )
        sources = {r["native_engine_source_sha256"] for r in rows if r["arm"] == "native"}
        if len(sources) != 1 or not all(sources):
            raise ValueError("all three native controls must use one frozen source revision")
        write_table(output / "physical-pd-scores.csv", rows)
        draw(folder, figure_dir / "physical-pd.png")


def draw(folder, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    points = {(w, "simulated"): row for w, row in simulation().items()}
    for path in sorted(folder.glob("*.summary.csv")):
        with path.open() as f:
            (row,) = csv.DictReader(f)
        key = (row["workload"], row["arm"])
        if key in points:
            raise ValueError(f"duplicate score {key}")
        points[key] = row
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.23, left=0.08, right=0.98, wspace=0.20)
    definitions = [
        ("native", "All A100 · measured", "#315772", "o"),
        ("physical", "v6e → A100 · real VM link", "#087665", "s"),
        ("simulated", "v6e → A100 · simulated 100 Gb/s", "#ad5a30", "D"),
    ]
    complete = sum((w, arm) in points for w in "ABC" for arm in ("native", "physical"))
    for ax, metric, title in zip(
        axes, ("joint90_ttft_ms", "joint90_tpot_ms"), ("Time to first token", "Time per output token")
    ):
        values = [float(r[metric]) for r in points.values()]
        use_log = max(values) > 5 * min(values)
        for k, (arm, label, color, marker) in enumerate(definitions):
            for i, w in enumerate("ABC"):
                x = i + (k - 1) * 0.23
                if (w, arm) not in points:
                    ax.text(
                        x,
                        0.045,
                        "pending",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        fontsize=8,
                        rotation=30,
                        color="#61727a",
                    )
                    continue
                value = float(points[w, arm][metric])
                ax.scatter(
                    x,
                    value,
                    marker=marker,
                    edgecolor=color,
                    linewidths=1.7,
                    facecolor="white" if arm == "simulated" else color,
                    s=72,
                    zorder=3,
                )
                label_value = f"{value / 1000:,.1f} s" if value >= 1000 else f"{value:,.1f} ms"
                ax.annotate(
                    label_value,
                    (x, value),
                    xytext=(0, 9 if k != 1 else -17),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=color,
                )
        labels = []
        for w, split in zip("ABC", ("1P/3D", "2P/2D", "2P/2D")):
            if (w, "native") in points and (w, "physical") in points:
                ratio = float(points[w, "native"][metric]) / float(points[w, "physical"][metric])
                if ratio >= 1:
                    speedup = f"{ratio:,.2f}× faster"
                elif ratio > 0.01:
                    speedup = f"{1 / ratio:,.2f}× slower"
                else:
                    speedup = f"{1 / ratio:,.0f}× slower"
            else:
                speedup = "—"
            labels.append(f"{w} · {split}\n{speedup}")
        ax.set(
            yscale="log" if use_log else "linear",
            title=title,
            ylabel="Latency (log scale)" if use_log else "Milliseconds",
            xlim=(-0.52, 2.52),
            xticks=range(3),
            xticklabels=labels,
        )
        ax.margins(y=0.15 if use_log else 0.35)
        ax.grid(axis="y", which="major", alpha=0.15)
        if use_log:
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{v:g} ms" if v < 1000 else f"{v / 1000:g} s")
            )
        ax.spines[["right", "top"]].set_visible(False)
    for _, label, color, marker in definitions:
        axes[0].scatter(
            [],
            [],
            marker=marker,
            edgecolor=color,
            facecolor="white" if marker == "D" else color,
            label=label,
            s=65,
        )
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=3, frameon=False)
    fig.suptitle("TPU prefill and A100 decode on Jan’s full traces", fontsize=18, weight="bold", y=0.99)
    fig.text(
        0.5,
        0.925,
        "TTFT and TPOT jointly cover at least 90% of offered requests within each run.",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.09,
        "Ratios show how much faster or slower the real mixed run was than the measured all-A100 split.",
        ha="center",
        fontsize=10,
    )
    detail = "Poisson seed 1234   ·   A 900 requests at 5/s   ·   B 510 at 8.5/s   ·   C 690 at 11.5/s"
    if complete < 6:
        detail += f"   ·   {complete}/6 measurements complete"
    fig.text(0.5, 0.045, detail, ha="center", fontsize=10)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    scorer = sub.add_parser("score")
    scorer.add_argument("workload", choices=list("ABC"))
    scorer.add_argument("arm", choices=("native", "physical", "direct"))
    scorer.add_argument("raw", type=Path)
    scorer.add_argument("output", type=Path)
    plotter = sub.add_parser("plot")
    plotter.add_argument("folder", type=Path)
    plotter.add_argument("output", type=Path)
    replay = sub.add_parser("rebuild")
    replay.add_argument("--archive", type=input_path, default=RUNS / "communication/physical-pd.zip")
    replay.add_argument("--out", type=Path, help="Write both scores and figures to this directory.")
    args = ap.parse_args()
    if args.command == "score":
        score(args.workload, args.arm, args.raw, args.output)
    elif args.command == "plot":
        draw(args.folder, args.output)
    else:
        rebuild(args.archive, args.out)
