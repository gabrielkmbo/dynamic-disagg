"""Run Andrew's clock-adjusted workers across the bandwidth grid and score Jan's traces."""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import fmean
from zipfile import ZIP_DEFLATED, ZipFile

# Start with 100 Gb/s and cover the endpoints and calculator crossovers early.
SPEEDS = (100, 200, 0.5, 3.7, 48, 6, 25, 10, 50, 1, 70, 3, 40, 2, 5, 15, 20, 30, 4, 42, 3.5, 44, 3.6, 46)
STARTUP_MS = 0.05


def job_name(w, speed):
    return f"sim-bandwidth-{speed:g}-{w}"


def launch(runtime):
    """Use the same as-run launchers archived in zone-transport.zip."""
    import fcntl
    import subprocess
    import sys
    import time

    sys.path.insert(0, str(runtime.resolve()))
    from sim_driver import gpus, log, run, tpus

    with (runtime / "bandwidth.lock").open("a") as owner, (runtime / "lock").open("a") as devices:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_status = 0
        while True:
            pending = [
                (w, s)
                for s in SPEEDS
                for w in "ABC"
                if not (runtime / job_name(w, s) / "eligible.json").is_file()
            ]
            if not pending:
                log("bandwidth_finished", completed=len(SPEEDS) * 3)
                return
            with_device_lock = False
            try:
                fcntl.flock(devices, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with_device_lock = True
                cards = [i for i, (u, m, pids) in gpus().items() if not u and m <= 128 and not pids]
                chips = tpus() if len(cards) >= 2 else []
                for w, speed in pending:
                    nd = 3 if w == "A" else 2
                    if len(cards) >= nd and len(chips) >= 4 - nd:
                        run(
                            w,
                            "bandwidth",
                            f"{speed:g}",
                            {"gbps": speed, "ms": STARTUP_MS},
                            cards[:nd],
                            chips[: 4 - nd],
                        )
                        break
                else:
                    if time.monotonic() - last_status >= 120:
                        log("waiting_for_devices", free_gpus=cards, pending=len(pending))
                        last_status = time.monotonic()
            except BlockingIOError:
                pass
            except (InterruptedError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                log("retry_device_check", error=str(exc))
            finally:
                if with_device_lock:
                    fcntl.flock(devices, fcntl.LOCK_UN)
            time.sleep(10)


def compact(attempt, receipt, w, speed):
    """Keep the source hash and the per-request measurements needed to reproduce the score."""
    digest = hashlib.sha256()
    points = []
    first_gaps = []
    origins = []
    with (attempt / "requests.jsonl").open("rb") as source:
        header_line = next(source)
        digest.update(header_line)
        header = json.loads(header_line)
        cfg = header["config"]
        nd = 3 if w == "A" else 2
        isl, osl = {"A": (576, 1472), "B": (1728, 320), "C": (1984, 64)}[w]
        if (
            cfg["workload"] != w
            or cfg["prefill_ranks"] != list(range(nd, 4))
            or cfg["decode_ranks"] != list(range(nd))
            or cfg["arrivals"] != "poisson"
            or cfg["sim"]["inter"] != {"bandwidth_gbps": speed, "latency_s": STARTUP_MS / 1000}
            or cfg["sim"]["hosts"] != {str(i): "remote" for i in range(nd, 4)}
            or cfg["sim"]["lead_s"] != 0.1
            or cfg["sim"]["lag_s"] != 0.04
            or cfg["max_slots"] != 64
            or cfg["engine"] != "flash2"
        ):
            raise ValueError(f"unmatched simulator configuration: {attempt}")
        rng = random.Random(cfg["seed"])
        elapsed = 0.0
        for i, line in enumerate(source):
            digest.update(line)
            r = json.loads(line)
            ts = r["token_times"]
            if (
                r["rid"] != i
                or (r["prompt_len"], r["output_len"]) != (isl, osl)
                or len(r["tokens"]) != osl
                or len(ts) != osl
                or ts != sorted(ts)
                or (r["decode_rank"], r["prefill_rank"]) != (i % nd, nd + i % (4 - nd))
            ):
                raise ValueError(f"unmatched request {i}: {attempt}")
            ttft = ts[0] - r["arrival_t"]
            tpot = (ts[-1] - ts[0]) / (osl - 1)
            if not math.isclose(ttft, r["ttft"]) or not math.isclose(tpot, r["tpot"]):
                raise ValueError(f"latency does not match token timestamps: {attempt} request {i}")
            elapsed += rng.expovariate(cfg["rate"])
            origins.append(r["arrival_t"] - elapsed)
            points.append((i, 1000 * ttft, 1000 * tpot))
            first_gaps.append(1000 * (ts[1] - ts[0]))
    n = len(points)
    if (
        digest.hexdigest() != receipt["requests_sha256"]
        or n != receipt["n"]
        or n != header["summary"]["n_completed"]
        or n != cfg["n_requests"]
        or max(origins) - min(origins) > 1e-5
    ):
        raise ValueError(f"incomplete source, altered arrivals or invalid SHA-256: {attempt}")
    return {"config": cfg, "receipt": receipt, "requests": points, "first_gap_ms": first_gaps}


def pack(runtime, target, partial):
    # Avoid rereading hundreds of MB of immutable source logs during progress checks.
    previous = {}
    if target.is_file():
        with ZipFile(target) as archive:
            previous = {k: archive.read(k) for k in archive.namelist()}
    entries = {}
    for speed in sorted(SPEEDS):
        for w in "ABC":
            group = runtime / job_name(w, speed)
            marker = group / "eligible.json"
            if not marker.is_file():
                if partial:
                    continue
                raise ValueError(f"missing {group.name}")
            receipt = json.loads(marker.read_text())
            attempt = group / Path(receipt["attempt"]).name
            if (
                receipt["name"] != group.name
                or json.loads((attempt / "eligible.json").read_text()) != receipt
            ):
                raise ValueError(f"inconsistent run receipts: {group}")
            key = f"{w}-{speed:g}.json"
            saved = json.loads(previous[key]) if key in previous else {}
            if saved.get("receipt") == receipt and "first_gap_ms" in saved:
                entries[key] = previous[key]
            else:
                entries[key] = json.dumps(compact(attempt, receipt, w, speed), separators=(",", ":")).encode()
    if entries != previous or not target.is_file():
        temp = target.with_suffix(".tmp")
        with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
            for name, record in entries.items():
                archive.writestr(name, record)
        temp.replace(target)
    print(f"{len(entries)}/{3 * len(SPEEDS)} verified traces")


def scores(bundle, partial):
    from experiment_paths import RESULTS
    from pd_replay import MODEL_REVISION
    from zone_transport import Link, compare, presets

    cases = presets()
    with (RESULTS / "communication/physical-pd-scores.csv").open() as source:
        baselines = {r["workload"]: r for r in csv.DictReader(source) if r["arm"] == "native"}
    rows = []
    with ZipFile(bundle) as z:
        for w, p in cases.items():
            base = baselines[w]
            bounds = {k: float(base[k]) for k in ("joint90_ttft_ms", "joint90_tpot_ms")}
            for speed in sorted(SPEEDS):
                key = f"{w}-{speed:g}.json"
                if partial and key not in z.namelist():
                    continue
                item = json.loads(z.read(key))
                cfg, receipt = item["config"], item["receipt"]
                if (
                    cfg["trace_sha256"] != base["trace_sha256"]
                    or cfg["source_sha256"] != base["native_engine_source_sha256"]
                    or cfg["model_revision"] != MODEL_REVISION
                    or cfg["workload"] != w
                    or receipt["name"] != job_name(w, speed)
                    or cfg["rate"] != p["rate"]
                    or cfg["seed"] != p["seed"]
                    or receipt["n"] != p["n"]
                    or cfg["sim"]["inter"] != {"bandwidth_gbps": speed, "latency_s": STARTUP_MS / 1000}
                ):
                    raise ValueError(f"unmatched control: {key}")
                points = [dict(rid=i, ttft_ms=t, tpot_ms=d) for i, t, d in item["requests"]]
                result = compare(w, "local", "fabric", "live", points, bounds, Link(speed, STARTUP_MS / 1000))
                first = item.get("first_gap_ms")
                # TPOT averages every gap, including the KV handoff before the second token.
                later = (
                    fmean(
                        (d["tpot_ms"] * (p["osl"] - 1) - gap) / (p["osl"] - 2)
                        for d, gap in zip(points, first, strict=True)
                    )
                    if first is not None
                    else ""
                )
                keep = (
                    "offered",
                    "completed",
                    "below_both",
                    "win",
                    "native_ttft_ms",
                    "native_tpot_ms",
                    "joint90_ttft_ms",
                    "joint90_tpot_ms",
                    "pair_passes",
                    "slo_passes",
                    "slo_pct",
                    "min90_ttft_ms",
                    "companion_tpot_ms",
                    "min90_tpot_ms",
                    "companion_ttft_ms",
                )
                rows.append(
                    dict(
                        workload=w,
                        bandwidth_gbps=speed,
                        below_ttft=sum(t["ttft_ms"] < result["native_ttft_ms"] for t in points),
                        below_tpot=sum(t["tpot_ms"] < result["native_tpot_ms"] for t in points),
                        **{k: result[k] for k in keep},
                        mean_first_gap_ms=fmean(first) if first is not None else "",
                        mean_later_gap_ms=later,
                        late_messages=json.dumps(cfg["sim"]["late"]),
                        raw_sha256=receipt["requests_sha256"],
                    )
                )
    return rows


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    speeds = sorted(SPEEDS)
    by = {(r["workload"], r["bandwidth_gbps"]): r for r in rows}
    fig = plt.figure(figsize=(14, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[2.5, 1.35])
    fig.suptitle("TPU prefill + A100 decode versus the measured all-A100 split", fontsize=18, weight="bold")
    cmap = LinearSegmentedColormap.from_list("covered", ["#faf4e9", "#edceab", "#bcd3ce", "#447d77"])
    for j, (w, title) in enumerate(
        zip("ABC", ("576 in / 1,472 out", "1,728 in / 320 out", "1,984 in / 64 out"))
    ):
        ax = fig.add_subplot(grid[0, j])
        ax.axhline(1, ls="--", lw=1, color="#595959")
        for metric, color, marker in (("ttft", "#08796c", "o"), ("tpot", "#ad5928", "s")):
            ratios = []
            for s in speeds:
                r = by.get((w, s))
                ratios.append(r[f"native_{metric}_ms"] / r[f"joint90_{metric}_ms"] if r else math.nan)
            ax.plot(speeds, ratios, marker=marker, ms=3.6, color=color, label=metric.upper(), lw=1.1)
        ax.set(
            xscale="log",
            yscale="log",
            title=f"{w}    {title}",
            xlabel="Gb/s per active KV transfer",
            xticks=[0.5, 2, 10, 50, 100, 200],
        )
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlim(0.45, 225)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.set_ylabel("All-A100 / mixed latency\nAbove 1× favors mixed")
            ax.legend(frameon=False)
    ax = fig.add_subplot(grid[1, :])
    for y, w in enumerate("ABC"):
        for x, s in enumerate(speeds):
            r = by.get((w, s))
            pct = 100 * r["below_both"] / r["offered"] if r else None
            win = r and r["win"]
            ax.add_patch(
                Rectangle(
                    (x - 0.48, y - 0.47),
                    0.96,
                    0.94,
                    facecolor=cmap(pct / 100) if r else "#f0f0ef",
                    edgecolor="#003831" if win else "none",
                    linewidth=2.1,
                )
            )
            ax.text(
                x,
                y,
                f"{pct:.1f}" if r else "—",
                ha="center",
                va="center",
                fontsize=8.7,
                weight="bold" if win else "normal",
                color="white" if pct and pct >= 90 else "#18342f",
            )
    ax.set(
        xlim=(-0.5, len(speeds) - 0.5),
        ylim=(2.5, -0.5),
        xticks=range(len(speeds)),
        xticklabels=[f"{s:g}" for s in speeds],
        yticks=range(3),
        yticklabels=list("ABC"),
        xlabel="Simulated bandwidth per active transfer (Gb/s), 50 µs one-way startup",
    )
    ax.set_title("Requests strictly below both all-A100 bounds (%)  ·  outlined cells reach 90%", pad=9)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.get_xticklabels()[speeds.index(100)].set_weight("bold")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_100(bundle, rows, path):
    """Show how far individual requests fall on either side of the two bounds."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    references = {r["workload"]: r for r in rows if r["bandwidth_gbps"] == 100}
    if len(references) != 3:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.17, wspace=0.3)
    fig.suptitle("Which requests beat all-A100 at 100 Gb/s?", y=0.98, fontsize=17, weight="bold")
    fig.text(
        0.5,
        0.86,
        "Green requests beat both dashed bounds. Andrew’s simulator models 100 Gb/s per active KV handoff.",
        ha="center",
        fontsize=10,
    )
    with ZipFile(bundle) as z:
        for ax, w in zip(axes, "ABC"):
            r = references[w]
            points = json.loads(z.read(f"{w}-100.json"))["requests"]
            t, d = r["native_ttft_ms"], r["native_tpot_ms"]
            ax.axvline(t, ls="--", lw=1, color="#626c71")
            ax.axhline(d, ls="--", lw=1, color="#626c71")
            for won, color in ((False, "#b96737"), (True, "#15796a")):
                group = [(x, y) for _, x, y in points if (x < t and y < d) == won]
                if group:
                    ax.scatter(*zip(*group), c=color, s=10, alpha=0.65, edgecolors="none")
            ax.set(
                xscale="log",
                xlabel="TTFT (ms, log scale)",
                title=f"{w}     {r['below_both']:,}/{r['offered']:,} below both",
            )
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(
                FuncFormatter(lambda x, _: f"{x:g}" if x in (50, 60, 200, 300) else "")
            )
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("TPOT (ms/token)")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--launch", type=Path, metavar="AS_RUN_DIR")
    modes.add_argument("--pack", type=Path, metavar="AS_RUN_DIR")
    modes.add_argument("--score", type=Path, metavar="ARCHIVE")
    parser.add_argument("--out", type=Path, help="Archive for --pack, figure and CSV directory for --score")
    parser.add_argument("--partial", action="store_true", help="Allow missing runs in a progress snapshot")
    args = parser.parse_args()
    if args.launch:
        launch(args.launch)
    elif args.pack:
        pack(args.pack, args.out or Path(__file__).with_name("live-bandwidth.zip"), args.partial)
    else:
        from experiment_paths import communication_outputs, input_path
        from score import write_table

        archive = input_path(args.score)
        rows = scores(archive, args.partial)
        if rows:
            tables, figures = communication_outputs(args.out)
            write_table(tables / "live-bandwidth.csv", rows)
            plot(rows, figures / "live-bandwidth.png")
            plot_100(archive, rows, figures / "live-bandwidth-100.png")
        print(f"{len(rows)}/{len(SPEEDS) * 3} scored traces")
