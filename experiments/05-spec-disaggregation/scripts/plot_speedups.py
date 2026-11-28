"""Compare the measured Jan placement matrix with frozen greedy on the same four chips."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

from experiment_paths import RESULTS, RUNS, input_path
from plot_measured import CASES, COLS, HERE, N, ROLES, SCHEDULER, placement, records
from score import summarize, write_table


def signature(row):
    return row["workload"], row["architecture"], row["slots"]


def supplemental_records(path):
    if path.suffix != ".zip":
        for _, row in records([path]):
            yield row
        return
    with zipfile.ZipFile(path) as archive:
        for run in json.loads(archive.read("manifest.json"))["runs"]:
            source = run["source_file"]
            raw = gzip.decompress(archive.read(f"jobs/{source}/raw.jsonl.gz"))
            if hashlib.sha256(raw).hexdigest() != run["raw_sha256"]:
                raise ValueError(f"Corrupt greedy recording for {source}")
            for row in map(json.loads, raw.splitlines()):
                yield {**row, "source_file": source}


def greedy_controls(extra):
    groups, sources = defaultdict(list), {}
    for _, row in records([RUNS / "verification/ablations.jsonl.gz"]):
        if row["mode"] == "ar" and row["architecture"] in ("direct", "split-draft"):
            key = signature(row)
            groups[key].append(row)
            sources[key] = "ablations.jsonl.gz/" + row["source_file"]
    with zipfile.ZipFile(RUNS / "verification/block-serving.zip") as archive:
        for item in csv.DictReader(io.TextIOWrapper(archive.open("scores.csv"))):
            key = item["workload"], item["layout"], item["slots"]
            if key in groups or (item["mode"], item["verifier"]) != ("ar", "frozen"):
                continue
            with gzip.open(archive.open(item["source"]), "rt") as raw:
                groups[key] = [
                    r
                    for r in map(json.loads, raw)
                    if r["mode"] == "ar" and signature(r) == key
                ]
            sources[key] = "block-serving.zip/" + item["source"]
    if extra.is_file():
        original = set(groups)
        for row in supplemental_records(extra):
            key = signature(row)
            if row["mode"] != "ar" or key in original:
                raise ValueError(f"Unexpected extra control for {key}")
            groups[key].append(row)
            sources[key] = extra.name + "/" + row["source_file"]
    return groups, sources


def paired_repeats(path):
    results = {}
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for run in json.loads(archive.read("manifest.json")).get(
                "paired_repeats", []
            ):
                score = json.loads(
                    archive.read("repeats/" + run["source_file"] + "/score.json")
                )
                ar, mode, repeated, ar_last = score["order"]
                assert ar == ar_last == "ar" and mode == repeated
                assert len(score["pairs"]) == 2 and score["pairs"] == run["pairs"]
                key = score["workload"], score["layout"], score["slots"], mode
                assert key not in results
                results[key] = [p for p in score["pairs"] if p["eligible"]]
    return results


def bounds(rows, p):
    score, frontier = summarize(rows, p["ttft"], p["tpot"])
    first = min(frontier)
    per_token = min(frontier, key=lambda pair: pair[::-1])
    first_bound, token_bound = score["joint90_ttft_ms"], score["joint90_tpot_ms"]
    passing = [
        str(r["rid"])
        for r in rows
        if r["ttft_ms"] <= first_bound and r["tpot_ms"] <= token_bound
    ]
    assert len(passing) == score["pair_passes"] >= 9
    return dict(
        min_ttft_ms=first[0],
        ttft_companion_tpot_ms=first[1],
        min_tpot_ms=per_token[1],
        tpot_companion_ttft_ms=per_token[0],
        balanced_ttft_ms=first_bound,
        balanced_tpot_ms=token_bound,
        balanced_passing_request_ids=" ".join(passing),
        fixed_slo_passes=score["slo_passes"],
    )


def ordered(rows):
    rows = sorted(rows, key=lambda r: r["rid"])
    if [r["rid"] for r in rows] != list(range(N)):
        raise ValueError("Incomplete or repeated measured requests")
    for r in rows:
        p = CASES[r["workload"]]
        assert r["run_kind"] == "physical-serving" and r["scheduler"] == SCHEDULER
        assert (r["trace_n"], r["batch_size"], r["seed"]) == (N, 1, 1234 + r["rid"])
        assert (r["isl"], r["osl"], len(r["token_ids"])) == (
            p["isl"],
            p["osl"],
            p["osl"],
        )
        assert r["role_chip_ids"][::3] == [
            r["rid"] % 2 if r["architecture"] == "direct" else 0,
            3,
        ]
        assert math.isclose(r["ttft_ms"], r["first_ms"] - r["due_ms"], abs_tol=0.001)
        assert math.isclose(
            r["tpot_ms"], (r["last_ms"] - r["first_ms"]) / (p["osl"] - 1), abs_tol=0.001
        )
    return rows


def compare(extra):
    controls, sources = greedy_controls(extra)
    repeats = paired_repeats(extra)
    matrix = defaultdict(list)
    for _, row in records([RUNS / "token-audits/measured-requests.jsonl.gz"]):
        matrix[(*signature(row), row["mode"])].append(row)
    with (RESULTS / "token-audits/measured-placement-serving.csv").open() as f:
        published = {(*signature(r), r["mode"].lower()): r for r in csv.DictReader(f)}
    for w, p in CASES.items():
        for role in ROLES:
            for col in COLS:
                arch, slots = placement(role, col)
                key = w, arch, slots
                ar = ordered(controls[key]) if key in controls else []
                for mode in ("sd", "ssd"):
                    sk = (*key, mode)
                    rs = ordered(matrix[sk])
                    assert all(r.get("draft_depth", 4) == 4 for r in rs)
                    spec = bounds(rs, p)
                    for m in ("min_ttft_ms", "min_tpot_ms"):
                        assert math.isclose(
                            spec[m], float(published[sk][m]), abs_tol=0.0001
                        )
                    matches = 0
                    for r, b in zip(rs, ar):
                        fields = (
                            "seed",
                            "target_revision",
                            "target_kv_bytes",
                            "coordinator_hardware",
                            "cross_host_transport",
                        )
                        assert all(r.get(f) == b.get(f) for f in fields)
                        assert (
                            b["proposed"]
                            == b["accepted"]
                            == b["draft_kv_bytes"]
                            == b["draft_depth"]
                            == 0
                        )
                        assert math.isclose(r["due_ms"], b["due_ms"], abs_tol=0.0001)
                        matches += r["token_ids"] == b["token_ids"]
                    greedy = bounds(ar, p) if ar else {}
                    status = (
                        "no measured baseline"
                        if not ar
                        else ("measured" if matches == N else "token mismatch")
                    )
                    native = int(published[sk]["native_token_matches"])
                    greedy_native = sum(b["matches_reference"] for b in ar)
                    if status == "measured":
                        assert native == greedy_native
                    result = dict(
                        workload=w,
                        target_prefill_draft_decode_verify=role,
                        draft_prefill=col,
                        architecture=arch,
                        slots=slots,
                        mode=mode.upper(),
                        status=status,
                        greedy_source_file=sources.get(key, ""),
                        mode_matches_greedy=matches if ar else "",
                        offered=N,
                        native_greedy_matches=native,
                        greedy_standalone_matches=greedy_native if ar else "",
                        shared_passing_requests=len(
                            set(spec["balanced_passing_request_ids"].split())
                            & set(greedy["balanced_passing_request_ids"].split())
                        )
                        if ar
                        else "",
                    )
                    for name, value in spec.items():
                        result["mode_" + name] = value
                        result["greedy_" + name] = greedy.get(name, "")
                    for metric in ("ttft", "tpot"):
                        for prefix, attr in (("", "min_"), ("balanced_", "balanced_")):
                            name = attr + metric + "_ms"
                            result[prefix + metric + "_speedup"] = (
                                greedy[name] / spec[name]
                                if status == "measured"
                                else ""
                            )
                        paired = [r[metric + "_speedup"] for r in repeats.get(sk, [])]
                        result["repeat_" + metric + "_speedups"] = " ".join(
                            f"{v:.6f}" for v in paired
                        )
                        result[metric + "_win_lost_in_both_repeats"] = (
                            status == "measured"
                            and result["balanced_" + metric + "_speedup"] > 1
                            and len(paired) == 2
                            and max(paired) <= 1
                        )
                    yield result


def plot(rows, metric, path):
    low, high = 0.1, 1.5
    colors = [
        (0.1, "#813635"),
        (0.30, "#be6048"),
        (0.55, "#e59b72"),
        (0.78, "#f3cdac"),
        (1, "#faf7f2"),
        (1.25, "#8bc6b9"),
        (1.5, "#227f77"),
    ]
    cmap = LinearSegmentedColormap.from_list(
        "speedup", [((v - low) / (high - low), c) for v, c in colors]
    )
    norm = Normalize(low, high, clip=True)
    index = {
        (
            r["workload"],
            r["target_prefill_draft_decode_verify"],
            r["draft_prefill"],
            r["mode"],
        ): r
        for r in rows
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 7))
    fig.subplots_adjust(left=0.114, right=0.98, top=0.685, bottom=0.205, wspace=0.1)
    fig.text(
        0.03,
        0.93,
        metric.upper() + " speedup over frozen greedy",
        fontsize=23,
        weight="bold",
    )
    fig.text(
        0.03,
        0.87,
        "90% joint attainment   ·   Frozen greedy latency ÷ speculative latency   ·   Above 1× is faster",
        fontsize=12,
    )
    for ax, (w, p) in zip(axes, CASES.items()):
        ax.set(xlim=(0, 6), ylim=(8, 0))
        ax.axis("off")
        ax.text(
            0,
            1.18,
            f"{w}   {p['isl']:,} in / {p['osl']:,} out",
            transform=ax.transAxes,
            fontsize=15,
            weight="bold",
        )
        for j, col in enumerate(COLS):
            ax.text(
                (2 * j + 1) / 6,
                1.09,
                "Whole drafter" if j == 0 else col,
                transform=ax.transAxes,
                ha="center",
                weight="semibold",
            )
            for off, mode in enumerate(("SD", "SSD")):
                x = 2 * j + off
                ax.text(
                    (x + 0.5) / 6,
                    1.025,
                    mode,
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=9.5,
                )
                for i, role in enumerate(ROLES):
                    r = index[w, role, col, mode]
                    value = r["balanced_" + metric + "_speedup"]
                    face = cmap(norm(value)) if value != "" else "#e3e7eb"
                    label = (
                        f"{value:.2f}"
                        if value != ""
                        else ("†" if r["status"] == "token mismatch" else "—")
                    )
                    if value != "" and int(r["native_greedy_matches"]) < N:
                        label += "*"
                    if r[metric + "_win_lost_in_both_repeats"]:
                        label += "‡"
                    ax.add_patch(
                        Rectangle((x, i), 1, 1, facecolor=face, edgecolor="white")
                    )
                    ax.text(
                        x + 0.5,
                        i + 0.5,
                        label,
                        ha="center",
                        va="center",
                        color="white" if value != "" and value < 0.32 else "#253747",
                    )
        if ax is axes[0]:
            for i, role in enumerate(ROLES):
                ax.text(-0.15, i + 0.5, " / ".join(role), ha="right", va="center")
            ax.text(
                -0.025,
                1.09,
                "Target prefill /",
                ha="right",
                transform=ax.transAxes,
                fontsize=9,
            )
            ax.text(
                -0.025,
                1.025,
                "draft decode / verify",
                ha="right",
                transform=ax.transAxes,
                fontsize=9,
            )
        for x in (2, 4):
            ax.plot([x, x], [0, 8], color="white", lw=3)
    cax = fig.add_axes([0.114, 0.125, 0.38, 0.02])
    ratios = [
        r["balanced_" + metric + "_speedup"] for r in rows if r["status"] == "measured"
    ]
    below, above = any(v < low for v in ratios), any(v > high for v in ratios)
    extension = {
        (False, False): "neither",
        (True, False): "min",
        (False, True): "max",
        (True, True): "both",
    }
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        extend=extension[below, above],
    )
    ticks = [0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5]
    cb.set_ticks(ticks, labels=[f"{v:g}×" for v in ticks])
    cax.axvline(1, color="#263e4a", lw=2)
    cb.outline.set_visible(False)
    notes = []
    if any(r["status"] == "no measured baseline" for r in rows):
        notes.append("— Missing baseline")
    if any(r["status"] == "token mismatch" for r in rows):
        notes.append("† Placement token mismatch")
    if any(
        r["status"] == "measured" and int(r["native_greedy_matches"]) < N for r in rows
    ):
        notes.append("* Differs from standalone greedy")
    if any(r[metric + "_win_lost_in_both_repeats"] for r in rows):
        notes.append("‡ Win lost in both paired repeats")
    fig.text(0.54, 0.128, "   ".join(notes), fontsize=9)
    fig.text(
        0.114,
        0.034,
        "G = A100 GPU     T = v6e TPU     ·     K = 4, first ten arrivals     ·     Both charts use the same balanced threshold pair for each run (9/10 jointly).",
        fontsize=10,
    )
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=input_path, default=RUNS / "serving/placement-greedy.zip")
    parser.add_argument("--out", type=Path, help="Write both scores and figures to this directory.")
    args = parser.parse_args()
    result = list(compare(args.controls))
    data_dir = args.out or RESULTS / "serving"
    figure_dir = args.out or HERE / "figures" / "serving"
    data_dir.mkdir(exist_ok=True, parents=True)
    write_table(data_dir / "placement-greedy-speedups.csv", result)
    for name in ("ttft", "tpot"):
        plot(result, name, figure_dir / f"placement-speedup-{name}.png")
