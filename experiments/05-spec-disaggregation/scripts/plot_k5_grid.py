"""Audit K=5 request streams and plot SD/SSD against greedy on each four-chip placement."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from experiment_paths import HERE, RESULTS, RUNS
from plot_measured import CASES, COLS, N, ROLES, arrival_trace, placement, references
from plot_speedups import bounds, ordered

ARCHIVES = RUNS / "verification"
TPU_PILOT = "0348cf4b9d780ed4c78b03158232220398d6f60ebb942121cf34757dd78d745a"
A100_LIBRARY = "547c3a53d53de51609907e0930adcf2f2fa346305f49de2f581368804aa48331"


def load_group(archive, directory, slots, receipt_path):
    def read(name):
        return archive.read(f"{directory}/{name}")

    def obj(name):
        return json.loads(read(name))

    receipt = json.loads(archive.read(receipt_path))
    assert (
        receipt["eligible"]
        and receipt["returncode"] == 0
        and not receipt["competing_gpu_pids"]
    )
    assert not receipt["probe_error"] and not receipt["timeout"]
    allocation = {}
    if "gpu_ownership" in receipt:
        ownership = receipt["gpu_ownership"]
        allocated = ownership["allocated_gpu_indices"]
        observed = set(ownership["observed_worker_indices"])
        samples = ownership["samples"]
        assert slots.endswith("T") and allocated == [0, 1, 2]
        assert ownership["excluded_gpu_index"] == 3 and not ownership["worker_on_gpu3_samples"]
        assert len(set(ownership["allocated_gpu_uuids"])) == len(allocated)
        assert {i for i, role in enumerate(slots) if role == "G"} <= observed <= set(allocated)
        assert samples > 0 and 0 <= ownership["samples_with_external_context_on_gpu3"] <= samples
        assert 0 <= ownership["excluded_gpu_max_util_pct"] <= 100
        allocation = dict(
            gpu_ownership_scope="A100s 0–2 exclusive; GPU 3 excluded",
            gpu3_external_context_samples=ownership["samples_with_external_context_on_gpu3"],
            gpu3_max_util_pct=ownership["excluded_gpu_max_util_pct"],
            gpu_ownership_samples=samples,
        )
    groups = defaultdict(list)
    if slots.endswith("T"):
        ownership = obj("vfio.json")
        assert not ownership["competing_pids"] and all(ownership["vfio_owned_samples"])
        data = gzip.decompress(read("raw.jsonl.gz"))
        score = obj("score.json")
        assert (
            hashlib.sha256(data).hexdigest() == score["raw_sha256"]
            and score["pilot_sha256"] == TPU_PILOT
        )
        for row in map(json.loads, data.splitlines()):
            if row["verification_arm"] == "candidate":
                assert (
                    row["verification_style"] == "grouped"
                    and row["grouped_stages"] == "H"
                )
                assert row["pilot_sha256"] == TPU_PILOT and row["mode"] in ("sd", "ssd")
                groups[row["mode"]].append(row)
            elif row["mode"] == "ar":
                assert row["verification_arm"] == "frozen"
                groups["ar"].append(row)
    else:
        candidate = obj("candidate.json")
        assert candidate["library_sha256"] == A100_LIBRARY
        for arm in ("sequential", "selected"):
            data = read(f"{arm}-raw.jsonl")
            dispatches = Counter()
            for row in map(json.loads, data.splitlines()):
                assert (
                    row["diagnostic_verifier"] == arm and row["diagnostic_depth"] == 5
                )
                for event in row["stage_events"]:
                    if event["op"] == "verify":
                        dispatches[row["mode"], row["rid"], len(event["inputs"])] += 1
                if arm == "selected":
                    assert row["projection_policy"] == candidate["policy"] and row[
                        "mode"
                    ] in ("sd", "ssd")
                    groups[row["mode"]].append(row)
                elif row["mode"] == "ar":
                    groups["ar"].append(row)
            assert dispatches == Counter(
                {
                    (i["mode"], i["rid"], i["width"]): i["calls"]
                    for i in obj(f"{arm}-dispatch.json")
                }
            )
            if set(slots) == {"G", "T"}:
                ownership = obj(arm + "-tpu.json")
                assert not ownership["competing_pids"] and all(
                    ownership["vfio_owned_samples"]
                )
    assert set(groups) == {"ar", "sd", "ssd"}
    return {k: ordered(v) for k, v in groups.items()}, allocation


def sources(directory):
    archives = [
        (
            ARCHIVES / "a100-verifier.zip",
            [
                (w, "direct", "GGGG", f"lt-serving/{w}", "lt-serving/receipt.json")
                for w in CASES
            ],
        )
    ]
    prior_tpu = [
        (w, layout, slots, f"loaded/{w}-{slots}-{layout}")
        for w, layout, slots in itertools.product(
            CASES, ("direct", "split-draft"), ("TTTT", "TTGT")
        )
    ]
    archives.append(
        (
            ARCHIVES / "tpu-verifier.zip",
            [(*k, k[-1] + "/receipt.json") for k in prior_tpu],
        )
    )
    for path in sorted(directory.glob("k5-grid-*.zip")):
        if path.name == "k5-grid-source.zip":
            continue
        with ZipFile(path) as z:
            entries = json.loads(z.read("manifest.json"))
            for e in entries:
                for name, digest in e["sha256"].items():
                    assert (
                        hashlib.sha256(z.read(e["path"] + "/" + name)).hexdigest()
                        == digest
                    )
        archives.append(
            (
                path,
                [
                    (
                        e["workload"],
                        e["layout"],
                        e["slots"],
                        e["path"],
                        e["path"] + "/receipt.json",
                    )
                    for e in entries
                ],
            )
        )
    seen = set()
    for path, items in archives:
        with ZipFile(path) as z:
            for w, layout, slots, folder, receipt in items:
                key = (w, layout, slots)
                if key in seen:
                    raise ValueError(f"Duplicate measured placement {key}")
                seen.add(key)
                yield (
                    key,
                    f"{path.name}/{folder}",
                    *load_group(z, folder, slots, receipt),
                )


def compare(key, raw, source, refs):
    w, layout, slots = key
    p = CASES[w]
    arrivals = arrival_trace(p)[:N]
    bounds_by_mode = {}
    for mode, group in raw.items():
        for i, row in enumerate(group):
            assert (
                row["workload"],
                row["architecture"],
                row["slots"],
                row["accelerator_count"],
            ) == (*key, 4)
            assert (
                row["target_revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
                and row["draft_revision"] == "c1899de289a04d12100db370d81485cdf75e47ca"
            )
            assert math.isclose(row["due_ms"], arrivals[i], abs_tol=0.001) and row[
                "draft_depth"
            ] == (0 if mode == "ar" else 5)
            prefill = i % 2 if layout == "direct" else 0
            roles = (
                [prefill, None, None, 3]
                if mode == "ar"
                else [prefill, 2 if layout == "direct" else 1, 2, 3]
            )
            assert row["role_chip_ids"] == roles
            if len(set(slots)) == 2:
                assert (
                    row["coordinator_hardware"] == slots[-1]
                    and row["cross_host_transport"] == "ssh-stdio-sha256"
                )
            tokens = row["token_ids"]
            assert row["matches_reference"] == (tokens == refs[slots[-1], w, i])
            pos, proposed, accepted = 1, 0, 0
            for event in row["stage_events"]:
                if event["op"] != "verify":
                    continue
                given, emitted = event["inputs"], event["emitted"]
                assert (
                    event["slot"] == 3
                    and event["start_pos"] == row["isl"] + pos - 1
                    and given[0] == tokens[pos - 1]
                )
                assert 1 <= len(emitted) <= len(given) <= (1 if mode == "ar" else 6)
                assert (
                    emitted == tokens[pos : pos + len(emitted)]
                    and emitted[:-1] == given[1 : len(emitted)]
                )
                assert len(emitted) == len(given) or emitted[-1] != given[len(emitted)]
                proposed += len(given) - 1
                accepted += len(emitted) - 1
                pos += len(emitted)
            assert (pos, proposed, accepted) == (
                row["osl"],
                row["proposed"],
                row["accepted"],
            )
        bounds_by_mode[mode] = bounds(group, p)
    greedy = raw["ar"]
    for mode in ("sd", "ssd"):
        trial = raw[mode]
        exact = sum(a["token_ids"] == b["token_ids"] for a, b in zip(trial, greedy))
        native = sum(r["matches_reference"] for r in trial)
        result = dict(
            status="measured" if exact == N else "token mismatch",
            source=source,
            offered=N,
            mode_matches_greedy=exact,
            standalone_matches=native,
            greedy_standalone_matches=sum(r["matches_reference"] for r in greedy),
        )
        for arm, data in (
            ("greedy", bounds_by_mode["ar"]),
            ("trial", bounds_by_mode[mode]),
        ):
            result.update({arm + "_" + k: v for k, v in data.items()})
        for metric in ("ttft", "tpot"):
            field = "balanced_" + metric + "_ms"
            result[metric + "_speedup"] = (
                bounds_by_mode["ar"][field] / bounds_by_mode[mode][field]
                if exact == N
                else ""
            )
        yield mode, result


def matrix(directory):
    refs = references(RUNS / "token-audits/exact-native.jsonl.gz")
    measured = {}
    for key, source, raw, allocation in sources(directory):
        for mode, result in compare(key, raw, source, refs):
            measured[(*key, mode)] = {**result, **allocation}
    rows = []
    for w, role, col, mode in itertools.product(CASES, ROLES, COLS, ("sd", "ssd")):
        layout, slots = placement(role, col)
        row = dict(
            workload=w,
            role=role,
            draft_prefill=col,
            layout=layout,
            slots=slots,
            mode=mode,
            depth=5,
            verifier="A100 cuBLASLt" if slots[-1] == "G" else "v6e grouped vocabulary",
        )
        rows.append(
            {**row, **measured.pop((w, layout, slots, mode), dict(status="pending"))}
        )
    assert not measured and len(rows) == 144
    return rows


def draw(rows, metric, output):
    fig, axes = plt.subplots(1, 3, figsize=(16.3, 6.8))
    fig.subplots_adjust(left=0.114, right=0.985, top=0.68, bottom=0.20, wspace=0.08)
    fig.text(
        0.025,
        0.94,
        metric.upper() + " speedup over greedy on the same placement",
        fontsize=23,
        weight="bold",
    )
    done = sum(r["status"] != "pending" for r in rows) // 2
    fig.text(
        0.027,
        0.878,
        f"K = 5   ·   A100 cuBLASLt or v6e grouped vocabulary verifier   ·   Joint TTFT and TPOT bounds met by 9/10 arrivals   ·   {done}/72 placement–workload comparisons",
        fontsize=12,
    )
    cmap = LinearSegmentedColormap.from_list(
        "latency", ["#8a392f", "#edb89b", "#f9f6ed", "#a6cfc2", "#14776f"]
    )
    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=1.65)
    lookup = {
        (r["workload"], r["role"], r["draft_prefill"], r["mode"]): r for r in rows
    }
    for ax, (w, p) in zip(axes, CASES.items()):
        ax.set(xlim=(0, 6), ylim=(8, 0))
        ax.axis("off")
        ax.text(
            0,
            1.21,
            f"{w}    {p['isl']:,} in / {p['osl']:,} out",
            weight="bold",
            size=16,
            transform=ax.transAxes,
        )
        for j, col in enumerate(COLS):
            ax.text(
                j * 2 + 1,
                -0.72,
                "Whole drafter" if j == 0 else col,
                ha="center",
                size=11.5,
                weight="bold",
            )
            for h, mode in enumerate(("sd", "ssd")):
                x = j * 2 + h
                ax.text(x + 0.5, -0.18, mode.upper(), ha="center", size=10)
                for i, role in enumerate(ROLES):
                    r = lookup[w, role, col, mode]
                    value = r.get(metric + "_speedup", "")
                    if value != "":
                        stop = np.clip(np.log2(value), norm.vmin, norm.vmax)
                        color = cmap(norm(stop))
                        label = f"{value:.2f}" + (
                            "*" if r["standalone_matches"] < N else ""
                        )
                        ink = "white" if stop < -2.35 or stop > 1.35 else "#172e34"
                    else:
                        color = "#e6e9e8"
                        ink = "#445660"
                        label = "†" if r["status"] == "token mismatch" else "·"
                    ax.add_patch(
                        Rectangle(
                            (x, i),
                            1,
                            1,
                            facecolor=color,
                            edgecolor="white",
                            linewidth=0.9,
                        )
                    )
                    ax.text(
                        x + 0.5,
                        i + 0.51,
                        label,
                        ha="center",
                        va="center",
                        fontsize=10.5,
                        color=ink,
                    )
        if ax is axes[0]:
            ax.text(-0.22, -0.68, "Target prefill /", ha="right", fontsize=9)
            ax.text(-0.22, -0.18, "draft decode / verify", ha="right", fontsize=9)
            for i, role in enumerate(ROLES):
                ax.text(
                    -0.2, i + 0.51, " / ".join(role), ha="right", va="center", size=12
                )
    cax = fig.add_axes([0.115, 0.12, 0.315, 0.019])
    scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    bar = fig.colorbar(
        scalar, cax=cax, orientation="horizontal", ticks=[-3, -2, -1, 0, 1, np.log2(3)]
    )
    bar.ax.set_xticklabels(["⅛×", "¼×", "½×", "1×", "2×", "3×"])
    bar.outline.set_visible(False)
    fig.text(
        0.45,
        0.12,
        "Above 1× favors SD or SSD.  G = A100 GPU    T = v6e TPU",
        fontsize=10.5,
    )
    caption = "*  Matches greedy on this placement, differs from standalone greedy on the verifier device."
    if any(r["status"] == "token mismatch" for r in rows):
        caption += "     †  Output differs from placement greedy."
    if done < 72:
        caption += "     ·  Awaiting measurement."
    fig.text(0.028, 0.04, caption, fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(
            output / f"k5-grid-{metric}.{ext}",
            dpi=160,
            metadata=({"CreationDate": None, "ModDate": None} if ext == "pdf" else {}),
        )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archives",
        type=Path,
        default=ARCHIVES,
        help="directory containing supplemental k5-grid archives",
    )
    parser.add_argument(
        "--output", type=Path, help="single directory for exported plots and scores"
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    rows = matrix(args.archives)
    done = sum(r["status"] != "pending" for r in rows) // 2
    if args.require_complete and done != 72:
        raise SystemExit(f"{done}/72 comparisons available")
    tables = args.output or RESULTS / "verification"
    figures = args.output or HERE / "figures/verification"
    for d in (tables, figures):
        d.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (tables / "k5-grid.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for metric in ("ttft", "tpot"):
        draw(rows, metric, figures)
    print(f"Audited {done}/72 physical placement–workload comparisons.")
