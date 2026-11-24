"""Draw exact-token controls and the two Gimlet placement heatmaps for Jan A/B/C."""

import csv
import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from exact_replay import checked_samples, digest
from score import presets, summarize, write_table

HERE = Path(__file__).resolve().parent
CASES = presets()
INK, MUTED = "#162f3d", "#48606b"
# Put the homogeneous controls first; retain every assignment of the three roles.
ROLES = ["GGG", "TTT"] + [
    s for t in itertools.product("GT", repeat=3) if len(set(s := "".join(t))) > 1
]
COLS = ["Together", "Split to GPU", "Split to TPU"]
KEY = ("workload", "architecture", "slots", "mode", "link")


def read(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(HERE / name, "rt") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[k] for k in KEY)


def heatmap_cells(scores, curves):
    groups = defaultdict(list)
    for r in curves:
        groups[key(r)].append(
            (float(r["ttft_ms"]), float(r["tpot_ms"]), int(r["joint_passes"]))
        )
    fields = {key(r): r for r in scores}
    cells = []
    for metric, w, row, col in itertools.product(("ttft", "tpot"), CASES, ROLES, COLS):
        target, drafter, verifier = row
        slot1 = {"Together": target, "Split to GPU": "G", "Split to TPU": "T"}[col]
        arch = "direct" if col == "Together" else "split-draft"
        slots = target + slot1 + drafter + verifier
        link = "intra" if len(set(slots)) == 1 else "fabric100"
        candidates = []
        ix = int(metric == "tpot")
        for mode in ("SD", "SSD"):
            k = w, arch, slots, mode, link
            for point in groups[k]:
                candidates.append((point[ix], point[1 - ix], mode, point, fields[k]))
        if not candidates:
            raise ValueError(
                f"Missing four-chip placement: {w}, {slots}, {arch}, {link}"
            )
        _, _, mode, (ttft, tpot, joint_passes), r = min(candidates, key=lambda x: x[:3])
        if joint_passes < (9 * CASES[w]["n"] + 9) // 10:
            raise ValueError(f"Incomplete replay: {key(r)}")
        cells.append(
            dict(
                workload=w,
                optimize=metric,
                target_prefill=target,
                draft_decode=drafter,
                verify=verifier,
                draft_prefill=col,
                architecture=arch,
                slots=slots,
                mode=mode,
                link=link,
                ttft_ms=ttft,
                tpot_ms=tpot,
                offered=r["offered"],
                joint_passes=joint_passes,
                fixed_slo_passes=r["slo_passes"],
                source_prompts=r["source_prompts"],
                qualification=r["qualification"],
            )
        )
    return cells


def fmt(x, digits=1):
    return f"{x:,.{digits}f}" if x < 1000 else f"{x:,.0f}"


def heatmap(cells, metric):
    ttft = metric == "ttft"
    scale, units = (1000, "s") if ttft else (1, "ms/token")
    entries = [r for r in cells if r["optimize"] == metric]
    prompts = [int(r["source_prompts"]) for r in entries]
    values = [r[metric + "_ms"] / scale for r in entries]
    norm = LogNorm(vmin=min(values), vmax=max(values))
    cmap = LinearSegmentedColormap.from_list(
        "latency", ["#063847", "#14646b", "#69a99a", "#c7e0c8", "#f1f5e9"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 8))
    fig.subplots_adjust(left=0.15, right=0.975, bottom=0.22, top=0.74, wspace=0.16)
    title = "time to first token" if ttft else "time per output token"
    fig.text(
        0.036, 0.95, f"Best {title} at 90% joint attainment", fontsize=22, weight="bold"
    )
    fig.text(
        0.036,
        0.902,
        "Four chips per cell   •   Jan’s full arrival traces   •   Predicted serving latency   •   Darker is faster, outline marks the workload minimum",
        fontsize=11,
        color=MUTED,
    )
    fig.text(0.036, 0.815, "Gimlet’s d-Matrix design", fontsize=10, weight="bold")
    fig.text(
        0.036,
        0.778,
        "Target prefill /\ndraft decode / verify",
        fontsize=9,
        va="top",
        color=MUTED,
    )
    for ax, (w, p) in zip(axes, CASES.items()):
        zs = np.empty((8, 3))
        lookup = {}
        for r in entries:
            if r["workload"] != w:
                continue
            i = ROLES.index(r["target_prefill"] + r["draft_decode"] + r["verify"])
            j = COLS.index(r["draft_prefill"])
            zs[i, j], lookup[i, j] = r[metric + "_ms"] / scale, r
        im = ax.imshow(zs, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(
            f"{w}   {p['isl']:,} in / {p['osl']:,} out",
            loc="left",
            fontsize=13,
            weight="bold",
            pad=10,
        )
        ax.set_xticks(
            range(3), ["Together", "Split to GPU", "Split to TPU"], fontsize=9.5
        )
        ax.set_yticks(range(8), [" / ".join(x) for x in ROLES] if ax is axes[0] else [])
        ax.tick_params(length=0, pad=7)
        ax.set_xticks(np.arange(4) - 0.5, minor=True)
        ax.set_yticks(np.arange(9) - 0.5, minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.axhline(1.5, color=INK, lw=1)
        for s in ax.spines.values():
            s.set_visible(False)
        for (i, j), r in lookup.items():
            val = zs[i, j]
            if val == zs.min():
                ax.add_patch(
                    Rectangle(
                        (j - 0.48, i - 0.47),
                        0.96,
                        0.94,
                        fill=False,
                        edgecolor="#d59b34",
                        lw=2.3,
                    )
                )
            suffix = "*" if r["qualification"] != "exact-source" else ""
            color = "white" if norm(val) < 0.43 else INK
            ax.text(
                j,
                i,
                fmt(val) + suffix,
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                weight="bold" if val == zs.min() else "normal",
            )
    bar = fig.colorbar(
        im, cax=fig.add_axes([0.72, 0.852, 0.25, 0.012]), orientation="horizontal"
    )
    ticks = np.geomspace(min(values), max(values), 4)
    bar.set_ticks(ticks, labels=[fmt(t) for t in ticks])
    bar.ax.minorticks_off()
    bar.ax.tick_params(length=2, labelsize=8)
    bar.outline.set_visible(False)
    fig.text(
        0.72, 0.881, units + "   ·   shared logarithmic scale", fontsize=9, color=MUTED
    )
    fig.text(
        0.56,
        0.146,
        "Gimlet’s split-drafter design  ·  placement of draft prefill",
        ha="center",
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.036,
        0.096,
        "G = A100, T = v6e. Together uses a second target-prefill replica. A split assigns a separate fourth chip to draft prefill.",
        fontsize=10,
    )
    fig.text(
        0.036,
        0.064,
        f"* Acceptance borrowed from a different hardware mapping. Native calibrations use {min(prompts)}–{max(prompts)} prompts per path. All queues and links are simulated.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.036,
        0.032,
        "Each cell minimizes the named metric over the SD and SSD joint frontiers. The companion bound and winning mode are in gimlet-matrix.csv.",
        fontsize=10,
        color=MUTED,
    )
    return fig


def loaded(scores):
    historic = read("landings-scores.csv") + read("pd-scores.csv")

    def pick(rows, **fields):
        hits = [r for r in rows if all(r.get(k) == v for k, v in fields.items())]
        if len(hits) != 1:
            raise ValueError(f"Expected one {fields}, found {len(hits)}")
        return hits[0]

    cases = {}
    for w, p in CASES.items():
        mixed = {
            "A": "matched-A-1tpuP3gpuD",
            "B": "matched-B-2tpuP2gpuD",
            "C": "repeat-C-2gpuP2tpuD-20261123-1852",
        }[w]
        four = (
            {"prefill": "tpu", "decode": "tpu", "link": "fabric100-independent"}
            if w == "A"
            else {"run": f"live-v6e-{w}"}
        )
        rows = [
            (pick(historic, run=mixed), True),
            (pick(historic, workload=w, **four), w != "A"),
        ]
        for what, mode in (
            ("colocated4", "AR"),
            ("paired2-wall", "SD"),
            ("paired2-wall", "SSD"),
        ):
            rows.append(
                (
                    pick(
                        scores,
                        workload=w,
                        slots="TTTT",
                        architecture=what,
                        mode=mode,
                        link="intra",
                    ),
                    False,
                )
            )
        if any(int(r["offered"]) != p["n"] for r, _ in rows):
            raise ValueError(f"Wrong offered trace for {w}")
        cases[w] = rows
    return cases


def comparison(series, labels, title, note, footer, isolated=False):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.8))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.74, bottom=0.29, wspace=0.24)
    fig.text(0.05, 0.94, title, fontsize=21, weight="bold")
    fig.text(0.05, 0.885, note, fontsize=10.6, color=MUTED)
    colors = (
        ["#535f75", "#398485", "#4a6aab", "#b7652a", "#702e68"]
        if not isolated
        else ["#4a6aab", "#b7652a", "#702e68"]
    )
    marks = ["o", "D", "s", "^", "v"] if not isolated else ["s", "^", "v"]
    for ax, (w, rows) in zip(axes, series.items()):
        ax.set_title(
            f"Workload {w}    ·    {CASES[w]['rate']:g} req/s"
            if not isolated
            else f"Workload {w}",
            loc="left",
            fontsize=14,
            weight="bold",
        )
        ax.set_xscale("log")
        ax.set_xlabel("TTFT (ms)" if isolated else "TTFT (s)")
        if ax is axes[0]:
            ax.set_ylabel("TPOT (ms/token)")
        for i, (r, measured) in enumerate(rows):
            x, y = float(r["joint90_ttft_ms"]), float(r["joint90_tpot_ms"])
            ax.plot(
                x / (1 if isolated else 1000),
                y,
                marker=marks[i],
                ms=9,
                mec=colors[i],
                mew=1.8,
                mfc=colors[i] if measured else "white",
                ls="none",
                zorder=3,
            )
        ax.margins(0.18, 0.32)
        ax.grid(color="#dbe5e6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
    handles = [
        Line2D([], [], ls="", marker=marks[i], color=colors[i], label=label, ms=8)
        for i, label in enumerate(labels)
    ]
    fig.legend(
        handles=handles,
        ncol=len(labels),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.125),
        frameon=False,
        fontsize=10,
    )
    fig.text(0.05, 0.087, footer[0], fontsize=9.8)
    fig.text(0.05, 0.049, footer[1], fontsize=9.8, color=MUTED)
    return fig


def isolated_scores(native, hardware, native_scores):
    measured = {}
    for w, p in CASES.items():
        bymode = {}
        for mode in ("ar", "sd", "ssd"):
            rs = {
                r["seed"]: r
                for r in native
                if r["workload"] == w
                and r["v"] == r["tp"] == hardware
                and r["mode"] == mode
                and (
                    mode == "ar"
                    or (r["d"] == r["dp"] == hardware and r["paired_worker"])
                )
            }
            bymode[mode] = rs
        matched = set.intersection(*(set(rs) for rs in bymode.values()))
        if len(matched) < 2:
            raise ValueError(f"Insufficient paired independent references for {w}")
        measured[w] = []
        for mode, rs in bymode.items():
            if any(
                rs[s]["output_sha256"] != bymode["ar"][s]["output_sha256"]
                for s in matched
            ):
                raise ValueError(f"Token mismatch: {w}/{mode}")
            points = [
                dict(rid=s, ttft_ms=rs[s]["ttft"], tpot_ms=rs[s]["tpot"])
                for s in matched
            ]
            score = summarize(points, p["ttft"], p["tpot"])[0]
            measured[w].append((score, True))
            native_scores.append(
                dict(
                    workload=w,
                    hardware=hardware,
                    architecture="isolated",
                    mode=mode.upper(),
                    token_matches=len(matched),
                    **score,
                )
            )
    return measured


def four_chip_scores(native):
    reference = {
        (r["v"], r["workload"], r["seed"]): r["output_sha256"]
        for r in native
        if r["mode"] == "ar"
    }
    groups = defaultdict(list)
    with gzip.open(HERE / "exact-native.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") != "four-chip":
                continue
            w, slots, arch = r["workload"], r["slots"], r["architecture"]
            hw = slots[0]
            tokens = r["token_ids"]
            sha = digest(tokens)
            if len(tokens) != CASES[w]["osl"] or sha != reference[hw, w, r["seed"]]:
                raise ValueError(
                    f"Four-chip target differs: {w}/{r['seed']}/{arch}/{hw}"
                )
            if r["target_kv_bytes"] != 147456 * CASES[w]["isl"] or r[
                "draft_kv_bytes"
            ] != (114688 * CASES[w]["isl"] if arch == "split-draft" else 0):
                raise ValueError("Incomplete target or draft KV handoff")
            groups[w, hw, arch].append(r)
    rows = []
    for w, hw, arch in itertools.product(CASES, "GT", ("direct", "split-draft")):
        rs = groups[w, hw, arch]
        if {r["rid"] for r in rs} != {0, 1} or len(rs) != 2:
            raise ValueError(f"Expected both physical control prompts: {w}/{hw}/{arch}")
        score = summarize(rs, CASES[w]["ttft"], CASES[w]["tpot"])[0]
        rows.append(
            dict(
                workload=w,
                hardware=hw,
                architecture=arch,
                mode="SD",
                token_matches=len(rs),
                **score,
            )
        )
    return rows


def main():
    scores = read("exact-serving.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
        }
    )
    cells = heatmap_cells(scores, read("exact-frontiers.csv.gz"))
    write_table(HERE / "gimlet-matrix.csv", cells)
    native = checked_samples([HERE / "exact-native.jsonl.gz"])
    figures = [
        comparison(
            loaded(scores),
            ["Frozen mixed", "Frozen 4 v6e", "AR 4 lanes", "SD 2 pairs", "SSD 2 pairs"],
            "Frozen serving vs. corrected speculative decoding",
            "Balanced 90% joint bounds on Jan’s A/B/C traces. Filled points are live serving runs. Open points are replays.",
            [
                "AR runs four batch-one v6e lanes. SD and SSD replay two v6e target/draft pairs using measured wall times, including overlap and rollback.",
                "Frozen uses continuous batching. Mixed runs use native compute with modeled links. The frozen four-v6e A control is also modeled.",
            ],
        ),
    ]
    native_scores = []
    for hardware, name in (("T", "v6e"), ("G", "A100")):
        measured = isolated_scores(native, hardware, native_scores)
        figures.append(
            comparison(
                measured,
                ["Frozen greedy", "SD", "SSD"],
                f"Corrected outputs on physical {name} chips",
                "Balanced 90% joint bounds on matched isolated requests. SD and SSD each use one verifier and one drafter.",
                [
                    "Every included SD and SSD output matched its independent frozen greedy token stream through the full requested length.",
                    "These timings exclude arrival queueing. The CPU forecasts a next-round branch while the accelerator verifies.",
                ],
                True,
            )
        )
    write_table(
        HERE / "exact-native-scores.csv", native_scores + four_chip_scores(native)
    )
    figures.extend(heatmap(cells, m) for m in ("ttft", "tpot"))
    for fig, filename in zip(
        figures,
        ["joint-attainment.png", None, None, "gimlet-ttft.png", "gimlet-tpot.png"],
    ):
        if filename:
            fig.savefig(HERE / filename, dpi=155, facecolor="white")
    with PdfPages(HERE / "joint-attainment.pdf") as pdf:
        for fig in figures:
            pdf.savefig(fig)
    plt.close("all")


if __name__ == "__main__":
    main()
