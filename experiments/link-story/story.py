"""The story's own figures, drawn from committed result tables (see STORY.md).

    link.png        a real transfer takes a fixed delay plus bytes / bandwidth   (experiment 13)
    per_token.png   what each split puts on the link per output token            (the model)
    bracket.png     prefill/decode: real KV bytes at both ends of the model      (real_kv.py)
    acceptance.png  drafter: the workload is not the variable, acceptance is     (experiment 08)
    queue.png       queued transfers on the real link against the pipe          (experiment 13, rerun)
    map.png is plot.py's; map-simple.png is the same map reduced to the two boundaries

Blue is the prefill/decode split, orange ordinary drafting (SD), green SSD. Lines are
predictions, dots are real chips with the link emulated, diamonds are the real link or real
KV bytes: the same three marks in every figure.

    ~/andrew/plot-venv/bin/python experiments/link-story/story.py
"""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CACHE, SD, SSD = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
KV_BITS_PER_TOKEN = 147456 * 8
SHAPE = {"A": (576, 1472), "B": (1728, 320), "C": (1984, 64)}          # prompt, answer tokens
CALLS_PER_TOKEN = {"A": 0.187, "B": 0.266, "C": 0.444}                 # SD drafter calls per output token (08)
CALL_BITS = 2 * 64 * 8                                                 # ASSUMED 64 bytes each way (08, drafter.py)
ROUND_TRIP_S, LINK_GBPS = 0.0332, 10.0                                 # our link (13)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def rows(relative):
    with open(EXPERIMENTS / relative) as f:
        return list(csv.DictReader(f))


def title(fig, text, x=0.012, y=0.99):
    fig.suptitle(text, x=x, y=y, ha="left", va="top", fontsize=13, fontweight="bold")


def link():
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for streams, colour, marker in ((8, CACHE, "o"), (16, SD, "s")):
        path = EXPERIMENTS / "13-link-pilot/results" / f"cross-{streams}.jsonl"
        lone = [r for r in map(json.loads, path.read_text().splitlines()) if r.get("stage") in ("lone1", "lone2")]
        xs, ys = [r["bytes"] / 1e6 for r in lone], [1e3 * (r["done_t"] - r["start_t"]) for r in lone]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        fixed = my - slope * mx
        ax.plot([0, 310], [fixed, fixed + 310 * slope], color=colour, lw=2.2, solid_capstyle="round")
        ax.plot(xs, ys, marker, ms=6.5, mfc=colour, mec="white", mew=1, ls="none")
        ax.text(312, fixed + 310 * slope, f"{streams} streams\n{fixed:.0f} ms + bytes ÷ {8 / slope:.1f} Gb/s",
                color=TEXT, fontsize=9.5, va="center", linespacing=1.3)
    ax.set_xlim(0, 310)
    ax.set_ylim(0, 580)
    ax.set_xticks([84.9, 254.8, 292.6], ["A\n85", "B\n255", "C\n293"])
    ax.set_xlabel("KV cache of one request (MB)")
    ax.set_ylabel("Transfer time (ms)")
    title(fig, "A real transfer takes a fixed delay plus bytes ÷ bandwidth", y=1.0)
    fig.text(0.012, 0.925, "KV-sized buffers across our real link, one at a time; ten per size.", color=MUTED,
             fontsize=9, va="top")
    fig.subplots_adjust(top=0.84, right=0.7)
    fig.savefig(HERE / "figures" / "link.png")
    plt.close(fig)


def per_token():
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    xs = [1e-4, 3]
    ax.plot(xs, [x * ROUND_TRIP_S * LINK_GBPS * 1e9 for x in xs], color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.03, 4.5e6, "on our link, both\nterms cost the same", color=MUTED, fontsize=8.5, ha="left", va="top",
            linespacing=1.3)
    ax.text(1.3e-4, 1.2e9, "bytes cost more", color=MUTED, fontsize=9.5, style="italic", va="center")
    ax.text(2.6, 4e4, "round trips cost more", color=MUTED, fontsize=9.5, style="italic", ha="right", va="center")
    for w, (prompt, answer) in SHAPE.items():
        # One one-way crossing per request is half a round trip, spread over the answer.
        x, y = 0.5 / (answer - 1), KV_BITS_PER_TOKEN * prompt / (answer - 1)
        ax.plot(x, y, "o", ms=10, mfc=CACHE, mec="white", mew=1.5)
        ax.text(x * 1.45, y, w, color=TEXT, fontsize=10, fontweight="bold", va="center")
        x = CALLS_PER_TOKEN[w]
        ax.plot(x, x * CALL_BITS, "o", ms=10, mfc=SD, mec="white", mew=1.5)
        ax.text(x, 70, w, color=TEXT, fontsize=10, fontweight="bold", va="center", ha="center")
    ax.plot(0.351, 0.351 * CALL_BITS, "o", ms=10, mfc=SSD, mec="white", mew=1.5)   # A: 1.75 trips per round
    ax.annotate("SSD on A", (0.351, 0.351 * CALL_BITS), (0.6, 4e3), color=TEXT, fontsize=9.5, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=6))
    ax.text(4e-4, 2.2e8, "prefill/decode split\none KV cache per request", color=TEXT, fontsize=10, va="center",
            linespacing=1.3)
    ax.text(0.1, 2.6e2, "drafter split\none small message per round", color=TEXT, fontsize=10, va="center",
            ha="right", linespacing=1.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 3)
    ax.set_ylim(30, 3e9)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.set_yticks([1e2, 1e4, 1e6, 1e8], ["100 bit", "10 kbit", "1 Mbit", "100 Mbit"])
    ax.set_xlabel("Round trips per output token")
    ax.set_ylabel("Bits on the link per output token")
    title(fig, "The two splits load the link in opposite ways", y=1.0)
    fig.text(0.012, 0.93, "Link cost per output token = round trips × round-trip time + bits ÷ bandwidth. "
             "Workloads A, B, C.", color=MUTED, fontsize=9, va="top")
    fig.subplots_adjust(top=0.86)
    fig.savefig(HERE / "figures" / "per_token.png")
    plt.close(fig)


def bracket():
    curve, real = rows("link-story/results/real_kv_curve.csv"), rows("link-story/results/real_kv.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axvspan(1.6, 300, color="#f3f3f3", lw=0, zorder=0)
    ax.text(22, 4200, "no real link here:\nreal chips, link emulated", color=MUTED, fontsize=9, ha="center", va="top",
            linespacing=1.3)
    ax.axhline(26, color=TEXT, lw=1.2, zorder=2)
    ax.text(100, 28.5, "26 ms limit", color=TEXT, fontsize=9, va="bottom", ha="center")
    for w in "ABC":
        pts = [(float(r["gbps"]), float(r["predicted_tpot50"])) for r in curve if r["workload"] == w]
        ax.plot(*zip(*pts), color=CACHE, lw=2.2, solid_capstyle="round", zorder=3)
        ax.text(0.27, pts[0][1], w, color=TEXT, fontsize=10, fontweight="bold", ha="right", va="center")
    for r in real:
        ax.plot(float(r["gbps"]), float(r["measured_tpot50"]), "D", ms=7.5, mfc="white", mec=TEXT, mew=1.7, zorder=5)
    ax.text(0.8, 11, "real KV bytes\nacross our link", color=TEXT, fontsize=9, ha="center", va="top", linespacing=1.3)
    ax.text(674, 11, "real KV bytes\non-node", color=TEXT, fontsize=9, ha="center", va="top", linespacing=1.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.2, 1500)
    ax.set_ylim(4, 6000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_yticks([10, 100, 1000], ["10 ms", "100 ms", "1 s"])
    ax.set_xlabel("Link bandwidth (Gb/s)")
    ax.set_ylabel("Time per output token (median)")
    title(fig, "Real KV bytes land on the model at both ends of the bandwidth range", y=1.0)
    fig.text(0.012, 0.925, "Prefill/decode serving of workloads A, B, C at Jan's rates. Lines: predicted from measured "
             "compute and one shared link.\nDiamonds: serving runs that moved the real caches.", color=MUTED,
             fontsize=9, va="top", linespacing=1.35)
    fig.subplots_adjust(top=0.82)
    fig.savefig(HERE / "figures" / "bracket.png")
    plt.close(fig)


def acceptance():
    requests = rows("08-link-map/results/drafter_requests.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, gridspec_kw={"width_ratios": [1, 1.5]})
    for i, w in enumerate("ABC"):
        ys = sorted(float(r["break_even_round_trip_ms"]) for r in requests if r["workload"] == w)
        left.plot([i + (j % 3 - 1) * 0.09 for j in range(len(ys))], ys, "o", ms=7, mfc=SD, mec="white", mew=1, alpha=0.9)
        left.plot([i - 0.28, i + 0.28], [statistics.median(ys)] * 2, color=TEXT, lw=1.6)
    left.set_xticks([0, 1, 2], ["A\nlong answer", "B", "C\nshort answer"])
    left.set_xlim(-0.6, 2.6)
    left.set_ylabel("Largest round trip at which\na remote drafter still pays (ms)")
    left.set_title("By workload: the ranges overlap", loc="left", fontsize=10.5, color=TEXT, pad=8)
    xs = [1.5, 6.4]
    right.plot(xs, [13.2 * x - 27 for x in xs], color=SD, lw=2.2, solid_capstyle="round")
    for r in requests:
        right.text(float(r["tokens_per_round"]), float(r["break_even_round_trip_ms"]), r["workload"], color=TEXT,
                   fontsize=9.5, ha="center", va="center")
    right.set_xlim(1.5, 6.4)
    right.set_xlabel("Drafted tokens accepted per round")
    right.set_title("By accepted tokens: one line", loc="left", fontsize=10.5, color=TEXT, pad=8)
    right.text(6.3, -2, "line: 13.2 ms saved per accepted token,\nminus 27 ms to draft and verify a round",
               color=MUTED, fontsize=8.5, ha="right", va="bottom", linespacing=1.3)
    for ax in (left, right):
        ax.set_ylim(-6, 58)
    title(fig, "How far away a drafter can sit follows accepted tokens, not the workload", y=1.02)
    fig.text(0.012, 0.94, "Each mark is one request (ten per workload, four A100s, draft depth 5).", color=MUTED,
             fontsize=9, va="top")
    fig.subplots_adjust(top=0.8, wspace=0.08)
    fig.savefig(HERE / "figures" / "acceptance.png")
    plt.close(fig)


def link_map():
    """Where each split pays, on the plane of the two link properties: two boundaries per workload."""
    needs_gbps = {"B": 19.7, "C": 29.3}                    # prefill/decode crossing (07; bracketed on A100s in 08)
    needs_ms = {"A": 41.1, "B": 21.6, "C": 6.3}            # drafter break-even measured on A100s (08)
    names = {"A": "short prompt, long answer", "B": "long prompt, medium answer", "C": "long prompt, short answer"}
    x0, x1, y0, y1 = 0.1, 1000, 0.05, 200
    # Every run that tested a boundary: (bandwidth, round trip, the split won, colour, on a real link).
    marks = {w: [] for w in "ABC"}
    for r in rows("08-link-map/results/gpu_cache.csv"):            # prefill/decode at the colocated rate
        if r["bandwidth_gbps"]:
            marks[r["workload"]].append((float(r["bandwidth_gbps"]), max(0.1, 2 * float(r["latency_ms"])),
                                         float(r["attainment_pct"]) >= 90, CACHE, False))
    drafted = [(r["workload"], r["round_trip_ms"], r["measured_ms_per_token"], r["greedy_ms_per_token"])
               for r in rows("08-link-map/results/gpu_drafter.csv") if r["round_trip_ms"] != "break-even"]
    drafted += [(r["workload"], r["round_trip_ms"], r["measured_ms_per_token"], r["greedy_ms_per_token"])
                for r in rows("09-ssd-link/results/measured.csv") if r["mode"] == "sd"]
    for w, trip, ms, greedy in drafted:                             # drafter with the delay injected, on one host
        if float(trip) > 0:
            marks[w].append((674, float(trip), float(ms) < float(greedy), SD, False))
    for r in rows("11-v6e-drafter/results/measured.csv"):           # v6e drafter across the real link (SSH)
        if r["run_pass"] == "2":
            marks[r["workload"]].append((0.36, 33.2, float(r["drafting_ms_per_token"]) < float(r["greedy_ms_per_token"]),
                                         SD, True))
    for r in rows("link-story/results/real_kv.csv"):                # real KV across the real link
        if r["arm"].startswith("real link"):
            marks[r["workload"]].append((float(r["gbps"]), 33.2, float(r["measured_att"]) >= 90, CACHE, True))
    jan = {(r["layout"], r["isl"]): float(r["goodput_rps"]) for r in rows("04-workload-split-flash2/tpot26/goodput.csv")}
    for w, key in (("A", ("1p3d", "576")), ("B", ("2p2d", "1728")), ("C", ("3p1d", "1984"))):
        marks[w].append((674, 0.3, jan[key] > jan["coloc", key[1]], CACHE, True))   # measured on-node
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.3), sharex=True, sharey=True)
    for ax, w in zip(axes, "ABC"):
        ax.grid(False)
        ax.fill_between([x0, x1], y0, needs_ms[w], color=SD, alpha=0.16, lw=0)
        ax.plot([x0, x1], [needs_ms[w]] * 2, color=SD, lw=2.4)
        ax.text(0.14, needs_ms[w] * 0.5, f"drafter pays\nbelow {needs_ms[w]:.0f} ms", color=TEXT, fontsize=10,
                va="top", linespacing=1.3)
        if w in needs_gbps:
            ax.fill_betweenx([y0, y1], needs_gbps[w], x1, color=CACHE, alpha=0.16, lw=0)
            ax.plot([needs_gbps[w]] * 2, [y0, y1], color=CACHE, lw=2.4)
            ax.text(needs_gbps[w] * 1.25, 150, f"prefill/decode\npays above\n{needs_gbps[w]:.0f} Gb/s", color=TEXT,
                    fontsize=10, va="top", linespacing=1.3)
        else:
            ax.text(900, 150, "prefill/decode\nnever pays", color=MUTED, fontsize=10, va="top", ha="right",
                    linespacing=1.3)
        for x, y, won, colour, real in marks[w]:
            ax.plot(x, y, "D" if real else "o", ms=7.5 if real else 5.5, mfc=colour if won else "white", mec=colour,
                    mew=1.6 if real else 1.3, zorder=6 if real else 5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.set_title(f"{w}   {names[w]}", loc="left", fontsize=10.5, color=TEXT, pad=8)
        ax.set_xlabel("Link bandwidth (Gb/s)")
    axes[0].set_ylabel("Round trip (ms)")
    axes[0].text(0.5, 50, "real link", color=TEXT, fontsize=9, ha="center", va="bottom")
    axes[0].text(600, 0.19, "on-node", color=TEXT, fontsize=9, ha="right", va="center")
    title(fig, "Prefill/decode needs bandwidth; a drafter needs a short round trip", y=1.1)
    fig.text(0.012, 0.985, "Each mark is a run, filled where the split beat not splitting: blue prefill/decode, "
             "orange drafter. Circles: real chips, link emulated. Diamonds: real links.", color=MUTED, fontsize=9,
             va="top")
    fig.subplots_adjust(top=0.86, wspace=0.08)
    fig.savefig(HERE / "figures" / "map-simple.png")
    plt.close(fig)


def queue():
    """Experiment 13's rerun and its repeat: queued transfers on the real link against the pipe model.

    As recorded: the pipe is given the rate a burst sustained just before each run.
    """
    runs = (("13-link-pilot/results/rerun", "16", "16 streams, evening"),
            ("13-link-pilot/results/rerun-1130", "16", "16 streams, night"),
            ("13-link-pilot/results/rerun-1130", "8", "8 streams, night"))
    loads = (("0.8", CACHE), ("0.9", SD))
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.0), gridspec_kw={"width_ratios": [1, 1, 1, 0.8], "wspace": 0.3})
    needs = []
    for ax, (folder, streams, name) in zip(axes, runs):
        replay = [r for r in rows(f"{folder}/replay.csv") if r["streams"] == streams]
        summary = [r for r in rows(f"{folder}/summary.csv") if r["streams"] == streams and r.get("rho")]
        longest = 0
        for load, colour in loads:
            pts = [(float(r["model_s"]), float(r["measured_s"])) for r in replay if f"{float(r['rho']):.1f}" == load]
            model, measured = (sorted(v) for v in zip(*pts))
            share = [100 * (i + 1) / len(measured) for i in range(len(measured))]
            ax.plot(measured, share, color=colour, lw=2.2, solid_capstyle="round", label=f"link {float(load):.0%} busy")
            ax.plot(model, share, color=colour, lw=1.4, ls=(0, (4, 2)))
            longest = max(longest, measured[-1], model[-1])
            row = next(r for r in summary if f"{float(r['rho']):.1f}" == load)
            needs.append((name, load, colour, float(row["needed_over_model_p90"])))
        ax.set_xlim(0, longest * 1.04)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Delay, arrival to last byte (s)")
        ax.set_title(f"{name}\n{float(summary[0]['gbps_sustained']):.1f} Gb/s sustained", loc="left", fontsize=10,
                     color=TEXT, pad=8, linespacing=1.3)
    axes[0].set_ylabel("Transfers delivered within that delay (%)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=9, borderaxespad=0.5)
    last = axes[3]
    last.axvline(1.0, color=TEXT, lw=1.2)
    last.axvspan(0.9, 1.0, color="#f3f3f3", lw=0, zorder=0)
    for i, (name, load, colour, need) in enumerate(needs):
        y = len(needs) - 1 - i
        last.plot(need, y, "o", ms=8, mfc=colour, mec="white", mew=1.2, zorder=4)
        last.text(need - 0.006, y, f"{need:.2f}", color=TEXT, fontsize=9, ha="right", va="center")
    last.yaxis.tick_right()
    last.set_yticks([4.5, 2.5, 0.5], ["16 streams\nevening", "16 streams\nnight", "8 streams\nnight"])
    last.set_ylim(-0.6, len(needs) - 0.4)
    last.set_xlim(0.86, 1.03)
    last.set_xticks([0.9, 1.0], ["0.9", "1.0"])
    last.grid(axis="y", visible=False)
    last.set_xlabel("Needed ÷ sustained rate")
    last.set_title("Bandwidth the pipe needs to match\nthe measured p90 delay (band: 10%)", loc="left", fontsize=10,
                   color=TEXT, pad=8, linespacing=1.3)
    title(fig, "Queued caches on the real link against the shared pipe", y=1.08)
    fig.text(0.012, 0.99, "300 cache-sized transfers per run. Solid: measured. Dashed: the pipe model, given the "
             "rate a burst sustained just before the run.", color=MUTED, fontsize=9, va="top")
    fig.subplots_adjust(top=0.78)
    fig.savefig(HERE / "figures" / "queue.png")
    plt.close(fig)


if __name__ == "__main__":
    link()
    per_token()
    bracket()
    acceptance()
    link_map()
    queue()
