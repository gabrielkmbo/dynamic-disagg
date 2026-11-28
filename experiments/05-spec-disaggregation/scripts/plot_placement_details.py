"""Plot measured November draft placement and SSD predictor placement from the scored tables."""

import csv
import io
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter


from experiment_paths import HERE, RESULTS, RUNS

INK = "#183344"


def november():
    with zipfile.ZipFile(RUNS / "gimlet/paper-comparison.zip") as archive:
        rows = csv.DictReader(io.StringIO(archive.read("paper-placement-speedups.csv").decode()))
        measurements = {}
        for row in rows:
            if row["paper_shape"] == "model" and row["requests"] == "1":
                key = (row["slots"], row["layout"], int(row["depth"]))
                if key in measurements or row["status"] != "measured" or row["exact"] != "1":
                    raise ValueError(f"Ambiguous or ineligible November run {key}")
                measurements[key] = row
    layouts = [("direct", 8), ("direct", 15), ("split-draft", 8), ("split-draft", 15)]
    labels = ["Whole\nK = 8", "Whole\nK = 15", "Split\nK = 8", "Split\nK = 15"]
    slots = ["GGGG", "GGTG", "TTGT", "TTTT"]
    placements = ["All A100", "A100 target · v6e draft decode",
                  "v6e target · A100 draft decode", "All v6e"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), layout="constrained")
    fields = [("tpot_ms_speedup", "Time per output token", "Speedup vs. same-placement greedy", "BrBG", 1),
              ("sd_first_batch_ms", "Time to first verified batch", "Seconds (log color scale)", "Blues", 0.001)]
    for ax, (field, title, unit, cmap, factor) in zip(axes, fields):
        values = [[float(measurements[s, place, k][field]) * factor for place, k in layouts] for s in slots]
        im = ax.imshow(values, aspect="auto", cmap=cmap,
                       norm=TwoSlopeNorm(1, 0.2, 2.0) if factor == 1 else matplotlib.colors.LogNorm(0.2, 11))
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                r, g, b, _ = im.cmap(im.norm(value))
                color = "white" if 0.21*r + 0.72*g + 0.07*b < 0.50 else INK
                ax.text(x, y, f"{value:.2f}" + ("×" if factor == 1 else " s"), ha="center", va="center", color=color)
        ax.set(xticks=range(4), xticklabels=labels, yticks=range(4),
               yticklabels=placements if ax is axes[0] else [], title=title)
        ax.tick_params(length=0, pad=7)
        bar = fig.colorbar(im, ax=ax, location="bottom", shrink=0.79, aspect=35, pad=0.04)
        ticks = [0.2, 0.5, 1, 1.5, 2] if factor == 1 else [0.2, 0.5, 1, 3, 10]
        bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        bar.set_label(unit)
    fig.suptitle("November coding prompt  ·  4,096 input / 512 output tokens", weight="bold", color=INK)
    fig.savefig(HERE / "figures" / "gimlet" / "november-placements.png", dpi=160, facecolor="white")
    plt.close(fig)


def predictors():
    roles = ["cpu", "gpu", "peer-cpu", "tpu"]
    labels = ["A100-host CPU", "A100", "v6e-host CPU", "v6e"]
    trials = {}
    with (RESULTS / "serving/matched-baselines.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            workload, role = row["workload"], row["predictor"]
            layout = ("split-draft", "GTGG") if workload == "A" else ("direct", "GGTG")
            if (row["architecture"], row["slots"]) != layout or role not in roles or row["mode"] != "ssd":
                continue
            key = (workload, role)
            if key in trials or row["placed_matches"] != row["offered"] or row["offered"] != "10" or row["depth"] != "4":
                raise ValueError(f"Ambiguous or ineligible predictor run {key}")
            trials[key] = row
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True, layout="constrained")
    for ax, workload in zip(axes, "ABC"):
        for offset, field, label, color in [
            (-0.13, "placed_joint90_ttft_ms", "TTFT", "#913d29"),
            (0.13, "placed_joint90_tpot_ms", "TPOT", "#12626b"),
        ]:
            baseline = float(trials[workload, "cpu"][field])
            values = [100 * (float(trials[workload, role][field]) / baseline - 1) for role in roles]
            ax.scatter(values, [i + offset for i in range(4)], color=color, label=label, s=44, zorder=3)
        ax.axvline(0, color="#87969d", lw=1)
        ax.grid(axis="x", alpha=0.16)
        ax.set(yticks=range(4), yticklabels=labels, title=f"Workload {workload}", xlim=(-6, 10),
               ylim=(3.55, -0.55), xlabel="Latency change")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].legend(loc="lower right", frameon=False)
    fig.suptitle("Moving the SSD predictor  ·  relative to the A100-host CPU", weight="bold", color=INK)
    fig.savefig(HERE / "figures" / "verification" / "ssd-predictor-placement.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    november()
    predictors()
