"""tpot26/goodput_abs_causes_logosl.png with the follow-up workloads A/B/C marked.

Each pick is (ISL, OSL, rate): rate = second-best layout's last passing rate - 0.5 rps.
Reads tpot26/goodput.csv; no re-analysis.  python picks_plot.py
"""

import csv
from pathlib import Path

import plots
from analyze import S

HERE = Path(__file__).resolve().parent
OUT = HERE / "tpot26"
PICKS = [("A", 576, 1472, 5.0), ("B", 1728, 320, 8.5), ("C", 1984, 64, 11.5)]


def load_table(path):
    table = []
    for r in csv.DictReader(open(path)):
        table.append({"layout": r["layout"], "isl": int(r["isl"]),
                      "goodput_rps": float(r["goodput_rps"]) if r["goodput_rps"] else None,
                      "goodput_kind": r["goodput_kind"], "fail_cause": r["fail_cause"] or None})
    return table


def main():
    table = load_table(OUT / "goodput.csv")
    layouts = [lay for lay in ["1p3d", "2p2d", "3p1d", "coloc"] if any(t["layout"] == lay for t in table)]
    plots.OUT = OUT
    plots.TAG = "TPOT SLO 26 ms (re-scored)"
    save = plots.save

    def annotate_and_save(fig, name):
        ax = fig.axes[0]
        for i, (tag, isl, osl, rate) in enumerate(PICKS):
            assert isl + osl == S
            ax.axvline(osl, color="red", ls="--", lw=1.0, alpha=0.8, zorder=2)
            ax.plot([osl / 1.15, osl * 1.15], [rate, rate], "-", color="red", lw=2.4, zorder=4,
                    label="picked rate (A/B/C)" if i == 0 else None)
            # label in the headroom above the data, just right of its line (x in data, y in axes coords)
            ax.annotate(f"{tag}: ISL={isl}, OSL={osl}\n@ {rate:g} rps", (osl, 0.98),
                        xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
                        color="red", fontsize=8, va="top", ha="left")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.18)  # headroom for the labels
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.86))
        save(fig, name)

    plots.save = annotate_and_save
    plots.goodput_abs_causes_logosl(table, layouts, name="goodput_abs_causes_logosl_picks")


if __name__ == "__main__":
    main()
