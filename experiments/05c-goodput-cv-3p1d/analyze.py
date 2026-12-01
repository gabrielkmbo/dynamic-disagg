"""Experiment 5c analysis (5b's method, layout 3P1D): goodput against CV and the 2P2D -> 3P1D switch verdict.

    PYTHONPATH=<repo>:<plot overlay> python experiments/05c-goodput-cv-3p1d/analyze.py [--stage cv]

Copied from experiments/05b-goodput-cv/analyze.py; changed: layout 3P1D, its verdict, and goodput_cv_3layouts.png
(coloc and 2P2D read from 5b's series.csv, read-only).

Reads raw/<stage>/*.jsonl and replays each series' ladder the way run.py did (run.rate_status, ladder.walk), so the
runs used are the same: per (rate, seed) the first clean run, else the flagged rerun.
- A rate passes at >= 90% pooled attainment over seeds 1234 and 2345 (2,000 requests); it fails without seed 2345 if
  seed 1234 is below 80%.
- Bracket = (last pass, first fail); crossing = linear 90% crossing between them, on pooled attainment (seed 1234's alone
  when seed 2345 was skipped).
- Verdict, fixed by the user before any 5c run, against 5b's measured 2P2D (CV 1: last pass 12.0, first fail 13.0;
  CV 4: first fail 1.6, unbracketed below):
  confirmed  2P2D's 12.0 > 3P1D's first fail at CV 1, and 3P1D's last pass at CV 4 > 1.6;
  refuted    3P1D's last pass >= 13.0 at CV 1, or 3P1D fails at every rate down to 1.6 at CV 4;
  partial    otherwise (the brackets overlap at either CV).
Writes goodput_cv.csv (one row per run), series.csv, summary.json, goodput_cv_3layouts.png, attainment_rate.png.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import ladder  # noqa: E402
import run  # noqa: E402

LAYOUTS = ["3p1d"]
EXP5B = HERE.parent / "05b-goodput-cv"
TWO_P2D = dict(cv1_last_pass=12.0, cv1_first_fail=13.0, cv4_first_fail=1.6)   # 5b, fixed in the criterion
CVS = [1, 2, 4]
NAMES = {"coloc": "4 colocated", "2p2d": "2P / 2D", "3p1d": "3P / 1D"}
COLORS = {"coloc": "#264653", "2p2d": "#e9a33b", "3p1d": "#c75c48"}
MARKERS = {"coloc": "o", "2p2d": "^", "3p1d": "D"}
EXP4_CV1 = {"coloc": 9.50, "2p2d": 12.23, "3p1d": 5.76}   # experiment 4, ISL 1728, TPOT 26 ms (60 s runs)


def causes(path):
    """(ttft only, tpot only, both, not completed) among this run's failing requests."""
    c = [0, 0, 0, 0]
    with open(path) as fh:
        h = json.loads(next(fh))
        cfg = h["config"]
        for line in fh:
            r = json.loads(line)
            if r["done_t"] <= 0 or len(r["tokens"]) != r["output_len"]:
                c[3] += 1
                continue
            a, b = r["ttft"] > cfg["ttft_slo_s"], r["tpot"] > cfg["tpot_slo_s"]
            if a and b:
                c[2] += 1
            elif a:
                c[0] += 1
            elif b:
                c[1] += 1
    c[3] += cfg["n_planned"] - cfg["n_dispatched"]   # never dispatched (early stop)
    return c


def rate_view(plan, cv, rate):
    verdict, _, hs = run.rate_status(plan, cv, rate)
    n = sum(h["config"]["n_planned"] for h in hs.values())
    pooled = 100 * sum(h["summary"]["n_ok"] for h in hs.values()) / n if hs else None
    return dict(rate=rate, passed=verdict, pooled_pct=pooled, seeds={s: h["summary"]["attainment_pct"] for s, h in hs.items()},
                tags={s: h["config"]["tag"] for s, h in hs.items()})


def series(stage, layout, cv):
    """Replay the ladder: the rates tested, bracket, crossing (None if unbracketed or unfinished)."""
    plan = dict(stage=stage, layout=layout)
    center, passed, views = run_center(layout, cv), {}, []
    while (r := ladder.walk(center, passed)[0]) is not None:
        v = rate_view(plan, cv, r)
        if v["passed"] is None:
            break
        passed[r] = v["passed"]
        views.append(v)
    _, P, F = ladder.walk(center, passed)
    done = ladder.walk(center, passed)[0] is None
    extension = False
    if done and P is None:
        # Unbracketed below the ladder floor: add the extension rates on disk (ext_2p2d_cv4.py). They are seed 1234
        # only unless seed 2345 has been run at that rate too, in which case the pooled rule applies.
        tested = {v["rate"] for v in views}
        extra = sorted({float(p.stem.split("_r")[1].split("_s")[0]) for p in
                        (HERE / "raw" / stage).glob(f"{layout}_cv{cv:g}_r*_s1234*.jsonl")} - tested)
        for r in extra:
            has2 = run.usable(stage, run.tag_of(layout, cv, r, 2345)) is not None
            v = rate_view(dict(plan, seeds=list(run.SEEDS) if has2 else [1234]), cv, r)
            if v["passed"] is not None:
                v["single_seed"] = not has2
                views.append(v)
                extension = True
        if extension:
            P = max((v["rate"] for v in views if v["passed"]), default=None)
            F = min((v["rate"] for v in views if not v["passed"] and (P is None or v["rate"] > P)), default=None)
    att = {v["rate"]: v["pooled_pct"] for v in views}
    X = None
    if P is not None and F is not None:
        a, b = att[P], att[F]
        X = P + (F - P) * (a - 90) / (a - b) if a != b else P
    return dict(layout=layout, cv=cv, center=center, views=views, last_pass=P, first_fail=F, crossing=X, done=done,
                extension=extension)


def run_center(layout, cv):
    import stage
    return stage.CENTERS[(layout, cv)]


def verdict(S):
    c1, c4 = S.get(("3p1d", 1), {}), S.get(("3p1d", 4), {})
    P1, F1, P4 = c1.get("last_pass"), c1.get("first_fail"), c4.get("last_pass")
    if (P1 is not None and P1 >= TWO_P2D["cv1_first_fail"]) or (c4 and (P4 is None or P4 < TWO_P2D["cv4_first_fail"])):
        return "refuted"
    if F1 is not None and TWO_P2D["cv1_last_pass"] > F1 and P4 is not None and P4 > TWO_P2D["cv4_first_fail"]:
        return "confirmed"
    return "partial"


def series_5b():
    """{(layout, cv): dict(last_pass, first_fail, crossing)} from 5b's series.csv (read-only)."""
    out = {}
    with (EXP5B / "series.csv").open() as f:
        for r in csv.DictReader(f):
            num = lambda k: float(r[k]) if r[k] not in ("", "None") else None  # noqa: E731
            out[(r["layout"], int(r["cv"]))] = dict(last_pass=num("last_pass"), first_fail=num("first_fail"),
                                                     crossing=num("crossing"))
    return out


def fig_3layouts(S, out):
    """Goodput vs CV for coloc and 2P2D (5b) and 3P1D (5c), on one vertical line per CV: 90% crossing, bar from last
    pass to first fail, and a downward arrow at the lowest failing rate for an unbracketed series."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = dict(series_5b())
    data.update({k: v for k, v in S.items()})
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for lay in ["coloc", "2p2d", "3p1d"]:
        xs, ys = [], []
        for cv in CVS:
            s = data.get((lay, cv))
            if not s:
                continue
            P, F, X = s["last_pass"], s["first_fail"], s["crossing"]
            if P is not None and F is not None:
                ax.plot([cv, cv], [P, F], color=COLORS[lay], lw=7, alpha=0.55, solid_capstyle="butt")
            if X is not None:
                xs.append(cv)
                ys.append(X)
            elif P is None and F is not None:
                ax.annotate("", xy=(cv, 0.02), xytext=(cv, F), arrowprops=dict(arrowstyle="->", color=COLORS[lay], lw=2))
                ax.scatter([cv], [F], color=COLORS[lay], marker="_", s=220, lw=3)
                ax.annotate(f"{NAMES[lay]} < {F:g}\n(unbracketed)", (cv, F), xytext=(-10, 14), textcoords="offset points",
                            fontsize=7.5, ha="right", color="#333")
        # join only neighbouring CVs: a CV that wasn't measured (3P1D CV 2) leaves a gap, not a line through it
        idx = [CVS.index(x) for x in xs]
        for i in range(len(xs) - 1):
            if idx[i + 1] == idx[i] + 1:
                ax.plot(xs[i:i + 2], ys[i:i + 2], color=COLORS[lay], lw=2, zorder=3)
        ax.plot(xs, ys, color=COLORS[lay], lw=0, marker=MARKERS[lay], ms=8, mec="white", mew=1.5,
                label=NAMES[lay] + (" (5c)" if lay == "3p1d" else " (5b)"), zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(CVS, [str(c) for c in CVS])
    ax.set_xlabel("CV of inter-arrival gaps")
    ax.set_ylabel("goodput, workload B (req/s, 90% crossing)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Bars: last pass to first fail; arrow: unbracketed below (fails at its lowest rate)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "goodput_cv_3layouts.png", dpi=150)
    fig.savefig(out / "goodput_cv_3layouts.pdf")
    plt.close(fig)


def figures(S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for k, lay in enumerate(LAYOUTS):
        xs = [cv * (0.94 if k == 0 else 1.06) for cv in CVS]
        rows = [S.get((lay, cv)) for cv in CVS]
        for x, s in zip(xs, rows):
            if s and s["last_pass"] is not None and s["first_fail"] is not None:
                ax.plot([x, x], [s["last_pass"], s["first_fail"]], color=COLORS[lay], lw=7, alpha=0.6,
                        solid_capstyle="butt")
        for x, s in zip(xs, rows):   # unbracketed below: an upper bound at its lowest failing rate
            if s and s["last_pass"] is None and s["first_fail"] is not None:
                ax.annotate("", xy=(x, s["first_fail"] * 0.55), xytext=(x, s["first_fail"]),
                            arrowprops=dict(arrowstyle="->", color=COLORS[lay], lw=2))
                ax.scatter([x], [s["first_fail"]], color=COLORS[lay], marker="_", s=200, lw=3)
                ax.annotate(f"< {s['first_fail']:g} (fails at the ladder floor)", (x, s["first_fail"]),
                            xytext=(-6, 8), textcoords="offset points", fontsize=7.5, ha="right", color="#333")
        for x, s in zip(xs, rows):
            if s and s.get("extension") and s["crossing"] is not None:
                single = any(v.get("single_seed") for v in s["views"])
                ax.annotate("extended ladder" + (", seed 1234 only" if single else ""), (x, s["crossing"]),
                            xytext=(-8, -14), textcoords="offset points", fontsize=7.5, ha="right", color="#333")
        ys = [s["crossing"] if s and s["crossing"] is not None else float("nan") for s in rows]
        ax.plot(xs, ys, color=COLORS[lay], lw=2, marker=MARKERS[lay], ms=8, mec="white", mew=1.5,
                label=f"{NAMES[lay]} (bar: last pass to first fail; marker: 90% crossing)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(CVS, [str(c) for c in CVS])
    ax.set_xlabel("CV of inter-arrival gaps")
    ax.set_ylabel("goodput, workload B (req/s at >= 90% pooled)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    plt.close(fig)   # 5c's goodput figure is goodput_cv_3layouts.png
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, cv in zip(axes, CVS):
        for lay in LAYOUTS:
            s = S.get((lay, cv))
            if not s or not s["views"]:
                continue
            vs = sorted(s["views"], key=lambda v: v["rate"])
            ax.plot([v["rate"] for v in vs], [v["pooled_pct"] for v in vs], color=COLORS[lay], lw=2,
                    marker=MARKERS[lay], ms=8, mec="white", mew=1.5, label=f"{NAMES[lay]} (pooled)")
            for v in vs:
                for seed, a in v["seeds"].items():
                    ax.scatter([v["rate"]], [a], color=COLORS[lay], s=22, alpha=0.8, marker="x", zorder=4)
        ax.axhline(90, ls="--", color="#777", lw=1)
        ax.set_title(f"CV {cv}", fontsize=10)
        ax.set_xlabel("rate (req/s)")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    axes[0].set_ylabel("joint attainment (%)")
    fig.suptitle("Workload B, TTFT 443 ms and TPOT 26 ms: pooled over 2 seeds (line), per seed (x); dashed 90%",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "attainment_rate.png", dpi=150)
    fig.savefig(out / "attainment_rate.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="cv")
    args = ap.parse_args()
    rows = []
    for path in sorted((HERE / "raw" / args.stage).glob("*.jsonl")):
        h = json.loads(path.open().readline())
        if not h.get("summary", {}).get("done"):
            continue
        c, s = h["config"], h["summary"]
        tt, tp, both, nc = causes(path)
        rows.append(dict(tag=c["tag"], layout=c["layout"], cv=c["cv"], rate=c["rate"], seed=c["seed"],
                         attainment_pct=round(s["attainment_pct"], 2), n_ok=s["n_ok"], n=c["n_planned"],
                         n_dispatched=c["n_dispatched"], early_stopped=c["early_stopped"],
                         realized_gap_cv=round(c["realized_gap_cv"], 4), arrival_sha256=c["arrival_sha256"][:16],
                         ttft_p90_ms=round(1e3 * s.get("ttft_p90", 0), 1), tpot_p90_ms=round(1e3 * s.get("tpot_p90", 0), 2),
                         fail_ttft_only=tt, fail_tpot_only=tp, fail_both=both, fail_not_completed=nc,
                         cotenancy_samples=c["cotenancy"]["n_samples"],
                         cotenancy_foreign=c["cotenancy"]["n_foreign_samples"],
                         drain_timed_out=c["drain_timed_out"], source_sha256=c["source_sha256"][:12],
                         engine=c["engine"], nccl=c["nccl_max_p2p_nchannels"], model_revision=c["model_revision"][:12]))
    if rows:
        with (HERE / "goodput_cv.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    S = {(lay, cv): series(args.stage, lay, cv) for lay in LAYOUTS for cv in CVS}
    S = {k: v for k, v in S.items() if v["views"]}
    with (HERE / "series.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layout", "cv", "center", "last_pass", "first_fail", "crossing", "done", "rates (pooled %; seeds)"])
        for (lay, cv), s in sorted(S.items()):
            w.writerow([lay, cv, s["center"], s["last_pass"], s["first_fail"],
                        None if s["crossing"] is None else round(s["crossing"], 3), s["done"],
                        "; ".join(f"{v['rate']:g}: {v['pooled_pct']:.1f} {v['seeds']}" for v in s["views"])])
    out = dict(verdict=verdict(S), series={f"{lay}_cv{cv}": {k: v for k, v in s.items() if k != "views"} | dict(
        views=s["views"]) for (lay, cv), s in S.items()}, exp4_cv1=EXP4_CV1,
        source_sha256=sorted({r["source_sha256"] for r in rows}),
        cotenancy=dict(runs=len(rows), runs_with_foreign=sum(r["cotenancy_foreign"] > 0 for r in rows),
                       samples=sum(r["cotenancy_samples"] for r in rows)))
    (HERE / "summary.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    if S:
        figures(S, HERE)
        fig_3layouts(S, HERE)
    print(f"verdict: {out['verdict']}")
    for (lay, cv), s in sorted(S.items()):
        X = "-" if s["crossing"] is None else f"{s['crossing']:.2f}"
        print(f"{lay:5s} cv {cv}: pass {s['last_pass']} fail {s['first_fail']} crossing {X} done {s['done']} "
              f"rates {[(v['rate'], round(v['pooled_pct'], 1)) for v in s['views']]}")


if __name__ == "__main__":
    main()
