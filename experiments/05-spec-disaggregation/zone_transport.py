"""Compare measured and modeled KV paths on Jan's traces. Run in the experiment directory."""

import argparse
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pd_replay import KV_BYTES_PER_TOKEN, apply_workload, arrival_times, load_workload, merge, trace_hash
from plot_physical_pd import score
from score import HERE, presets, summarize, write_table
from sim.link import Link

ZONES = ("local", "cross")
PROTOCOLS = ("tcp", "ssh")
ZONE_STARTUP_MS = 0.05


def link_for(samples, workload, zone):
    """Remove the small-frame round trip from bulk time and add one-way startup."""
    size = presets()[workload]["isl"] * KV_BYTES_PER_TOKEN
    warm = [r for r in samples if r["repeat"] > 0]
    small = [r["seconds"] for r in warm if r["bytes"] == 1]
    large = [r["seconds"] for r in warm if r["bytes"] == size]
    if len(small) != 25 or len(large) != 5:
        raise ValueError("incomplete link calibration")
    rtt = median(small)
    startup = rtt / 2 + (ZONE_STARTUP_MS / 1000 if zone == "local" else 0)
    return Link(8 * size / (median(large) - rtt) / 1e9, startup)


def replay(w, profiles, link, shared):
    """Andrew's merge with either his independent streams or one shared byte budget."""
    p = presets()[w]
    args = argparse.Namespace(workload=w, trace=None)
    apply_workload(args)
    trace = load_workload(args.trace, p["n"])
    prefill = profiles[w]["tpu"]["prefill"]
    decode = profiles[w]["gpu"]["decode"]
    for source in (prefill, decode):
        if source["header"]["trace_sha256"] != trace_hash(trace) or source["header"]["seed"] != p["seed"]:
            raise ValueError("profile does not match Jan's workload")
    costs = {rid: (comp, pack) for rid, comp, pack in prefill["costs"]}
    steps = {(kind, rows): dt for kind, rows, dt in decode["costs"]}
    np = 1 if w == "A" else 2
    slots = decode["header"]["max_slots"]
    if slots != 64:
        raise ValueError("wrong A100 decode capacity")
    available = 0.0

    def duration(_src, _dst, tokens):
        return link.transfer_s(tokens * KV_BYTES_PER_TOKEN)

    def serialized(src, dst, tokens, posted):
        nonlocal available
        available = max(posted, available) + duration(src, dst, tokens) - link.latency_s
        return available + link.latency_s

    recs = merge(
        trace,
        arrival_times(trace, p["rate"], p["seed"]),
        [costs] * np,
        [steps] * (4 - np),
        duration,
        slots,
        transfer_done=serialized if shared else None,
    )
    if len(recs) != p["n"] or any(len(r.token_times) != p["osl"] for r in recs):
        raise ValueError("calculator returned an incomplete trace")
    return [dict(rid=r.rid, ttft_ms=1000 * r.ttft, tpot_ms=1000 * r.tpot) for r in recs]


def measurements(bundle, name, w, arm):
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        files = ["requests.jsonl"]
        if arm != "native":
            files.extend(f"kv-{i}.jsonl" for i in range(1 if w == "A" else 2, 4))
        for fname in files:
            (dest / fname).write_bytes(bundle.read(f"{name}/{fname}"))
        summary, tokens, _, points = score(w, arm, dest / "requests.jsonl", dest / "score.csv")
    return points, tokens, summary


def cache_hashes(bundle, prefix):
    return {
        r["rid"]: r["sha256"]
        for file in bundle.namelist()
        if file.startswith(prefix + "/kv-") and file.endswith(".jsonl")
        for r in map(json.loads, bundle.read(file).splitlines())
    }


def compare(w, zone, protocol, mode, points, baseline, link=None):
    p = presets()[w]
    if len(points) != p["n"] or {r["rid"] for r in points} != set(range(p["n"])):
        raise ValueError("offered denominator changed")
    result, _ = summarize(points, p["ttft"], p["tpot"])
    t, d = baseline["joint90_ttft_ms"], baseline["joint90_tpot_ms"]
    strict = sum(r["ttft_ms"] < t and r["tpot_ms"] < d for r in points)
    meets = sum(r["ttft_ms"] <= t and r["tpot_ms"] <= d for r in points)
    return dict(
        workload=w,
        zone=zone,
        protocol=protocol,
        mode=mode,
        link_gbps=link.bandwidth_gbps if link else "",
        link_startup_ms=1000 * link.latency_s if link else "",
        native_ttft_ms=t,
        native_tpot_ms=d,
        below_both=strict,
        at_or_below_both=meets,
        win=int(10 * strict >= 9 * p["n"]),
        native_pair_pct=100 * meets / p["n"],
        full_matches_native="",
        full_matches_ssh="",
        kv_matches_ssh="",
        verified_kv_bytes="",
        late_messages="",
        **result,
    )


def run(inputs, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    sensitivity = []
    with (
        ZipFile(inputs) as new,
        ZipFile(HERE / "physical-pd.zip") as old,
        gzip.open(HERE / "pd-profiles.json.gz", "rt") as f,
    ):
        profiles = json.load(f)
        for w, p in presets().items():
            _, native_ids, baseline = measurements(old, f"native-{w}", w, "native")
            for gbps in (
                0.5,
                1,
                2,
                3,
                3.5,
                3.6,
                3.7,
                4,
                5,
                6,
                10,
                15,
                20,
                25,
                30,
                40,
                42,
                44,
                46,
                48,
                50,
                70,
                100,
                200,
            ):
                pts = replay(w, profiles, Link(gbps, ZONE_STARTUP_MS / 1000), True)
                fast = sum(
                    q["ttft_ms"] < baseline["joint90_ttft_ms"] and q["tpot_ms"] < baseline["joint90_tpot_ms"]
                    for q in pts
                )
                sensitivity.append(dict(workload=w, shared_gbps=gbps, below_both=fast, offered=p["n"]))
            ssh, ssh_ids, summary = measurements(old, f"physical-{w}", w, "physical")
            row = compare(w, "cross", "ssh", "physical", ssh, baseline)
            row.update(
                full_matches_native=sum(a == b for a, b in zip(ssh_ids, native_ids, strict=True)),
                verified_kv_bytes=summary["kv_verified_bytes"],
            )
            rows.append(row)
            if f"direct-{w}/requests.jsonl" in new.namelist():
                pts, ids, summary = measurements(new, f"direct-{w}", w, "direct")
                row = compare(w, "cross", "tcp", "physical", pts, baseline)
                row.update(
                    full_matches_native=sum(a == b for a, b in zip(ids, native_ids, strict=True)),
                    full_matches_ssh=sum(a == b for a, b in zip(ids, ssh_ids, strict=True)),
                    verified_kv_bytes=summary["kv_verified_bytes"],
                )
                direct_kv, ssh_kv = cache_hashes(new, f"direct-{w}"), cache_hashes(old, f"physical-{w}")
                row["kv_matches_ssh"] = sum(direct_kv[i] == ssh_kv[i] for i in range(p["n"]))
                rows.append(row)
            for zone in ZONES:
                for protocol in PROTOCOLS:
                    src = f"probes/{zone}-{protocol}.jsonl"
                    if src not in new.namelist():
                        continue
                    samples = [json.loads(s) for s in new.read(src).splitlines()]
                    link = link_for(samples, w, zone)
                    for mode in ("calculator", "shared"):
                        rows.append(
                            compare(
                                w,
                                zone,
                                protocol,
                                mode,
                                replay(w, profiles, link, mode == "shared"),
                                baseline,
                                link,
                            )
                        )
                    record = f"sim/{zone}-{protocol}-{w}.jsonl"
                    if record in new.namelist():
                        lines = list(map(json.loads, new.read(record).splitlines()))
                        head, pts = lines[0], lines[1:]
                        cfg = head["config"]
                        split = 3 if w == "A" else 2
                        if (
                            not isclose(
                                cfg["sim"]["inter"]["bandwidth_gbps"], link.bandwidth_gbps, rel_tol=1e-12
                            )
                            or not isclose(cfg["sim"]["inter"]["latency_s"], link.latency_s, rel_tol=1e-12)
                            or cfg["prefill_ranks"] != list(range(split, 4))
                            or cfg["decode_ranks"] != list(range(split))
                            or cfg["max_slots"] != 64
                            or cfg["rate"] != p["rate"]
                            or cfg["seed"] != p["seed"]
                            or cfg["trace_sha256"] != baseline["trace_sha256"]
                            or head["summary"]["n_completed"] != p["n"]
                        ):
                            raise ValueError(f"unmatched live simulation {record}")
                        row = compare(w, zone, protocol, "live", pts, baseline, link)
                        row["late_messages"] = json.dumps(cfg["sim"]["late"], sort_keys=True)
                        rows.append(row)
    write_table(output / "zone-transport.csv", rows)
    plot(rows, output / "zone-transport.png")
    write_table(output / "zone-bandwidth.csv", sensitivity)
    plot_bandwidth(sensitivity, output / "zone-bandwidth.png")


def plot_bandwidth(rows, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.80, bottom=0.16)
    ax.axhline(90, color="#50575b", ls="--", lw=1)
    for w, color in zip("ABC", ("#087665", "#a55027", "#386080")):
        data = [r for r in rows if r["workload"] == w]
        ax.plot(
            [r["shared_gbps"] for r in data],
            [100 * r["below_both"] / r["offered"] for r in data],
            color=color,
            marker="o",
            ms=3.5,
            lw=1.8,
            label=w,
        )
    ax.set(
        xscale="log",
        ylim=(-3, 104),
        yticks=[0, 25, 50, 75, 90, 100],
        xticks=[0.5, 1, 2, 4, 10, 25, 50, 100, 200],
        xlabel="Effective shared bandwidth (Gb/s, log scale)",
        ylabel="Requests below both bounds (%)",
    )
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.14)
    ax.legend(loc="center right", title="Workload", frameon=True)
    fig.suptitle("How much shared bandwidth does mixed serving need?", fontsize=16, weight="bold", y=0.98)
    fig.text(
        0.5,
        0.88,
        "Modeled at 50 µs one-way startup against the measured all-A100 joint-90 pair",
        ha="center",
        fontsize=10,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


def plot(rows, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    by = {(r["zone"], r["protocol"], r["mode"], r["workload"]): r for r in rows}
    groups = (
        ("physical", "Real KV transfer"),
        ("live", "Clock-adjusted simulator"),
        ("calculator", "Andrew’s calculator"),
        ("shared", "Shared-link calculator"),
    )
    cmap = LinearSegmentedColormap.from_list("attainment", ["#fff4eb", "#f3c393", "#bccfc8", "#39847b"])
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.75, bottom=0.22, wspace=0.15)
    for ax, (mode, title) in zip(axes, groups):
        for y, (zone, protocol) in enumerate(
            (("cross", "ssh"), ("cross", "tcp"), ("local", "ssh"), ("local", "tcp"))
        ):
            for x, w in enumerate("ABC"):
                r = by.get((zone, protocol, mode, w))
                color = cmap(r["native_pair_pct"] / 100) if r else "#f2f3f2"
                ax.add_patch(
                    Rectangle(
                        (x - 0.49, y - 0.48),
                        0.98,
                        0.96,
                        facecolor=color,
                        edgecolor="#005046" if r and r["win"] else "white",
                        linewidth=2.6 if r and r["win"] else 1,
                    )
                )
                label = f"{r['native_pair_pct']:.1f}%" if r else "—"
                ax.text(
                    x,
                    y,
                    label,
                    ha="center",
                    va="center",
                    fontsize=11,
                    weight="bold" if r and r["win"] else "normal",
                    color="white" if r and r["native_pair_pct"] > 88 else "#163239",
                )
        ax.set(
            xlim=(-0.52, 2.52),
            ylim=(3.53, -0.55),
            xticks=range(3),
            xticklabels=list("ABC"),
            yticks=range(4),
            yticklabels=["Cross-region SSH", "Cross-region TCP", "Same-zone SSH", "Same-zone TCP"],
        )
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=12, weight="bold", pad=12)
    fig.suptitle("When does TPU prefill + A100 decode beat all-A100?", fontsize=19, weight="bold", y=0.98)
    fig.text(
        0.55,
        0.85,
        "Share of offered requests meeting both measured all-A100 latency bounds",
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.55,
        0.105,
        "Outlines mark at least 90% strictly below both reference bounds. A dash means no measurement.",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.55,
        0.045,
        "Same-zone links use host-loopback calibrations plus 50 µs modeled startup. A / B / C use 900 / 510 / 690 requests.",
        ha="center",
        fontsize=10,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=HERE / "zone-transport.zip")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    run(args.inputs, args.out)
