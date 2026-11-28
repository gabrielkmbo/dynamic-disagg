"""Replay the ten measured arrivals using isolated compute and independent transport probes.

The verifier host drives the real protocol. Controls and KV measured on different
clocks are never subtracted; both calibration and scoring use round-trip durations.
Counterfactual links replace only cross-host communication. All compute inputs come
from isolated exact-greedy experiments, independently of the loaded traces.
"""

import argparse
from collections import defaultdict
import csv
import math
import json
from pathlib import Path
from statistics import median

from experiment_paths import RESULTS, RUNS, input_path
from exact_replay import Corpus, checked_samples, role_slots
from score import presets, summarize, write_table
from spec_replay import DRAFT_KV, TARGET_KV, arrival_trace, wire
from ssd import records
from transport import LINKS, delay_ms


class Protocol:
    def __init__(self, rows):
        self.control = {}
        self.bulk = {}
        self.device_fits = {}
        for r in rows:
            if r["case"] == "controls":
                self.control[r["op"]] = median(r["rtt_ms"])
        for op in ("import", "export"):
            a, b = sorted(
                (r for r in rows if r["op"] == op and r["case"].startswith("fit-")),
                key=lambda r: r["body_bytes"],
            )
            slope = (median(b["rtt_ms"]) - median(a["rtt_ms"])) / (
                b["body_bytes"] - a["body_bytes"]
            )
            if slope <= 0:
                raise ValueError("bulk calibration has a nonpositive slope")
            self.bulk[op] = median(a["rtt_ms"]) - a["body_bytes"] * slope, slope

    def fit_other_workloads(self, edges):
        """Fit device-to-device costs on the two other Jan shapes for each held-out case."""
        by_path = defaultdict(dict)
        for r in edges:
            by_path[r["role"], r["source"], r["destination"]][r["workload"]] = (
                r["bytes"],
                r["device_handoff_p50_ms"],
            )
        for path, points in by_path.items():
            for held_out in presets():
                anchors = sorted(pair for w, pair in points.items() if w != held_out)
                if len(anchors) != 2:
                    continue
                (a, t0), (b, t1) = anchors
                slope = max(0.0, (t1 - t0) / (b - a))
                base = max(0.0, ((t0 - a * slope) + (t1 - b * slope)) / 2)
                self.device_fits[(held_out, *path)] = (base, slope)

    def rpc(self, link, op="propose"):
        link = link.removesuffix("-loo")
        if link == "compute-only":
            return 0.0
        if link in ("framed-ssh", "framed-ssh-serialized"):
            return self.control[op]
        return 2 * delay_ms(link, 16)

    def handoff(self, link, src, dst, size, w=None, role=None):
        if link == "compute-only":
            return 0.0
        if link.endswith("-loo"):
            base, slope = self.device_fits[w, role, src, dst]
            return base + size * slope
        if src == dst:
            return wire(src + ".0", dst + ".1", "intra", size)
        if link in ("framed-ssh", "framed-ssh-serialized"):
            base, slope = self.bulk["import" if src == "G" else "export"]
            return max(0.0, base + size * slope)
        return delay_ms(link, size) + delay_ms(link, 8)


def decode(corpus, protocol, w, mode, link, remote, sample, durations, lookup=None):
    """A filled next-round branch bypasses the next neural proposal on a hit."""
    rounds = sample["rounds"]
    propose = protocol.rpc(link) if remote else 0.0
    forecast = protocol.rpc(link, "forecast") if remote else 0.0
    resolve = protocol.rpc(link, "resolve") if remote else 0.0
    elapsed = lookup_free = 0.0
    saved = False
    for i, (width, _, _, _, calls, hit) in enumerate(rounds):
        draft, verify = durations[i]
        if width and not saved:
            elapsed += draft + propose
        saved = False
        start = elapsed
        elapsed += verify
        if mode != "ssd" or not calls:
            continue
        if lookup is None:
            # The original host policy runs before the verifier task is dispatched.
            elapsed += calls * corpus.ngram[w]
            ready_after_dispatch = 0.0
        else:
            if lookup_free > start:
                continue
            ready_after_dispatch = lookup(hit is not None, i)
            lookup_free = start + ready_after_dispatch
            if ready_after_dispatch >= verify:
                continue
        if hit is not None and i + 1 < len(rounds):
            elapsed += (
                max(0.0, ready_after_dispatch + forecast + durations[i + 1][0] - verify)
                + resolve
            )
            saved = hit
    return elapsed


def fit_predictors(samples):
    """Fit CPU lookup time per outcome type, leaving the evaluated request ID out."""
    fitted = {}
    for w in presets():
        for v, origin in (("G", "a100"), ("T", "v6e")):
            for rid in range(10):
                for produced in (False, True):
                    rs = [
                        r
                        for r in samples
                        if r["workload"] == w
                        and r["origin"] == origin
                        and r["rid"] != rid
                        and r["ready"] is produced
                    ]
                    if not rs:
                        rs = [
                            r
                            for r in samples
                            if r["origin"] == origin
                            and r["rid"] != rid
                            and r["ready"] is produced
                        ]
                    fitted[w, v, rid, produced] = tuple(
                        median(r[k] for r in rs)
                        for k in ("local_ms", "remote_compute_ms", "remote_rtt_ms")
                    )
    return fitted


def simulate(corpus, protocol, w, p, arch, slots, mode, link, light=None):
    pfree = [0.0] * 4
    turn = 0.0
    v = slots[3]
    rpc = protocol.rpc(link) if len(set(slots)) > 1 else 0.0
    rows, flags = [], set()
    for rid, due in enumerate(arrival_trace(dict(p, n=10))):
        ids = role_slots(arch, 0, rid)
        tp, dp, d, _ = ids
        chips = tuple(slots[i] for i in ids)
        group, flag = corpus.source(w, chips, "SD", False, seed=p["seed"] + rid)
        if not group:
            raise ValueError(f"missing compute profile for {w}/{slots}/{rid}")
        sample = group[0]
        flags.add(flag)
        tpf, dpf, costs = corpus.stage_costs(w, slots, ids, sample)
        first = max(due, pfree[tp]) + tpf + (rpc if slots[tp] != v else 0.0)
        draft_at = (
            max(due, turn if dp == d else pfree[dp])
            + dpf
            + (rpc if slots[dp] != v else 0.0)
        )
        transfers = [(first, tp, 3, TARGET_KV)]
        if dp != d:
            transfers.append((draft_at, dp, d, DRAFT_KV))
        # The pinned lane admits one request at a time. All handoffs share a lock
        # per directed route on both endpoints of the physical runner.
        routes = {}
        ready = max(first, draft_at, turn)

        def transfer_order(item):
            at, src, _, _ = item
            return (
                max(turn, at),
                (slots[src] != v if link == "framed-ssh-serialized" else False),
                at,
            )

        for at, src, dst, unit in sorted(transfers, key=transfer_order):
            path = slots[src], slots[dst]
            route = (
                "shared-stream"
                if link == "framed-ssh-serialized" and path[0] != path[1]
                else path
            )
            end = max(at, turn, routes.get(route, 0.0)) + protocol.handoff(
                link, *path, unit * p["isl"], w, "target" if dst == 3 else "draft"
            )
            if path[0] == path[1] and path[0] != v:
                end += rpc  # coordinator invokes a remote device-to-device copy
            routes[route] = end
            pfree[src] = end + (rpc if slots[src] != v else 0.0)  # source evict
            ready = max(ready, pfree[src])
        networked_draft = slots[d] != v

        def cpu_lookup(produced, index):
            local, peer, cloud = protocol.light[w, v, rid, produced]
            if light == "cpu":
                return local
            if link.removesuffix("-loo") in ("framed-ssh", "framed-ssh-serialized"):
                return cloud
            if link == "compute-only":
                return peer
            return (
                peer + delay_ms(link, sample["light_bytes"][index]) + delay_ms(link, 16)
            )

        elapsed = decode(
            corpus,
            protocol,
            w,
            mode,
            link,
            networked_draft,
            sample,
            costs,
            cpu_lookup if light else None,
        )
        last = ready + elapsed
        turn = last + (rpc if networked_draft else 0.0)  # final remote eviction
        rows.append(
            dict(rid=rid, ttft_ms=first - due, tpot_ms=(last - first) / (p["osl"] - 1))
        )
    result, _ = summarize(rows, p["ttft"], p["tpot"])
    result["trace_drain_s"] = last / 1000
    return result, "|".join(sorted(flags))


def handoff_scores(raw, protocol):
    """Actual device export, transfer and import, including token-divergent runs."""
    groups = defaultdict(list)
    seen = set()
    for r in records([raw]):
        key = (r["workload"], r["architecture"], r["slots"], r["mode"], r["rid"])
        if key in seen:
            raise ValueError(f"duplicated serving request in edge comparison: {key}")
        seen.add(key)
        tp, dp, d, v = r["role_chip_ids"]
        for role, src, dst, unit in (
            ("target", tp, v, TARGET_KV),
            ("draft", dp, d, DRAFT_KV),
        ):
            size = r[role + "_kv_bytes"]
            if src == dst and size == 0:
                continue
            if size != unit * r["isl"] or src == dst:
                raise ValueError(f"incorrect {role} cache at {key}")
            groups[r["workload"], role, r["slots"][src], r["slots"][dst], size].append(
                r[role + "_kv_ms"]
            )
    for (w, role, src, dst, size), samples in sorted(groups.items()):
        observed = median(samples)
        pred = protocol.handoff("framed-ssh", src, dst, size)
        yield dict(
            workload=w,
            role=role,
            source=src,
            destination=dst,
            bytes=size,
            measurements=len(samples),
            device_handoff_p50_ms=round(observed, 3),
            device_handoff_p90_ms=round(
                sorted(samples)[math.ceil(0.9 * len(samples)) - 1], 3
            ),
            predictor="configured intra-node fabric"
            if src == dst
            else "framed SSH host fit",
            predicted_ms=round(pred, 3),
            error_pct=round(100 * (pred / observed - 1), 2),
        )


def plot_validation(source, destination):
    """Compare the pre-calibrated SSH replay to exact, same-placement greedy trials."""
    import gzip
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    with gzip.open(source, "rt") as stream:
        rows = [
            r for r in csv.DictReader(stream)
            if r["link"] == "framed-ssh" and r["measured_source"] == "physical matrix"
            and r["placed_greedy_matches"] == "10" and len(set(r["slots"])) == 2
            and r["predictor"] == ("off" if r["mode"] == "sd" else "legacy-cpu")
        ]
    if not rows:
        raise ValueError("no mixed matrix trials with ten placement-greedy matches")

    palette = {
        (False, False): ("Token/control only", "#286b84"),
        (True, False): ("Target KV", "#a55026"),
        (False, True): ("Draft KV", "#46825c"),
        (True, True): ("Both caches", "#81558e"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.8))
    fig.subplots_adjust(left=.09, right=.975, bottom=.268, top=.75, wspace=.26)
    for axis, metric, scale, label in zip(
        axes, ("ttft", "tpot"), (1000, 1),
        ("Time to first token (s)", "Time per output token (ms)"), strict=True,
    ):
        points = []
        for r in rows:
            slots = r["slots"]
            route = (slots[0] != slots[3], r["architecture"] == "split-draft" and slots[1] != slots[2])
            observed = float(r[f"placed_{metric}_ms"]) / scale
            predicted = float(r[f"pred_{metric}_ms"]) / scale
            points.append((observed, predicted))
            color = palette[route][1]
            axis.scatter(observed, predicted, s=25, edgecolor=color, linewidth=.9,
                         facecolor=color if r["measured_status"] == "measured" else "none", alpha=.8)
        low = min(min(q) for q in points) / 1.22
        high = max(max(q) for q in points) * 1.22
        axis.fill_between([low, high], [low * .8, high * .8], [low * 1.2, high * 1.2],
                          color="#efefed", zorder=0)
        axis.plot([low, high], [low, high], "--", lw=.9, color="#627177", zorder=1)
        axis.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high),
                 aspect="equal", xlabel="Measured", ylabel="Predicted")
        for ax in (axis.xaxis, axis.yaxis):
            ax.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.set_minor_formatter(NullFormatter())
        axis.set_title(label, loc="left", fontweight="bold", fontsize=12)
        axis.grid(which="major", color="#d4d9da", lw=.5, alpha=.6)
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(.06, .94, "Can isolated compute and link timings predict a serving run?",
             fontsize=16, weight="bold", color="#163032")
    counts = {w:sum(r["workload"] == w for r in rows) for w in "ABC"}
    fig.text(.06, .885, "Real mixed GPU/TPU link  ·  Joint-90 bounds  ·  " +
             " / ".join(f"{w} {n}" for w, n in counts.items()) + " measured configurations", fontsize=10)
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=label)
               for label, color in palette.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .13),
               ncol=4, frameon=False, fontsize=9)
    fig.text(.06, .082, "The gray band is ±20% of measured latency. Outlined points match greedy with the same "
             "prefill and verifier placement.", fontsize=9)
    fig.text(.06, .047, "Filled points also match greedy computed entirely on the verifier’s hardware. Each point uses ten arrivals.", fontsize=9)
    fig.savefig(destination, dpi=170, facecolor="white")
    plt.close(fig)


def run(args):
    with args.probe.open() as f:
        probes = list(map(json.loads, f))
    protocol = Protocol(probes)
    edges = list(handoff_scores(args.raw, protocol))
    protocol.fit_other_workloads(edges)
    for r in edges:
        key = (r["workload"], r["role"], r["source"], r["destination"])
        fitted = protocol.device_fits.get(key)
        pred = fitted[0] + r["bytes"] * fitted[1] if fitted else None
        r["other_workloads_pred_ms"] = round(pred, 3) if pred is not None else ""
        r["other_workloads_error_pct"] = (
            round(100 * (pred / r["device_handoff_p50_ms"] - 1), 2)
            if pred is not None
            else ""
        )
    write_table(args.handoffs, edges)
    corpus = Corpus(checked_samples([args.profiles]))
    protocol.light = fit_predictors(list(records([args.cpu_probe])))
    params = presets()
    drains = defaultdict(dict)
    for rec in records([args.raw]):
        key = rec["workload"], rec["architecture"], rec["slots"], rec["mode"]
        drains[key][rec["rid"]] = rec["last_ms"] / 1000
    with args.measured.open() as f:
        observed = list(csv.DictReader(f))
    with args.baselines.open() as f:
        controls = defaultdict(list)
        for r in csv.DictReader(f):
            if r["depth"] == "4" and (
                r["origin"] == "matrix" or r["predictor"] in ("cpu", "peer-cpu")
            ):
                key = (
                    r["workload"],
                    r["architecture"],
                    r["slots"],
                    r["mode"],
                    r["predictor"],
                )
                controls[key].append(r)
    cases = []
    for r in observed:
        w, layout, slots, mode = (
            r["workload"],
            r["architecture"],
            r["slots"],
            r["mode"].lower(),
        )
        if not args.light:
            times = drains[w, layout, slots, mode]
            label = "legacy-cpu" if mode == "ssd" else "off"
            for control in controls.get((w, layout, slots, mode, label), [None]):
                cases.append(
                    (
                        r,
                        None,
                        round(max(times.values()), 3) if len(times) == 10 else "",
                        control,
                    )
                )
        if mode != "ssd":
            continue
        for light in ("cpu", "peer-cpu"):
            if (args.light and args.light != light) or (
                light == "peer-cpu" and len(set(slots)) == 1
            ):
                continue
            for a in controls.get((w, layout, slots, mode, light), [None]):
                status = (
                    ("measured" if a["native_matches"] == "10" else "token mismatch")
                    if a
                    else "unmeasured"
                )
                case = dict(r, status=status)
                for m in ("ttft", "tpot"):
                    case[f"joint90_{m}_ms"] = a[f"native_joint90_{m}_ms"] if a else ""
                cases.append((case, light, "", a))
    results = []
    for r, light, drain, control in cases:
        w, layout, slots, mode = (
            r["workload"],
            r["architecture"],
            r["slots"],
            r["mode"].lower(),
        )
        links = ("intra",) if len(set(slots)) == 1 else (*LINKS, "framed-ssh")
        ids = role_slots(layout, 0, 0)
        edge_keys = [(w, "target", slots[ids[0]], slots[ids[3]])]
        if ids[1] != ids[2]:
            edge_keys.append((w, "draft", slots[ids[1]], slots[ids[2]]))
        if all(edge in protocol.device_fits for edge in edge_keys):
            links = (*links, links[-1] + "-loo")
        if len(edge_keys) == 2:
            _, _, src, dst = edge_keys[0]
            if src != dst and edge_keys[1][2:] == (dst, src):
                links = (*links, "framed-ssh-serialized")
        for link in ("compute-only", *links):
            model, flag = simulate(
                corpus, protocol, w, params[w], layout, slots, mode, link, light
            )
            row = dict(
                workload=w,
                architecture=layout,
                slots=slots,
                mode=mode,
                link=link,
                predictor=light or ("legacy-cpu" if mode == "ssd" else "off"),
                qualification=flag,
                measured_status=r["status"],
                measured_source=control["source"] if control else "",
                placed_greedy_matches=control["placed_matches"] if control else "",
                pred_slo_passes=model["slo_passes"],
                predicted_trace_drain_s=round(model["trace_drain_s"], 3),
                observed_trace_drain_s=drain,
            )
            for metric in ("ttft", "tpot"):
                col = "joint90_" + metric + "_ms"
                pred = model[col]
                measured = float(r[col]) if r["status"] == "measured" else None
                row["pred_" + metric + "_ms"] = round(pred, 3)
                row["measured_" + metric + "_ms"] = (
                    round(measured, 3) if measured is not None else ""
                )
                actual_link = link.removesuffix("-loo") in ("framed-ssh", "intra")
                row[metric + "_error_pct"] = (
                    round(100 * (pred / measured - 1), 2)
                    if actual_link and measured
                    else ""
                )
                placed = control.get("placed_" + col) if control else None
                row["placed_" + metric + "_ms"] = placed or ""
                row["placed_" + metric + "_error_pct"] = (
                    round(100 * (pred / float(placed) - 1), 2)
                    if placed and actual_link
                    else ""
                )
            results.append(row)
    write_table(args.out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--light",
        choices=("cpu", "peer-cpu"),
        help="model the deadline-aware CPU predictor, local or across the role link",
    )
    parser.add_argument(
        "--cpu-probe", type=input_path, default=RUNS / "communication/cpu-predictor-link.jsonl.gz"
    )
    parser.add_argument(
        "--baselines", type=input_path, default=RESULTS / "serving/matched-baselines.csv"
    )
    parser.add_argument("--profiles", type=input_path, default=RUNS / "token-audits/exact-native.jsonl.gz")
    parser.add_argument("--probe", type=input_path, default=RUNS / "communication/serving-link.jsonl")
    parser.add_argument("--measured", type=input_path, default=RESULTS / "token-audits/measured-serving.csv")
    parser.add_argument("--raw", type=input_path, default=RUNS / "token-audits/measured-requests.jsonl.gz")
    parser.add_argument("--handoffs", type=input_path, default=RESULTS / "communication/serving-handoffs.csv")
    parser.add_argument("--out", type=Path, default=RESULTS / "communication/matched-replay.csv.gz")
    parser.add_argument("--validation-plot", type=Path, help="draw predicted versus measured mixed-serving latency")
    args = parser.parse_args()
    if args.light and args.out == RESULTS / "communication/matched-replay.csv.gz":
        args.out = RESULTS / "communication" / f"matched-replay-{args.light}.csv.gz"
    run(args)
    if args.validation_plot:
        plot_validation(args.out, args.validation_plot)
