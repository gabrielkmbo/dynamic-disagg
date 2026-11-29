"""The shared-pipe calculator against Gabe's prefill/decode serving runs that moved real KV bytes.

Nine runs of Jan's traces: A, B and C, each on-node (A100s, NCCL) and across the real link over
SSH and over direct TCP (v6e prefill into A100 decode). On-node runs get the on-node link. Runs
across the real link get one first-come-first-served pipe at the bandwidth the run itself
delivered (all KV bits over the run's length), so their length agrees by construction and the
test is on the delays. Reads his files; writes results/real_kv.csv, and results/real_kv_curve.csv:
the same v6e-prefill configurations predicted across the whole bandwidth range. CPU only.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python experiments/link-story/real_kv.py
"""
import csv
import glob
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07-link-goodput"))
import sweep as g
from sim.calc import merge
from system.controller import arrival_times

G = "/home/team2/gabe/physical-serving-runs/"
RUNS = {  # workload -> (rate, requests, split)
    "A": (5.0, 900, (1, 3)), "B": (8.5, 510, (2, 2)), "C": (11.5, 690, (2, 2))}
ARMS = {"real link, SSH": G + "real-pd-20261127/physical-{w}/run-*/requests.jsonl",
        "real link, direct TCP": G + "zone-transport-20261127/direct-{w}/run-*/requests.jsonl",
        "on-node (NCCL)": G + "real-pd-20261127/native-{w}/run-*/requests.jsonl"}
profiles = json.load(gzip.open(g.PROFILES, "rt"))
workloads = g.load_workloads()
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]

def predict(w, hw, rate, count, split, link):
    W = workloads[w]
    costs = [(s, pack) for _, s, pack in sorted(profiles[w][hw]["prefill"]["costs"])]
    sharing, bw, lat = link
    trace = W.requests(count)
    prefill = {rid: costs[rid % len(costs)] for rid in range(len(trace))}
    S = W.kv_bits / (bw * 1e9); free = [0.0]
    def schedule(p, d, tokens, posted):
        if sharing != "fifo": return posted + S + lat
        start = max(free[0], posted); free[0] = start + S
        return start + S + lat
    rec = merge(trace, arrival_times(trace, rate, 1234), [prefill] * split[0], [W.decode] * split[1],
                lambda *_: 0.0, W.slots, transfer_done=schedule)
    ttft = [r.token_times[0] - r.arrival_t for r in rec]
    tpot = [(r.token_times[-1] - r.token_times[0]) / (r.output_len - 1) for r in rec]
    ok = sum(a <= W.ttft_slo and b <= W.tpot_slo for a, b in zip(ttft, tpot))
    return dict(att=100 * ok / len(rec), ttft50=q(ttft, .5), ttft90=q(ttft, .9), tpot50=q(tpot, .5) * 1e3,
                tpot90=q(tpot, .9) * 1e3, wall=max(r.done_t for r in rec) - min(r.arrival_t for r in rec))

def measured(path):
    lines = open(sorted(glob.glob(path))[-1]).read().splitlines()
    head = json.loads(lines[0]); s = head["summary"]
    return dict(att=s["attainment_pct"], ttft50=s["ttft_p50"], ttft90=s["ttft_p90"],
                tpot50=s["tpot_p50"] * 1e3, tpot90=s["tpot_p90"] * 1e3, wall=s["wall_s"]), head

fmt = lambda d: f"att {d['att']:5.1f}%  TTFT p50/p90 {d['ttft50']:8.2f}/{d['ttft90']:8.2f} s  TPOT p50/p90 {d['tpot50']:7.1f}/{d['tpot90']:7.1f} ms  wall {d['wall']:6.0f} s"
out = []
for w, (rate, count, split) in RUNS.items():
    W = workloads[w]
    for arm, pat in ARMS.items():
        m, head = measured(pat.format(w=w))
        if arm.startswith("on-node"):
            link, hw = ("independent", 674.0, 0.145e-3), "gpu"
        else:
            # bandwidth the run itself delivered: all KV bits over the time the link was busy (whole run, overloaded)
            link, hw = ("fifo", count * W.kv_bits / m["wall"] / 1e9, 0.0166), "tpu"
        p = predict(w, hw, rate, count, split, link)
        print(f"{w} {arm:22s} link {link[1]:7.3f} Gb/s {link[0]}")
        print("    measured ", fmt(m)); print("    predicted", fmt(p))
        out.append(dict(workload=w, arm=arm, gbps=link[1], rate_rps=rate, colocated_rps=W.colocated, **{f"measured_{k}": v for k, v in m.items()},
                        **{f"predicted_{k}": v for k, v in p.items()}))
with open(HERE / "results" / "real_kv.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, list(out[0]))
    writer.writeheader()
    writer.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in out)

CURVE_GBPS = [0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 14, 20, 25, 30, 40, 50, 70, 100, 200, 674]
with open(HERE / "results" / "real_kv_curve.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["workload", "gbps", "predicted_att", "predicted_ttft50", "predicted_tpot50", "predicted_tpot90"])
    for w, (rate, count, split) in RUNS.items():
        for bw in CURVE_GBPS:
            p = predict(w, "tpu", rate, count, split, ("fifo", bw, 0.0166))
            writer.writerow([w, bw] + [f"{p[k]:.5g}" for k in ("att", "ttft50", "tpot50", "tpot90")])
