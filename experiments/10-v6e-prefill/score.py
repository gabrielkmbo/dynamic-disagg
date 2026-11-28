"""Score experiment 10's runs against the calculator and run the card's checks.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python experiments/10-v6e-prefill/score.py [--results results]
"""

import argparse
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07-link-goodput"))
import sweep as goodput07  # noqa: E402
from sim.link import KV_BYTES_PER_TOKEN  # noqa: E402

# name -> (prefill hardware, rate, requests, link as the calculator takes it)
RUNS = {
    "v6e-10.68rps-26gbps": ("tpu", 10.68, 641, ("fifo", 26.0, 50e-6)),
    "v6e-10.68rps-32gbps": ("tpu", 10.68, 641, ("fifo", 32.0, 50e-6)),
    "v6e-22rps-50gbps": ("tpu", 22.0, 1320, ("fifo", 50.0, 50e-6)),
    "v6e-22rps-70gbps": ("tpu", 22.0, 1320, ("fifo", 70.0, 50e-6)),
    "v6e-22rps-70gbps-repeat": ("tpu", 22.0, 1320, ("fifo", 70.0, 50e-6)),
    "v6e-22rps-fast": ("tpu", 22.0, 1320, ("fifo", 674.0, 0.145e-3)),
    "a100-22rps-on-node": ("gpu", 22.0, 1320, ("independent", 674.0, 0.145e-3)),
}


def main(results):
    with gzip.open(goodput07.PROFILES, "rt") as f:
        profiles = json.load(f)["C"]
    w = goodput07.load_workloads()["C"]
    prefill = {hw: [(s, pack) for _, s, pack in sorted(profiles[hw]["prefill"]["costs"])] for hw in ("gpu", "tpu")}
    rows = []
    for name, (hardware, rate, count, link) in RUNS.items():
        path = Path(results) / f"hetero-C-{name}.jsonl"
        if not path.exists():
            continue
        header, *records = map(json.loads, path.read_text().splitlines())
        assert len(records) == count, (name, len(records))
        w.prefill = prefill[hardware]
        predicted = w.evaluate(rate, 1234, link)["attainment_pct"]
        ok = sum(r["ttft"] <= w.ttft_slo and r["tpot"] <= w.tpot_slo for r in records)
        late = header["config"]["sim"].get("late", {})
        ends = sorted(r["transfer_end_t"] for r in records)
        one = KV_BYTES_PER_TOKEN * w.prompt_len * 8 / (link[1] * 1e9)
        spacing = min((b - a) / 50 for a, b in zip(ends, ends[50:])) / one if link[0] == "fifo" else ""
        pct = lambda values, q: sorted(values)[int(q * len(values))] * 1e3
        row = dict(
            run=name, prefill="v6e" if hardware == "tpu" else "A100", rate_rps=rate, bandwidth_gbps=link[1],
            attainment_pct=f"{100 * ok / count:.2f}", predicted_pct=f"{predicted:.2f}",
            ttft_fails=sum(r["ttft"] > w.ttft_slo for r in records),
            tpot_fails=sum(r["tpot"] > w.tpot_slo for r in records),
            ttft_p50_ms=f"{pct([r['ttft'] for r in records], 0.5):.1f}",
            tpot_p90_ms=f"{pct([r['tpot'] for r in records], 0.9):.2f}",
            busiest_50_deliveries_in_transfer_times=f"{spacing:.3f}" if spacing != "" else "",
            late_handoff=late.get("HANDOFF", {}).get("count", 0),
            latest_handoff_ms=f"{1e3 * late.get('HANDOFF', {}).get('max_s', 0.0):.2f}",
            late_req_meta=late.get("REQ_META", {}).get("count", 0),
            late_kv_done=late.get("KV_DONE", {}).get("count", 0))
        rows.append(row)
        print(f"{name:22s} measured {100 * ok / count:5.1f}%  predicted {predicted:5.1f}%  "
              f"TTFT p50 {row['ttft_p50_ms']} ms, fails TTFT {row['ttft_fails']} TPOT {row['tpot_fails']}; "
              f"late HANDOFF {row['late_handoff']} (max {row['latest_handoff_ms']} ms), REQ_META {row['late_req_meta']}, "
              f"KV_DONE {row['late_kv_done']}"
              + (f"; busiest 50 deliveries {spacing:.3f} transfer times apart" if spacing != "" else ""))
    if rows:
        with open(HERE / "results/measured.csv", "w", newline="") as f:
            out = csv.DictWriter(f, list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    # The two predicted curves for the figure: goodput over colocated against bandwidth.
    with open(HERE / "results/curves.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["prefill", "bandwidth_gbps", "goodput_over_colocated"])
        for hardware, label in (("gpu", "A100"), ("tpu", "v6e")):
            w.prefill = prefill[hardware]
            for b in (10, 14, 20, 26, 29, 32, 40, 50, 60, 70, 80, 100, 150, 300, 674):
                got = statistics.mean(w.goodput(seed, ("fifo", float(b), 50e-6), lambda row: None)["goodput_rps"]
                                      for seed in goodput07.SEEDS)
                out.writerow([label, b, f"{got / w.colocated:.4f}"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    main(ap.parse_args().results)
