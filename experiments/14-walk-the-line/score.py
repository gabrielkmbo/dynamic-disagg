"""Score experiment 14's runs: attainment of each run against the calculator's prediction.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python experiments/14-walk-the-line/score.py [--results results]

Writes results/measured.csv beside this file: one row per run, with the line's rate at
that bandwidth (experiment 07, seed 1234), so the figure can place the run above or below it.
"""

import argparse
import csv
import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07-link-goodput"))
import sweep as goodput07  # noqa: E402

NAME = re.compile(r"walk-(v6e-)?([ABC])-([\d.]+)gbps-([\d.]+)rps(-repeat)?$")
# The line with v6e prefill on C: the calculator's goodput, seed 1234 (CARD.md, section 7).
V6E_LINE = {20.0: 7.13, 36.0: 13.46, 50.0: 18.08, 70.0: 23.15, 100.0: 25.22}


def main(results):
    workloads = goodput07.load_workloads()
    with open(HERE.parent / "07-link-goodput/results/goodput.csv") as f:
        line = {(r["workload"], float(r["bandwidth_gbps"])): float(r["goodput_rps"]) for r in csv.DictReader(f)
                if r["sharing"] == "fifo" and r["seed"] == "1234" and not r["note"]}
    with gzip.open(goodput07.PROFILES, "rt") as f:
        profiles = json.load(f)
    rows = []
    for path in sorted(Path(results).glob("walk-*.jsonl")):
        v6e, name, bandwidth, rate, repeat = NAME.match(path.stem).groups()
        w, bandwidth, rate = workloads[name], float(bandwidth), float(rate)
        hardware = "tpu" if v6e else "gpu"
        w.prefill = [(seconds, pack) for _, seconds, pack in sorted(profiles[name][hardware]["prefill"]["costs"])]
        if v6e:
            line[name, bandwidth] = V6E_LINE[bandwidth]
        header, *records = map(json.loads, path.read_text().splitlines())
        ok = sum(r["ttft"] <= w.ttft_slo and r["tpot"] <= w.tpot_slo for r in records)
        predicted = w.evaluate(rate, 1234, ("fifo", bandwidth, 50e-6), count=len(records))
        late = header["config"]["sim"].get("late", {})
        ends = sorted(r["transfer_end_t"] for r in records)
        one = w.kv_bits / (bandwidth * 1e9)
        rows.append(dict(
            workload=name, prefill="v6e" if v6e else "A100", bandwidth_gbps=bandwidth, rate_rps=rate,
            repeat=bool(repeat), requests=len(records),
            line_rps=f"{line[name, bandwidth]:.2f}", rate_over_line=f"{rate / line[name, bandwidth]:.2f}",
            rate_over_colocated=f"{rate / w.colocated:.3f}",
            attainment_pct=f"{100 * ok / len(records):.2f}", predicted_pct=f"{predicted['attainment_pct']:.2f}",
            passed=100 * ok / len(records) >= 90, predicted_pass=predicted["attainment_pct"] >= 90,
            ttft_fails=sum(r["ttft"] > w.ttft_slo for r in records), predicted_ttft_fails=predicted["ttft_fails"],
            tpot_fails=sum(r["tpot"] > w.tpot_slo for r in records), predicted_tpot_fails=predicted["tpot_fails"],
            busiest_50_deliveries_in_transfer_times=f"{min((b - a) / 50 for a, b in zip(ends, ends[50:])) / one:.3f}",
            late_handoff=late.get("HANDOFF", {}).get("count", 0), late_req_meta=late.get("REQ_META", {}).get("count", 0)))
    if not rows:
        sys.exit(f"no walk-*.jsonl under {results}")
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "measured.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        mark = "as predicted" if r["passed"] == r["predicted_pass"] else "NOT AS PREDICTED"
        print(f"{r['workload']} {r['prefill']:>4} {r['bandwidth_gbps']:>5g} Gb/s  {r['rate_over_line']}x the line  "
              f"{r['attainment_pct']:>6}% (predicted {r['predicted_pct']:>6}%)  {mark}{'  repeat' if r['repeat'] else ''}")
    same = sum(r["passed"] == r["predicted_pass"] for r in rows)
    print(f"{same} of {len(rows)} runs on the predicted side of 90%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    main(parser.parse_args().results)
