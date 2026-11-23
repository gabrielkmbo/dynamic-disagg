"""Shared workload presets from the four-A100 workload-split experiment."""

import csv
import math
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/04-workload-split-flash2"
# Each tag identifies a measured row with the selected shape and duration.
# C's proposed rate is below the measured 12/s row.
WORKLOADS = {
    "A": ("1p3d_i576_r5", 5.0),
    "B": ("2p2d_i1728_r8.5", 8.5),
    "C": ("2p2d_i1984_r12", 11.5),
}


def add_trace_arguments(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trace", help="trace name or JSONL path")
    source.add_argument("--workload", choices=WORKLOADS, help="Jan's measured workload presets")


def workload_metadata(name):
    """Identify the selected preset and the reference row in tpot26/serving.csv."""
    if name is None:
        return {}
    return {"workload": name, "workload_reference_tag": WORKLOADS[name][0]}


def apply_workload(args, default_trace="chat"):
    """Fill unset options exposed by this driver, preserving explicit overrides."""
    defaults = {"trace": default_trace, "seed": 1234}
    if args.workload:
        tag, rate = WORKLOADS[args.workload]
        results = EXPERIMENT / "tpot26/serving.csv"
        with results.open(newline="") as f:
            row = next((r for r in csv.DictReader(f) if r["tag"] == tag), None)
        if row is None:
            raise ValueError(f"missing reference run {tag} in {results}")
        defaults.update(
            trace=str(EXPERIMENT / "traces" / (row["trace"] + ".jsonl")),
            n_requests=math.ceil(rate * int(row["run_seconds"])),
            seed=int(row["seed"]),
            ttft_slo=float(row["ttft_slo_ms"]) / 1000,
            tpot_slo=float(row["tpot_slo_ms"]) / 1000,
            max_slots=int(row["max_slots"]),
            max_p2p_channels=row["max_p2p_channels"],
        )
        if not getattr(args, "rates", None):
            defaults["rate"] = rate
    for key, value in defaults.items():
        if hasattr(args, key) and getattr(args, key) is None:
            setattr(args, key, value)
