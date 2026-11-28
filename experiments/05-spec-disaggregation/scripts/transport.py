"""One-way predictions for a synthetic payload. Link serialization excludes propagation."""

import csv
from bisect import bisect_left
import json
from statistics import median

from experiment_paths import RESULTS, RUNS

with (RESULTS / "communication/links.csv").open() as stream:
    LOCAL = {}
    for row in csv.DictReader(stream):
        if row["status"] == "measured":
            LOCAL.setdefault(row["node"], {})[int(row["payload_bytes"])] = (
                float(row["median_us"]) / 1000
            )


def cloud_parameters():
    """Fit bulk slope using the two largest archived direct SSH and checksum transfers."""
    with (RUNS / "communication/cloud-link.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["initiator"] == "consumer"]
    rows.sort(key=lambda r: r["bytes"])

    def elapsed(r):
        return median(sample["payload_to_ack_ms"] for sample in r["times"])

    first, last = rows[-2:]
    ms_per_byte = (elapsed(last) - elapsed(first)) / (last["bytes"] - first["bytes"])
    # Ready handshakes in the producer probe cost one control RTT.
    with (RUNS / "communication/cloud-link.jsonl").open() as f:
        rtts = [
            t["offer_to_ack_ms"] - t["payload_to_ack_ms"]
            for r in map(json.loads, f)
            if r["initiator"] == "producer"
            for t in r["times"][1:]
        ]
    return median(rtts) / 2, ms_per_byte


CLOUD = cloud_parameters()
LINKS = ("zero", "fabric100", "tcp-a100", "tcp-v6e", "cloud-ssh")


def components(link, nbytes):
    """Return one-way startup and serialization in ms. Each counterfactual replaces the link."""
    if link == "zero":
        return 0.0, 0.0
    if link == "fabric100":
        return 0.05, 8 * nbytes / 1e8
    if link == "cloud-ssh":
        return CLOUD[0], nbytes * CLOUD[1]
    points = LOCAL[link.removeprefix("tcp-")]
    sizes = sorted(points)
    if nbytes in points:
        elapsed = points[nbytes]
    else:
        hi = min(max(1, bisect_left(sizes, nbytes)), len(sizes) - 1)
        a, b = sizes[hi - 1 : hi + 1]
        elapsed = points[a] + (points[b] - points[a]) * (nbytes - a) / (b - a)
    startup = min(points[sizes[0]], elapsed)
    return startup, elapsed - startup


def delay_ms(link, nbytes):
    return sum(components(link, nbytes))
