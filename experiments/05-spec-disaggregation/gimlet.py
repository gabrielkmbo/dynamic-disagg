"""Recalculate Gimlet's published analytical examples; no accelerator is required."""
import argparse
import csv
import math
import sys
from statistics import linear_regression

OUTPUT = 512
DEPTHS = range(1, 65)


def november(depth, placement, scenario="baseline", draft_ms=None):
    """One 4096-input, 512-output request in the November fixed-batch model."""
    accelerated = placement != "gpu"
    prefill_on_accelerator = placement == "accelerator"
    if draft_ms is None:
        draft_ms = 1.5 if accelerated else 8.0
    prefill_ms = (150 if scenario == "slow-prefill" else 10) if prefill_on_accelerator else 20
    prefill_mj = (100_000 if scenario == "costly-prefill" else 40_000) if prefill_on_accelerator else 20_000
    draft_mj = 150 if accelerated else 30

    accepted = -10 * math.expm1(-0.095 * depth)  # reconstructed from Figure 13
    first_batch = 1 + accepted
    rounds = math.ceil(OUTPUT / first_batch)
    verify_ms = max(40, 2.5 * (depth + 1))
    round_ms = depth * draft_ms + verify_ms
    draft_energy = rounds * depth * draft_mj
    energy_mj = 250_000 + prefill_mj + draft_energy + rounds * (720 + 40 * (depth + 1))
    return {
        "ttft_ms": max(150, prefill_ms + depth * draft_ms) + verify_ms,
        # TTFT includes the first verified batch. Interactivity starts at its release.
        "interactivity_tps": (OUTPUT - first_batch) * 1000 / ((rounds - 1) * round_ms),
        "throughput_tps_per_kw": OUTPUT * 1_000_000 / energy_mj,
        "draft_energy_share_pct": 100 * draft_energy / energy_mj,
    }


def peak(metric, placement, scenario="baseline", draft_ms=None):
    return max(((d, november(d, placement, scenario, draft_ms)[metric]) for d in DEPTHS),
               key=lambda pair: pair[1])


def emit_checks(writer):
    writer.writerow(["article", "case", "depth", "metric", "derived", "published", "basis"])

    def row(article, case, depth, metric, value, published, basis):
        writer.writerow([article, case, depth, metric, f"{value:.5f}", published, basis])

    # March discloses rounded acceptance rates and aggregate end-to-end latency.
    for d, p, reference in [(5, .926, 4), (10, .934, 7), (20, .948, 12), (40, .962, 20)]:
        accepted = sum(p**i for i in range(1, d + 1))
        row("March", "coding", d, "accepted_draft_tokens", accepted, reference,
            "prefix expectation from source acceptance table")
    for label, depth, seconds in [("gpu-pd", "", 24.80), ("gpu-sd", 5, 4.94), ("corsair-sd", 5, 1.89)]:
        row("March", label, depth, "end_to_end_s", seconds, seconds, "published chart label; input")
    row("March", "gpu-sd vs gpu-pd", 5, "request_speedup", 24.80 / 4.94, ">5",
        "ratio of chart labels at matched throughput/kW")
    row("March", "corsair-sd vs gpu-sd", 5, "request_speedup", 4.94 / 1.89, 2.6,
        "ratio of chart labels at matched throughput/kW")
    row("March", "corsair-sd vs gpu-pd", 5, "request_speedup", 24.80 / 1.89, "",
        "ratio of chart labels at matched throughput/kW")

    # Rightmost sampled mark at or above 50k tokens/s/kW in the two source PNGs.
    # Fit every labeled x gridline to its center in the full-resolution raster.
    for d, grid, centers in [
        (5, (395.5, 639.5, 882.5, 1126.5, 1370.5, 1613.5), (204, 479, 1496)),
        (20, (364.5, 575.5, 787.5, 999.5, 1211.5, 1423.5, 1635.5), (197, 345, 1453)),
    ]:
        ticks = [200 * i for i in range(1, len(grid) + 1)]
        slope, origin = linear_regression(ticks, grid)
        readouts = [(x - origin) / slope for x in centers]
        for label, value in zip(("gpu-pd","gpu-sd","corsair-sd"),readouts):
            row("March",label,d,"best_tps_at_or_above_50k_tps_per_kw",value,"",
                "digitized plotted configuration; approximate")
        row("March","corsair-sd vs gpu-sd",d,"speedup_at_or_above_50k_tps_per_kw",
            readouts[2]/readouts[1],"","ratio of digitized maxima")

    # November discloses a phase model. References below come from Figures 2, 5–12.
    for cost, reference in [(5, 9), (1, 15)]:
        d, _ = peak("interactivity_tps", "gpu", draft_ms=cost)
        row("November", f"draft-{cost}ms", d, "peak_depth", d, reference, "Figure 2")
    for placement, depth_ref, tps_ref in [("gpu", 8, 61), ("accelerator", 15, 137), ("split", 15, 137)]:
        d, tps = peak("interactivity_tps", placement)
        row("November", placement, d, "peak_depth", d, depth_ref, "Figure 5/10")
        row("November", placement, d, "peak_interactivity_tps", tps, tps_ref, "Figure 5/10 approximate")
    row("November", "accelerator vs gpu", "", "peak_interactivity_speedup",
        peak("interactivity_tps", "accelerator")[1] / peak("interactivity_tps", "gpu")[1], 2.25, "Figure 5")
    for placement, ref in [("gpu", 5.8), ("accelerator", 22.4)]:
        row("November", placement, 10, "draft_energy_share_pct",
            november(10, placement)["draft_energy_share_pct"], ref, "Figures 7/8")
    for placement, ref in [("accelerator", 212.5), ("split", 190)]:
        row("November", placement + "-slow-prefill", 15, "ttft_ms",
            november(15, placement, "slow-prefill")["ttft_ms"], ref, "Figure 11")
    efficiency = {}
    for placement, reference in [("accelerator", 961.683), ("split", 1131.742)]:
        d, efficiency[placement] = peak("throughput_tps_per_kw", placement, "costly-prefill")
        row("November", placement + "-costly-prefill", d, "peak_throughput_tps_per_kw",
            efficiency[placement], reference, "Figure 12 SVG readout")
    gain = 100 * (efficiency["split"] / efficiency["accelerator"] - 1)
    row("November", "split vs accelerator-costly-prefill", "", "peak_efficiency_gain_pct", gain, 17.7,
        "Figure 12")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="emit all November configurations by depth")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if not args.sweep:
        emit_checks(writer)
        return
    metrics = november(1, "gpu").keys()
    writer.writerow(["scenario", "placement", "depth", *metrics])
    for scenario in ("baseline", "slow-prefill", "costly-prefill"):
        for placement in ("gpu", "accelerator", "split"):
            for d in DEPTHS:
                values = november(d, placement, scenario)
                writer.writerow([scenario, placement, d, *(f"{values[m]:.5f}" for m in metrics)])


if __name__ == "__main__":
    main()
