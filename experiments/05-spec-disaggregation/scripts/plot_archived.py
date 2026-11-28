"""Redraw the Gimlet and verifier figures using the plotting code saved with each run."""

import argparse
import csv
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiment_paths import HERE, RESULTS, RUNS


def verifier_figures(output):
    gpu = RUNS / "verification/a100-verifier.zip"
    block = RUNS / "verification/block-serving.zip"
    sys.path[:0] = [f"{gpu}/analysis", f"{block}/scripts"]
    import jan_verifiers
    import lt_results
    import plot_verifier

    serving = output / "serving"
    verification = output / "verification"
    serving.mkdir(parents=True, exist_ok=True)
    verification.mkdir(parents=True, exist_ok=True)
    lt_results.render(lt_results.compare(gpu), serving / "jan-lt-greedy.png")
    # The A100 bundle also includes the later cuBLASLt runs for these placements.
    # This pair of figures uses only the published earlier verifier comparison.
    with (RESULTS / "verification/jan-verifier-comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for name, value in row.items():
            if "_speedup_" in name:
                row[name] = float(value) if value else None
            elif name.endswith("_native_matches"):
                row[name] = int(value)
    jan_verifiers.plot(rows, verification / "jan-verifier-comparison.png")
    jan_verifiers.plot(rows, verification / "jan-verifier-vs-greedy.png", "ar")
    plot_verifier.plot(plot_verifier.cells(block), verification / "block-speedup.png")


def gimlet_figures(output):
    archive = RUNS / "gimlet/paper-comparison.zip"
    sys.path.insert(0, f"{archive}/analysis")
    import gimlet_reference
    import march_compare
    import march_depths
    import paper_compare
    import paper_matches
    import paper_release

    dest = output / "gimlet"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp, ZipFile(archive) as bundle:
        work = Path(temp)
        for name in (
            "reference/march-raster.csv",
            "reference/november-svg.csv",
            "lt-k5/paper-four-traces.csv",
            "lt-k5/paper-four-requests.csv",
            "paper-four-traces.csv",
            "paper-four-requests.csv",
            "paper-placement-speedups.csv",
        ):
            bundle.extract(name, work)
        traces = work / "paper-four-traces.csv"
        requests = work / "paper-four-requests.csv"
        march = work / "reference/march-raster.csv"
        with (work / "reference/november-svg.csv").open() as stream:
            november = [
                dict(
                    row,
                    figure=int(row["figure"]),
                    depth=int(row["depth"]),
                    draft_ms_per_token=float(row["draft_ms_per_token"]),
                    reconstructed_tokens_per_s=float(row["reconstructed_tokens_per_s"]),
                )
                for row in csv.DictReader(stream)
            ]
        gimlet_reference.figure(march, november, dest / "gimlet-operating-points.png")
        march_compare.make_plot(
            march,
            march_compare.values(traces),
            dest / "march-frontiers.png",
            work / "lt-k5/paper-four-traces.csv",
        )
        march_depths.plot_depths(
            RESULTS / "gimlet", work, work / "lt-k5/paper-four-requests.csv"
        )
        shutil.copyfile(work / "march-depths.png", dest / "march-depths.png")
        paper_compare.plot(
            paper_compare.points(RESULTS / "gimlet", traces),
            dest / "paper-comparison.png",
        )
        paper_matches.phase_figure(
            requests, paper_matches.compare(traces), dest / "paper-token-costs.png"
        )
        controls = paper_release.read(RUNS / "gimlet/paper-controls.zip")
        paper_release.figure(controls, dest / "paper-release.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", choices=("verification", "gimlet"))
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "figures",
        help="Base directory for the topic folders.",
    )
    args = parser.parse_args()
    if args.topic == "verification":
        verifier_figures(args.out)
    else:
        gimlet_figures(args.out)
