"""GPU runs of experiment 09: SD and SSD side by side with the drafter behind an emulated link.

Uses experiment 08's launcher and delay wrapper unchanged. Needs all four A100s; refuses
to start while any is in use. Writes only under --out. See CARD.md.

    python experiments/09-ssd-link/run_gpu.py --out ~/andrew/link-map-gpu/ssd [--dry-run]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "08-link-map"))
import drafter_gpu  # noqa: E402
from ssd import POINTS  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="directory for this run's outputs, outside the repository")
    ap.add_argument("--workloads", nargs="+", default=["C", "B", "A"], choices=list(POINTS),
                    help="shortest first, so finished workloads survive an interruption")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and the GPU state")
    args = ap.parse_args()
    drafter_gpu.run(args.out.expanduser().resolve(), args.workloads, args.dry_run, POINTS, ("sd", "ssd"))
