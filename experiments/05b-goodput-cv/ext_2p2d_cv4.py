"""Extension (user request, option B): 2P2D CV 4 below the ladder floor, seed 1234 only, to bracket its goodput.

    python experiments/05b-goodput-cv/ext_2p2d_cv4.py

Same run.py (unchanged, same source hash), schedules, SLOs, n = 1000 and early stop; one fixed rate per launch:
0.8, then 0.4 (if 0.8 fails) and the midpoint of the bracket. Results land in raw/cv/ with the usual tags, so seed
2345 can be added later at the same rates and analyze.py pools them. Stops with a bound if 0.4 also fails.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import ladder  # noqa: E402
import run  # noqa: E402
import stage  # noqa: E402

PLAN = dict(stage="cv", layout="2p2d", seeds=[1234], extension="2p2d_cv4_below_floor")


def result(rate):
    v, seed, _ = run.rate_status(PLAN, 4, rate)
    return None if seed is not None else v


def measure(rate):
    if result(rate) is None:
        plan = dict(PLAN, entries=[dict(cv=4, rates=[rate])])
        path = HERE / "plans" / f"ext_2p2d_cv4_r{rate:g}.json"
        path.write_text(json.dumps(plan, indent=2) + "\n")
        stage.wait_for_gpus()
        stage.log(f"ext 2p2d cv 4 launch: r{rate:g} seed 1234")
        cmd = [stage.TORCHRUN, "--nproc_per_node=4", f"--master_port={stage.MASTER_PORT}", str(HERE / "run.py"),
               "--plan", str(path)]
        code = subprocess.run(cmd, cwd=stage.ROOT, env=stage.env(),
                              stdout=(HERE / "raw" / "ext_2p2d_cv4.log").open("a"), stderr=subprocess.STDOUT).returncode
        if code != 0:   # crash rule: retry once, then count the rate as failed
            stage.log(f"ext r{rate:g} exit {code}; retrying once")
            code = subprocess.run(cmd, cwd=stage.ROOT, env=stage.env(),
                                  stdout=(HERE / "raw" / "ext_2p2d_cv4.log").open("a"),
                                  stderr=subprocess.STDOUT).returncode
        if code != 0 or result(rate) is None:
            stage.log(f"**Decision:** ext r{rate:g} crashed twice: counted as failed")
            return False
    v = result(rate)
    h = run.usable("cv", run.tag_of("2p2d", 4, rate, 1234))
    stage.log(f"ext 2p2d cv 4 r{rate:g}: {h['summary']['attainment_pct']:.1f}% -> {'pass' if v else 'fail'}")
    return v


def main():
    F = 1.6   # lowest failing rung of the original ladder
    if measure(0.8):
        P = 0.8
    else:
        F = 0.8
        if not measure(0.4):
            stage.log("ext 2p2d cv 4: 0.4 also fails; bound < 0.4 (not going lower without asking)")
            return
        P = 0.4
    m = ladder.sig2((P + F) / 2)
    if m not in (P, F):
        if measure(m):
            P = m
        else:
            F = m
    stage.log(f"ext 2p2d cv 4 done: seed 1234 bracket pass {P} fail {F}")


if __name__ == "__main__":
    main()
