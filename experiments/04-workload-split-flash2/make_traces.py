"""Write constant-FLOP traces: 400 identical requests with ISL + OSL = S."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = 2048


def write(isl, n=400):
    path = HERE / "traces" / f"s{S}_i{isl}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps({"rid": i, "prompt_len": isl, "output_len": S - isl}) + "\n"
                            for i in range(n)))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("isls", type=int, nargs="+")
    for isl in ap.parse_args().isls:
        print(write(isl))


if __name__ == "__main__":
    main()
