#!/bin/bash
# Experiment 14: the live simulator on four A100s at 0.9 and 1.1 times the predicted
# sustainable rate, at 12 bandwidths along the line. Real prefill and decode behind the
# model's shared link (DESIGN.md, D3); no KV bytes moved. Points and predictions: CARD.md.
# Results land in the repository's results/ directory as walk-<workload>-<link>-<rate>.jsonl.
#
#   experiments/14-walk-the-line/run_gpu.sh            # 26 runs, about 50 minutes
#   experiments/14-walk-the-line/run_gpu.sh --dry-run  # print the commands
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$HOME/andrew/gpu_env.sh"
export PYTHONPATH="$repo:$HOME/gabe/gpu-runtime"
export NCCL_NET=Socket      # the login profile's gIB plugin fails to initialise under torchrun
cd "$repo"
[[ "${1:-}" == "--dry-run" ]] && dry=1

busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$busy" && -z "${dry:-}" ]]; then
    echo "GPUs are in use, not starting:" >&2
    for pid in $busy; do echo "  $pid $(ps -o user= -p "$pid")" >&2; done
    exit 1
fi

launch() {   # workload, bandwidth, rate, requests, optional suffix
    local workload=$1 bandwidth=$2 rate=$3 requests=$4 name="walk-$1-${2}gbps-${3}rps${5:-}" prefill decode
    case $workload in
        A) prefill=0 decode=1,2,3 ;;
        B) prefill=0,1 decode=2,3 ;;
        C) prefill=0,1,2 decode=3 ;;
    esac
    [[ -s results/$name.jsonl && -z "${dry:-}" ]] && { echo "have $name"; return; }
    local cmd=(torchrun --standalone --nproc_per_node=4 -m scripts.run_experiment --engine flash2
               --workload "$workload" --prefill "$prefill" --decode "$decode" --rate "$rate"
               --n-requests "$requests" --name "$name" --sim-intra 674 0.145
               --sim-inter "$bandwidth" 0.05 --sim-remote "$decode")
    if [[ "${dry:-}" ]]; then echo "${cmd[*]}"; else echo "$(date -u +%T) $name"; "${cmd[@]}"; fi
}

# workload, bandwidth (Gb/s), then rate and requests at 0.9 and at 1.1 times the line (CARD.md).
while read -r w bw lo nlo hi nhi; do
    launch "$w" "$bw" "$lo" "$nlo"
    launch "$w" "$bw" "$hi" "$nhi"
done <<'POINTS'
B 5 1.87 113 2.29 138
B 10 4.15 250 5.07 305
B 14 5.97 359 7.30 438
B 23 9.77 587 11.94 717
B 40 11.32 680 13.84 831
C 14 4.12 248 5.04 303
C 20 6.43 386 7.86 472
C 36 12.21 733 14.92 896
C 45 15.65 939 19.12 1148
C 60 17.94 1077 21.93 1316
A 2 2.53 456 3.10 558
A 20 5.21 938 6.36 1145
POINTS
# The two closest calls again, for the noise floor.
launch C 14 4.12 248 -repeat
launch C 60 17.94 1077 -repeat
echo "$(date -u +%T) done; PYTHONPATH=. python experiments/14-walk-the-line/score.py"
