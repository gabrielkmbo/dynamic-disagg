#!/bin/bash
# Experiment 14, extension: workload C with prefill on three v6e chips and decode on one
# A100, at 0.9 and 1.1 times the predicted sustainable rate along the v6e line. The link
# between the hosts is the model's shared pipe (DESIGN.md, D3). Runs on the GPU host;
# scripts/run_cross_host.sh starts the v6e workers on the TPU VM. Points and predictions:
# CARD.md, section 7. Results: results/walk-v6e-C-<bandwidth>gbps-<rate>rps.jsonl.
#
#   experiments/14-walk-the-line/run_v6e.sh            # 10 runs, about 25 minutes
#   experiments/14-walk-the-line/run_v6e.sh --dry-run  # print the runs
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$HOME/andrew/gpu_env.sh"
export PYTHONPATH="$repo:$HOME/gabe/gpu-runtime"
cd "$repo"
peer=${TPU_HOST:-team2@10.91.0.2}
[[ "${1:-}" == "--dry-run" ]] && dry=1

if [[ -z "${dry:-}" ]]; then
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$busy" ]]; then
        echo "GPUs are in use, not starting:" >&2
        for pid in $busy; do echo "  $pid $(ps -o user= -p "$pid")" >&2; done
        exit 1
    fi
    others=$(ssh -i "$HOME/andrew/pd_link_key" -o BatchMode=yes "$peer" \
        "ps -eo user:20,args | grep -E '[j]ax|[s]im.tpu|[m]ixed_serving|[n]ative_tpu|[p]hysical_' || true")
    if [[ -n "$others" ]]; then
        echo "The TPU VM is in use, not starting:" >&2
        echo "$others" >&2
        exit 1
    fi
fi

v6e() {   # bandwidth, rate, requests: rank 0 decodes on an A100, ranks 1 to 3 prefill on v6e
    local bandwidth=$1 rate=$2 requests=$3 name="walk-v6e-C-${1}gbps-${2}rps"
    if [[ "${dry:-}" ]]; then echo "$name: $requests requests"; return; fi
    [[ -s results/$name.jsonl ]] && { echo "have $name"; return; }
    echo "$(date -u +%T) $name"
    scripts/run_cross_host.sh 1 "1:prefill:0 2:prefill:1 3:prefill:2" --engine flash2 --workload C \
        --prefill 1,2,3 --decode 0 --rate "$rate" --n-requests "$requests" --name "$name" \
        --sim-intra 674 0.145 --sim-inter "$bandwidth" 0.05
}

# bandwidth (Gb/s), then rate and requests at 0.9 and at 1.1 times the v6e line (CARD.md).
# The list is read on descriptor 3: run_cross_host.sh's ssh would swallow it from standard input.
while read -r bw lo nlo hi nhi <&3; do
    v6e "$bw" "$lo" "$nlo" < /dev/null
    v6e "$bw" "$hi" "$nhi" < /dev/null
done 3<<'POINTS'
20 6.41 385 7.84 471
36 12.12 728 14.81 889
50 16.27 977 19.89 1194
70 20.84 1251 25.47 1529
100 22.70 1362 27.74 1665
POINTS
echo "$(date -u +%T) done; PYTHONPATH=. python experiments/14-walk-the-line/score.py"
