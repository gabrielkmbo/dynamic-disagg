#!/bin/bash
# Stage 2, cache side: the live simulator on four A100s with the decode workers
# behind an emulated, shared link (DESIGN.md, D3). Real prefill and decode, no
# KV bytes moved. Points and predictions are in CARD.md. Results land in the
# repository's results/ directory as linkmap-<workload>-<link>.jsonl.
#
#   experiments/08-link-map/cache_gpu.sh            # all points
#   experiments/08-link-map/cache_gpu.sh --dry-run  # print the commands
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$HOME/andrew/gpu_env.sh"
export PYTHONPATH="$repo:$HOME/gabe/gpu-runtime"
export NCCL_NET=Socket      # the login profile's gIB plugin fails to initialise under torchrun
cd "$repo"

busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$busy" && "${1:-}" != "--dry-run" ]]; then
    echo "GPUs are in use, not starting:" >&2
    for pid in $busy; do echo "  $pid $(ps -o user= -p "$pid")" >&2; done
    exit 1
fi

launch() {   # workload, prefill ranks, decode ranks, rate, requests, link name, link arguments...
    local workload=$1 prefill=$2 decode=$3 rate=$4 requests=$5 name=$6; shift 6
    local cmd=(torchrun --standalone --nproc_per_node=4 -m scripts.run_experiment --engine flash2
               --workload "$workload" --prefill "$prefill" --decode "$decode" --rate "$rate"
               --n-requests "$requests" --name "linkmap-$workload-$name" --sim-intra 674 0.145 "$@")
    if [[ "${dry:-}" ]]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
}

[[ "${1:-}" == "--dry-run" ]] && dry=1
# Colocated goodput is the rate; attainment should cross 90% between the middle two bandwidths.
for latency in 0.05 16.6; do
    for bandwidth in 14 17 23 26; do
        launch B 0,1 2,3 9.5 570 "${bandwidth}gbps-${latency}ms" --sim-inter "$bandwidth" "$latency" --sim-remote 2,3
    done
    for bandwidth in 23 26 32 36; do
        launch C 0,1,2 3 10.68 641 "${bandwidth}gbps-${latency}ms" --sim-inter "$bandwidth" "$latency" --sim-remote 3
    done
done
# The same splits with every worker on one site: the fast-link level.
launch B 0,1 2,3 9.5 570 on-node
launch C 0,1,2 3 10.68 641 on-node
