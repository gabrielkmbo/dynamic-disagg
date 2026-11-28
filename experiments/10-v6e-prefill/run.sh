#!/bin/bash
# Experiment 10: workload C with prefill on three v6e chips and decode on one A100,
# the link between the hosts emulated and shared (DESIGN.md, D3). Runs on the GPU
# host; scripts/run_cross_host.sh starts the v6e workers on the TPU VM. Points and
# predictions are in CARD.md. Results: results/hetero-C-<name>.jsonl.
#
#   experiments/10-v6e-prefill/run.sh            # the six runs
#   experiments/10-v6e-prefill/run.sh --pilot    # one short run on a fast link
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$HOME/andrew/gpu_env.sh"
export PYTHONPATH="$repo:$HOME/gabe/gpu-runtime"
cd "$repo"
peer=${TPU_HOST:-team2@10.91.0.2}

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

v6e() {   # rate, requests, name, link arguments...: rank 0 decodes on an A100, ranks 1 to 3 prefill on v6e
    local rate=$1 requests=$2 name=$3; shift 3
    scripts/run_cross_host.sh 1 "1:prefill:0 2:prefill:1 3:prefill:2" --engine flash2 --workload C \
        --prefill 1,2,3 --decode 0 --rate "$rate" --n-requests "$requests" --name "hetero-C-$name" \
        --sim-intra 674 0.145 "$@"
}

if [[ "${1:-}" == "--pilot" ]]; then
    v6e 10.68 128 pilot --sim-inter 674 0.145
    exit
fi
if [[ "${1:-}" == "--repeat-70" ]]; then      # the one point that passed within a point of the 90% line
    v6e 22 1320 "v6e-22rps-70gbps-repeat" --sim-inter 70 0.05
    exit
fi
v6e 10.68 641 "v6e-10.68rps-26gbps" --sim-inter 26 0.05
v6e 10.68 641 "v6e-10.68rps-32gbps" --sim-inter 32 0.05
v6e 22 1320 "v6e-22rps-50gbps" --sim-inter 50 0.05
v6e 22 1320 "v6e-22rps-70gbps" --sim-inter 70 0.05
v6e 22 1320 "v6e-22rps-fast" --sim-inter 674 0.145
# The contrast: the same split with three A100s prefilling, every worker on this host.
NCCL_NET=Socket torchrun --standalone --nproc_per_node=4 -m scripts.run_experiment --engine flash2 \
    --workload C --prefill 0,1,2 --decode 3 --rate 22 --n-requests 1320 --name "hetero-C-a100-22rps-on-node" \
    --sim-intra 674 0.145
