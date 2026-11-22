#!/bin/bash
# A simulated run with workers on the GPU host and the TPU host
# (docs/kv-sim/DESIGN.md, D11). Run on the GPU host, after `source gpu_env.sh`:
#
#   scripts/run_cross_host.sh 2 "2:decode:0 3:decode:1" --prefill 0,1 --decode 2,3 \
#       --trace chat --rate 8 --n-requests 128 --max-slots 16 --engine flash2 \
#       --sim-intra 674 0.145 --sim-inter 100 0.05
#
#   $1    number of GPU workers (ranks 0 .. $1-1)
#   $2    TPU workers, each rank:role:chip
#   rest  scripts.run_experiment arguments, given to both hosts
set -euo pipefail
gpus=$1 tpu_workers=$2; shift 2
peer=${TPU_HOST:-team2@10.91.0.2}
ssh_opts=(-i "${PD_LINK_KEY:-$HOME/andrew/pd_link_key}" -o BatchMode=yes -o ExitOnForwardFailure=yes)
port=$(python -c 'import constants; print(constants.CONTROLLER_PORT)')
remote_ranks=$(for w in $tpu_workers; do echo "${w%%:*}"; done | paste -sd,)
cd "$(dirname "$0")/.."

rsync -a --delete -e "ssh ${ssh_opts[*]}" --exclude .git --exclude results \
    --exclude __pycache__ --exclude '*.pyc' ./ "$peer:andrew/dynamic-disagg/"

# Timestamps cross hosts, so both clocks must be within a fraction of a millisecond.
offset='chronyc tracking | awk "/System time/ {print \$4}"'
for o in "$(eval "$offset")" "$(ssh "${ssh_opts[@]}" "$peer" "$offset")"; do
    awk -v o="$o" 'BEGIN {exit !(o != "" && o < 0.0005)}' ||
        { echo "clock offset '$o' s: hosts are not synchronised" >&2; exit 1; }
done

# The TPU workers reach the controller through the forwarded control port.
ssh "${ssh_opts[@]}" -R "$port:127.0.0.1:$port" "$peer" \
    "source ~/andrew/tpu_env.sh && cd ~/andrew/dynamic-disagg && exec python -m sim.tpu \
     --weights \$TPU_WEIGHTS --workers $tpu_workers $(printf '%q ' "$@")" &
remote=$!
trap 'kill $remote 2>/dev/null || true; ssh "${ssh_opts[@]}" "$peer" "pkill -u \$USER -f \"[s]im.tpu\"" || true' EXIT

# This host's profile selects an NCCL network plugin that is not installed.
NCCL_NET=Socket torchrun --standalone --nproc_per_node="$gpus" \
    -m scripts.run_experiment "$@" --sim-remote "$remote_ranks"
wait $remote || { echo "TPU workers exited with status $?" >&2; exit 1; }
