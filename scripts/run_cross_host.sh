#!/usr/bin/env bash
# Start on the GPU host. See docs/kv-sim/DESIGN.md, "Across hosts".
# Usage: run_cross_host.sh GPU_COUNT "RANK:ROLE:CHIP ..." [driver arguments]
set -euo pipefail
: "${TPU_HOST:?Set TPU_HOST to the TPU host or its SSH alias}"
gpus=${1:?GPU worker count required}
read -ra workers <<< "${2:?TPU worker list required}"
shift 2
cd "$(dirname "$0")/.."

ssh_opts=(-o BatchMode=yes -o ExitOnForwardFailure=yes)
if [[ -n ${PD_LINK_KEY:-} ]]; then ssh_opts+=(-i "$PD_LINK_KEY"); fi
port=$(python -c 'import constants; print(constants.CONTROLLER_PORT)')
ranks=()
for worker in "${workers[@]}"; do ranks+=("${worker%%:*}"); done
remote_ranks=$(IFS=,; echo "${ranks[*]}")

# The clock-adjusted workers compare timestamps from both machines.
local_clock=$(chronyc tracking)
peer_clock=$(ssh "${ssh_opts[@]}" "$TPU_HOST" 'chronyc tracking')
for clock in "$local_clock" "$peer_clock"; do
    awk '/System time/ && $4 ~ /^[0-9]+([.][0-9]+)?$/ && $4 < 0.0005 {ok=1} END {exit !ok}' <<< "$clock" ||
        { echo 'Clock offset must be below 0.5 ms on both hosts.' >&2; exit 1; }
done

# Stage only the source and inputs needed by the worker in a private, run-specific directory.
stage=$(ssh "${ssh_opts[@]}" "$TPU_HOST" 'mktemp -d /tmp/dynamic-disagg.XXXXXXXXXX')
[[ $stage =~ ^/tmp/dynamic-disagg\.[[:alnum:]]{10}$ ]] || { echo 'Unexpected remote staging path.' >&2; exit 1; }
remote_pid=
gpu_pid=
cleanup() {
    for pid in "$remote_pid" "$gpu_pid"; do
        if [[ -n $pid ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    ssh "${ssh_opts[@]}" "$TPU_HOST" "rm -rf -- $stage" </dev/null
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
git ls-files -z -- constants.py transfer.py backends scripts sim system traces \
    experiments/04-workload-split-flash2/{traces,tpot26/serving.csv} |
    COPYFILE_DISABLE=1 tar --no-xattrs -czf - --null -T - |
    ssh "${ssh_opts[@]}" "$TPU_HOST" "tar -xzf - -C $stage"

# A user-supplied trace can be outside the checkout. Send exactly that file as well.
peer_args=("$@")
for ((i=0; i<${#peer_args[@]}; i++)); do
    case "${peer_args[i]}" in
        --trace) ((i+=1)); trace=${peer_args[i]:?trace required};;
        --trace=*) trace=${peer_args[i]#--trace=};;
        *) continue;;
    esac
    if [[ -f $trace ]]; then
        ssh "${ssh_opts[@]}" "$TPU_HOST" "cat > $stage/input.jsonl" < "$trace"
        if [[ ${peer_args[i]} == --trace=* ]]; then peer_args[i]=--trace=input.jsonl
        else peer_args[i]=input.jsonl; fi
    fi
done

# The private PTY delivers SIGHUP to this worker when its SSH session closes.
# The environment script runs in the TPU user's home before changing to the staging directory.
printf -v setup '%q' "${TPU_ENV:-andrew/tpu_env.sh}"
printf -v args ' %q' --workers "${workers[@]}" "${peer_args[@]}"
printf -v command '%q' "set -e; source $setup; cd $stage; exec python -m sim.tpu --weights \"\${TPU_WEIGHTS:?set TPU_WEIGHTS in TPU_ENV}\"$args"
ssh -ntt "${ssh_opts[@]}" -R "$port:127.0.0.1:$port" "$TPU_HOST" "bash -c $command" &
remote_pid=$!
NCCL_NET=Socket torchrun --standalone --nproc_per_node="$gpus" \
    -m scripts.run_experiment "$@" --sim-remote "$remote_ranks" &
gpu_pid=$!

# Either side can fail before its peer completes rendezvous.
while kill -0 "$remote_pid" 2>/dev/null && kill -0 "$gpu_pid" 2>/dev/null; do sleep 1; done
if ! kill -0 "$remote_pid" 2>/dev/null; then
    wait "$remote_pid"
    remote_pid=
fi
wait "$gpu_pid"
gpu_pid=
if [[ -n $remote_pid ]]; then wait "$remote_pid"; remote_pid=; fi
