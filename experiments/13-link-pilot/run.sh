#!/bin/bash
# Experiment 13: time KV-sized transfers from the TPU VM's memory to the GPU host's
# memory over 1, 8, 16 and 32 direct TCP streams, and the probe alone over loopback
# on each host. CPU only; no accelerator is touched. Design and predictions: CARD.md.
#
#   experiments/13-link-pilot/run.sh            # about 115 GB across regions, 6 minutes
#   experiments/13-link-pilot/run.sh --smoke    # 8 streams, short counts, about 5 GB
#   experiments/13-link-pilot/run.sh --rerun    # the queue stage again, 16 streams, about 185 GB
#
# Results: results/{cross-N,loop-gpu-32,loop-tpu-32}.jsonl (results/rerun/ for --rerun), then score.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
gpu=10.90.0.94 tpu=10.91.0.2 port=34801 nic=ens8
peer=(ssh -i "$HOME/andrew/pd_link_key" -o BatchMode=yes -o ConnectTimeout=8 "team2@$tpu")
out=$here/results streams="1 8 16 32" plan="--warm 3 --lone 5 --idle 5 --replay 100"
if [[ ${1:-} == --smoke ]]; then
    out=$out/smoke streams="8" plan="--warm 2 --lone 2 --idle 1 --replay 10"
fi
if [[ ${1:-} == --rerun ]]; then
    # The queue stage again (CARD.md, 2026-11-29): 16 streams, load set from the sustained
    # rate, about 185 GB. Another job's CPU load lowers the rate, so it waits for idle chips.
    # RERUN_DIR names another directory under results/, RERUN_STREAMS other stream counts.
    out=$out/${RERUN_DIR:-rerun} streams="${RERUN_STREAMS:-16}"
    plan="--warm 3 --lone 5 --idle 0 --burst 12 --replay 300 --rho 0.8 0.9"
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z $busy ]] || { echo "GPUs are in use (pids $(echo $busy)), not starting" >&2; exit 1; }
    busy=$("${peer[@]}" "ps -eo user:20,args | grep -E '[j]ax|[s]im.tpu|[m]ixed_serving|[n]ative_tpu|[p]hysical_' || true")
    [[ -z $busy ]] || { echo "TPU VM is in use, not starting: $busy" >&2; exit 1; }
fi
mkdir -p "$out"

# Timestamps cross hosts, so both clocks must be within a fraction of a millisecond.
offset='chronyc tracking | awk "/System time/ {print \$4}"'
for o in "$(eval "$offset")" "$("${peer[@]}" "$offset")"; do
    awk -v o="$o" 'BEGIN {exit !(o != "" && o < 0.0005)}' ||
        { echo "clock offset '$o' s: hosts are not synchronised" >&2; exit 1; }
done

# Both hosts are shared: do not add traffic to a network card someone else is using.
mbps='t() { cat /sys/class/net/NIC/statistics/rx_bytes /sys/class/net/NIC/statistics/tx_bytes |
    awk "{s += \$1} END {print s}"; }; a=$(t); sleep 2; b=$(t); echo $(( (b - a) * 4 / 1000000 ))'
mbps=${mbps//NIC/$nic}
for rate in "$(eval "$mbps")" "$("${peer[@]}" "$mbps")"; do
    (( rate < 50 )) || { echo "network card carries $rate Mb/s of other traffic, not starting" >&2; exit 1; }
done

kv() {   # host (gpu or tpu), then kvlink.py arguments
    local where=$1; shift
    if [[ $where == gpu ]]; then timeout 1500 python3 "$here/kvlink.py" "$@"
    else "${peer[@]}" "timeout 1500 python3 - $*" < "$here/kvlink.py"; fi
}
cleanup() {
    pkill -u "$USER" -f "[k]vlink.py" || true
    "${peer[@]}" "pkill -u \$USER -f '[p]ython3 - (send|recv)'" || true
}
trap cleanup EXIT

run() {   # name, receiving host, its address, sending host, the sender's address, streams, plan...
    local name=$1 rhost=$2 raddr=$3 shost=$4 saddr=$5 n=$6; shift 6
    local file=$out/$name.jsonl sink=$out/$name.recv rx=/sys/class/net/$nic/statistics/rx_bytes
    echo "$(date -u +%T) $name"
    kv "$rhost" recv "$raddr" $port "$n" --peer "$saddr" > "$sink" &
    local receiver=$!
    for _ in $(seq 100); do grep -q ready "$sink" 2>/dev/null && break; sleep 0.2; done
    grep -q ready "$sink" || { echo "$name: receiver did not start" >&2; exit 1; }
    local before; before=$(cat $rx)
    kv "$shost" send "$raddr" $port "$n" "$@" > "$file.partial"
    wait $receiver
    grep -v ready "$sink" >> "$file.partial"
    echo "{\"stage\": \"nic\", \"rx_bytes\": $(( $(cat $rx) - before ))}" >> "$file.partial"
    mv "$file.partial" "$file"; rm "$sink"
}

if [[ -z ${1:-} ]]; then
    # What the probe moves with no link in the way: the bound on each host.
    run loop-gpu-32 gpu 127.0.0.1 gpu 127.0.0.1 32 --warm 1 --lone 3 --idle 0 --replay 0
    run loop-tpu-32 tpu 127.0.0.1 tpu 127.0.0.1 32 --warm 1 --lone 3 --idle 0 --replay 0
fi
for n in $streams; do
    if (( n == 1 )); then run cross-1 gpu $gpu tpu $tpu 1 --sizes C --warm 1 --lone 3 --idle 0 --replay 0
    else run cross-$n gpu $gpu tpu $tpu "$n" $plan; fi
done
echo "$(date -u +%T) done; python3 $here/score.py $out"
