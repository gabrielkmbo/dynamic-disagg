#!/usr/bin/env bash
# Experiment 11, TPU side. Gabe's mixed_serving.py unchanged, started over SSH by the
# GPU host. A copy of his a100-jan-k5-r3/peer_node.sh with one difference: the JAX
# compilation cache is under ~/andrew, so nothing is written in his directories.
set -euo pipefail
base=/home/team2/gabe/physical-serving-runs/paper-followup
repo=$base/engine-tree
engine=$repo/experiments/05-spec-disaggregation
test "$(git -C "$repo" rev-parse HEAD)" = 3b3839736cffe5d1b66b671868df75d85cfd9649
export PYTHONPATH="$repo:$engine:/home/team2/gabe/spec-disaggregation-exact"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TPU_LOG_DIR=/home/team2/.cache/tpu-logs JAX_COMPILATION_CACHE_DIR=/home/team2/andrew/cache/gabe-jax
exec /home/team2/andrew/tpu-venv/bin/python -u "$engine/mixed_serving.py" --hardware v6e \
    --target /home/team2/gabe/checkpoints/Qwen3-8B --draft /home/team2/gabe/checkpoints/Qwen3-0.6B --stdio "$@"
