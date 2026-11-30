"""Multi-turn runner: one torchrun launch per (shape, layout, policy) runs the 6b rate ladder (ladder.py).

    MT_CONTROL_PORT=29710 torchrun --nproc_per_node=4 --master_port=29720 \
        experiments/06b-multiturn-shapes/run.py --plan experiments/06b-multiturn-shapes/plans/ladder_mtA_2p2d_BF.json

Experiment 6b copy of experiments/06-multiturn/run.py: the conversation shape comes from the plan (recorded in
headers and tags), and the rates come from ladder.walk() instead of a fixed list. That file was in turn copied
and trimmed from experiments/04-workload-split-flash2/run.py: same engine setup (flash2, 64 slots,
S 2048, prefill batch 1, four NCCL P2P channels), result matching and resume, early stop and ladder stop.
Added: a second process group for BF returns, a store budget per rank (free memory after warmup minus the
warmup's activation peak minus 2 GiB), and the multi-turn controller and worker loops. Results go to raw/<stage>/<layout>_<policy>_r<rate>.jsonl:
a header (config, summary, per-rank stats with store budget, counters and memory samples) and one record
per turn.

serve() and run_ladder() take the engine and the transfer link as arguments and never touch CUDA
themselves, so test_cpu.py runs them on gloo with a fake engine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

import conversations as cv  # noqa: E402
import ladder  # noqa: E402
from controller_mt import MultiTurnController  # noqa: E402
import slo  # noqa: E402
from worker_mt import Link, run_worker  # noqa: E402

LAYOUTS = {"coloc": ([0, 1, 2, 3], [0, 1, 2, 3]), "1p3d": ([0], [1, 2, 3]),
           "2p2d": ([0, 1], [2, 3]), "3p1d": ([0, 1, 2], [3])}
S, SLOTS, HEADROOM = 2048, 64, 2 << 30
MATCH_KEYS = ["shape", "layout", "policy", "rate", "n_conv", "duration_s", "warmup_s", "think_mean_s", "max_slots",
              "engine", "tpot_slo_s", "fail_frac"]


def control_port():
    return int(os.environ.get("MT_CONTROL_PORT", "29710"))


def role_of(layout, rank):
    p, _ = LAYOUTS[layout]
    return "mixed" if layout == "coloc" else "prefill" if rank in p else "decode"


def serve(plan, rate, rank, world, engine, link, budget, config):
    """One run. Rank 0 hosts the controller and runs its own worker in a thread. Returns
    (controller, summary, per-rank stats) on rank 0 and (None, None, None) elsewhere."""
    layout, policy = plan["layout"], plan["policy"]
    prefill_ranks, decode_ranks = LAYOUTS[layout]
    role = role_of(layout, rank)
    convs = cv.conversations(rate, config["duration_s"], config["think_mean_s"])
    # Every rank gets its budget: it bounds in-flight KV buffers too, not only the store (kvstore.py).
    args = (rank, role, engine, link, policy, budget, control_port())
    ctl = summary = gathered = None
    if rank == 0:
        ctl = MultiTurnController(convs, policy, prefill_ranks, decode_ranks, layout == "coloc", config,
                                  control_port(), config["warmup_s"], config["duration_s"], config["fail_frac"])
        out = []
        thread = threading.Thread(target=lambda: out.append(run_worker(*args)), daemon=True)
        thread.start()
        summary = ctl.run()
        thread.join(timeout=60.0)
        stats = out[0] if out else dict(rank=0, error="worker thread did not finish")
        gathered = [None] * world
    else:
        stats = run_worker(*args)
    dist.gather_object(stats, gathered, dst=0)
    return ctl, summary, gathered


def traffic(summary, ranks):
    """Totals over ranks: store counters and bytes moved each way, also per completed turn."""
    n = max(summary["n_completed"], 1)
    out = dict(bytes_fwd=sum(r.get("bytes_fwd", 0) for r in ranks), bytes_ret=sum(r.get("bytes_ret", 0) for r in ranks),
               late_returns=sum(r.get("late_returns", 0) for r in ranks),
               returns_skipped=sum(r.get("returns_skipped", 0) for r in ranks))
    for k in ("hits", "misses", "evictions", "rejected"):
        out[f"store_{k}"] = sum(r.get("store", {}).get(k, 0) for r in ranks)
    out.update(gb_fwd_per_turn=out["bytes_fwd"] / n / 1e9, gb_ret_per_turn=out["bytes_ret"] / n / 1e9)
    return out


def matching(path, expect):
    try:
        with open(path) as fh:
            header = json.loads(fh.readline())
    except (OSError, ValueError):
        return None
    config = header.get("config", {})
    ok = all(config.get(k) == expect[k] for k in MATCH_KEYS) and header.get("summary", {}).get("done")
    return header if ok else None


def find_result(raw, stage, tag, expect):
    """(tag, path, prior): the version whose config matches, else the first free _vN (never overwrite)."""
    v = 1
    while True:
        t = tag if v == 1 else f"{tag}_v{v}"
        path = Path(raw) / stage / f"{t}.jsonl"
        if not path.exists():
            return t, path, None
        prior = matching(path, expect)
        if prior is not None:
            return t, path, prior
        v += 1


def run_config(plan, rate, extra):
    duration = plan.get("duration_s", 240.0)
    p, d = LAYOUTS[plan["layout"]]
    tag = f"{plan['shape']}_{plan['layout']}_{plan['policy']}_r{rate:g}{plan.get('suffix', '')}"
    return tag, dict(tag=tag, stage=plan["stage"], shape=plan["shape"], shape_tokens=cv.SHAPES[plan["shape"]],
                     layout=plan["layout"], policy=plan["policy"], rate=rate,
                     n_conv=math.ceil(duration * rate), duration_s=duration, warmup_s=plan.get("warmup_s", 30.0),
                     think_mean_s=plan.get("think_mean_s", 3.0), fail_frac=plan.get("fail_frac", 0.10),
                     max_slots=plan.get("max_slots", SLOTS), tpot_slo_s=slo.TPOT_SLO, prefill_ranks=p,
                     decode_ranks=d, colocated=plan["layout"] == "coloc", max_seq_len=S, **extra)


def write(path, config, summary, ranks, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fh:
        fh.write(json.dumps({"_type": "header", "config": config, "summary": summary, "ranks": ranks}) + "\n")
        for rec in sorted(records, key=lambda r: r.rid):
            fh.write(json.dumps({"_type": "record", **rec.to_json()}) + "\n")
    os.replace(tmp, path)


def next_rate(plan, att):
    """The plan's fixed `rates` (CPU tests, smoke gates) in order, else the ladder over its `center`."""
    if "rates" in plan:
        return next((r for r in sorted(plan["rates"]) if r not in att), None)
    return ladder.walk(plan["center"], att, plan.get("given"), plan.get("bisections", ladder.BISECTIONS))[0]


def run_ladder(plan, rank, world, engine, link, budget, raw, extra):
    """Rank 0 picks each next rate from the results so far (finished runs on disk count, so a relaunch resumes)
    and broadcasts it; every rank then serves that run."""
    cv.set_shape(plan["shape"])
    att = dict({float(r): a for r, a in plan.get("known", {}).items()})   # orig: experiment 6's bracket
    while True:
        decision = [None, None, None]
        if rank == 0:
            while True:
                rate = next_rate(plan, att)
                if rate is None:
                    decision = ["end", None, None]
                    break
                tag, config = run_config(plan, rate, extra)
                tag, _, prior = find_result(raw, plan["stage"], tag, config)
                if prior is None:
                    decision = ["run", rate, tag]
                    break
                att[rate] = prior["summary"]["attainment_pct"]
                print(f"RESUME {tag}: {att[rate]:.1f}%", flush=True)
        dist.broadcast_object_list(decision, src=0)
        if decision[0] == "end":
            break
        rate = decision[1]
        tag, config = run_config(plan, rate, extra)
        config["tag"] = tag = decision[2]
        dist.barrier()
        if rank == 0:
            print("=" * 70 + f"\nRUN {tag}: {config['n_conv']} conversations", flush=True)
        ctl, summary, ranks = serve(plan, rate, rank, world, engine, link, budget, config)
        if rank == 0:
            summary.update(traffic(summary, ranks))
            write(Path(raw) / plan["stage"] / f"{tag}.jsonl", config, summary, ranks, ctl.metrics.records.values())
            att[rate] = summary["attainment_pct"]
            print(f"DONE {tag}: {summary['attainment_pct']:.1f}% ({summary['n_ok']}/{summary['n_scored_planned']}) "
                  f"hits {summary['hits']} misses {summary['misses']} evictions {summary['store_evictions']} "
                  f"early_stop={summary['early_stopped']}", flush=True)
        dist.barrier()
    if rank == 0 and "center" in plan:
        _, P, F = ladder.walk(plan["center"], att, plan.get("given"), plan.get("bisections", ladder.BISECTIONS))
        print(f"LADDER END {plan['shape']}_{plan['layout']}_{plan['policy']}: pass {P} fail {F}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.loads(Path(ap.parse_args().plan).read_text())
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    assert world == 4
    layout, role = plan["layout"], role_of(plan["layout"], rank)
    assert plan["policy"] in cv.POLICIES, plan["policy"]
    cv.set_shape(plan["shape"])
    os.environ.setdefault("NCCL_MAX_P2P_NCHANNELS", "4")
    assert os.environ["NCCL_MAX_P2P_NCHANNELS"] == "4", os.environ["NCCL_MAX_P2P_NCHANNELS"]
    import transfer
    import constants
    transfer.init_transfer_group(rank, world)
    ret = dist.new_group([0, 1, 2, 3])   # BF returns (see worker_mt.Link); every rank must create it
    device = torch.device(f"cuda:{local_rank}")

    os.environ.update(DISAGG_ENGINE="flash2", DISAGG_CHUNK_SIZE="0", DISAGG_PREFILL_BATCH="1", DISAGG_MAX_SEQ=str(S))
    from system.engine import Engine, Mode
    from system.worker import _warmup
    mode = {"prefill": Mode.PREFILL_ONLY, "decode": Mode.DECODE_ONLY, "mixed": Mode.MIXED}[role]
    engine = Engine(mode, device, plan.get("max_slots", SLOTS))
    assert engine.model.config._commit_hash == constants.MODEL_REVISION, engine.model.config._commit_hash
    torch.cuda.reset_peak_memory_stats(device)
    _warmup(engine, mode)
    if role != "decode":
        # Worst-case shapes before the clock starts: the longest full prefill and both delta prefills (masked SDPA
        # path) on the longest cached histories. Their activation peak is measured below and kept out of the budget.
        last = cv.TURNS - 1
        engine.prefill(cv.tokens(0, 0, cv.prompt_len(last)))
        for policy in ("BF", "PK"):
            _, cache = engine.prefill(cv.tokens(0, 0, cv.cached_len(policy, last)))
            engine.prefill(cv.tokens(0, cv.cached_len(policy, last), cv.prompt_len(last)), cache=cache)
            del cache
    torch.cuda.synchronize()
    p_ranks, d_ranks = LAYOUTS[layout]
    if layout != "coloc":
        # First use of each pair builds its communicator; do it now, on both groups.
        probe = torch.zeros(1, dtype=torch.bfloat16, device=device)
        for src in p_ranks:
            for dst in d_ranks:
                for a, b, group in ((src, dst, None), (dst, src, ret)):
                    if rank == a:
                        dist.send(probe, b, group=group)
                    elif rank == b:
                        dist.recv(probe, a, group=group)
                    dist.barrier()
        del probe
    # Budget (deviation, user decision 2026-11-29): free memory after setup, warmup and the NCCL communicators, minus
    # the warmup's activation peak above steady state, minus 2 GiB. "Free − 2 GiB" alone OOM'd in the stress gate:
    # prefill activations and allocator fragmentation don't fit in 2 GiB.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    activation_peak = torch.cuda.max_memory_allocated(device) - torch.cuda.memory_allocated(device)
    budget = torch.cuda.mem_get_info(device)[0] - activation_peak - HEADROOM
    link = Link(ret, constants.NUM_LAYERS, constants.NUM_KV_HEADS, constants.HEAD_DIM, torch.bfloat16, device)
    sources = sorted([*ROOT.glob("system/*.py"), *ROOT.glob("system/*.cu"), ROOT / "transfer.py",
                      ROOT / "constants.py",
                      # only the code that runs (not analyze/stage/tests), so analysis edits keep one hash
                      *(HERE / f for f in ("run.py", "worker_mt.py", "controller_mt.py", "kvstore.py",
                                           "conversations.py", "ladder.py", "slo.py"))])
    source_hash = hashlib.sha256(b"".join(
        str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() for p in sources)).hexdigest()
    extra = dict(engine="flash2", source_sha256=source_hash, model_revision=engine.model.config._commit_hash,
                 world_size=world, nccl_max_p2p_nchannels=os.environ["NCCL_MAX_P2P_NCHANNELS"],
                 headroom_bytes=HEADROOM, budget_rule="free after warmup and NCCL setup - warmup activation peak - 2 GiB")
    run_ladder(plan, rank, world, engine, link, budget, HERE / "raw", extra)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
