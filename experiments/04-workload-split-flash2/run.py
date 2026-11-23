"""Constant-S serving runner: one launch per layout covers every trace and rate.

    torchrun --nproc_per_node=4 experiments/04-workload-split-flash2/run.py \
        --plan experiments/04-workload-split-flash2/plans/repro_2p2d.json

Experiment 4 port of experiments/02-workload-split/run.py (86e0106): engine flash2, four NCCL
P2P channels, system/*.cu in the source hash, and an optional ladder stop at a TPOT SLO other
than the recorded one (plan key ladder_tpot_slo_s).

Adapted from scripts/run_experiment.py. Adds a ladder stop per trace, an
early-stopping controller, and per-rank busy-time meters on the engine instance.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

from system.controller import Controller  # noqa: E402
import slo  # noqa: E402

LAYOUTS = {"coloc": ([0, 1, 2, 3], [0, 1, 2, 3]), "1p3d": ([0], [1, 2, 3]),
           "2p2d": ([0, 1], [2, 3]), "3p1d": ([0, 1, 2], [3])}
S = 2048
SLOTS = 64
MATCH_KEYS = ["layout", "isl", "osl", "rate", "n_planned", "seed", "max_slots", "engine",
              "ttft_slo_s", "tpot_slo_s", "run_seconds", "prefill_batch", "chunk_size",
              "fail_frac"]


def load_trace(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


class EarlyStopController(Controller):
    """Stop dispatching once known failures exceed a limit; drain what was sent."""

    def __init__(self, *args, ttft_slo, tpot_slo, fail_limit, **kwargs):
        super().__init__(*args, **kwargs)
        self.ttft_slo, self.tpot_slo, self.fail_limit = ttft_slo, tpot_slo, fail_limit
        self.failed = set()
        self.stop = threading.Event()
        self.dispatched = threading.Event()
        self.n_dispatched = 0
        self.stop_t = None

    def _dispatch_loop(self, arrivals, t0):
        for rid, (req, offset) in enumerate(zip(self.trace, arrivals)):
            now = time.time()
            if t0 + offset > now:
                time.sleep(t0 + offset - now)
            if self.stop.is_set():
                break
            arrival_t = time.time()
            self.metrics.create(rid, req["prompt_len"], req["output_len"], arrival_t)
            worker = self.prefill_ranks[self._rr_prefill % len(self.prefill_ranks)]
            self._rr_prefill += 1
            if self.colocated:
                decode_rank = worker
            else:
                decode_rank = self.decode_ranks[self._rr_decode % len(self.decode_ranks)]
                self._rr_decode += 1
            rec = self.metrics.get(rid)
            rec.dispatch_t, rec.prefill_rank, rec.decode_rank = arrival_t, worker, decode_rank
            self.n_dispatched += 1
            self.server.send_to(worker, {
                "type": "REQ_META", "rid": rid, "prompt_len": req["prompt_len"],
                "max_new": req["output_len"], "seed": self.seed + rid,
                "decode_rank": decode_rank, "arrival_t": arrival_t})
        self.dispatched.set()

    def _handle(self, msg):
        super()._handle(msg)
        rid = msg.get("rid")
        rec = self.metrics.get(rid) if rid is not None else None
        if rec is None:
            return
        kind = msg.get("type")
        if kind == "HANDOFF" or (kind == "ADMITTED" and msg.get("prefill_end_t")):
            if rec.prefill_end_t - rec.arrival_t > self.ttft_slo:
                self.failed.add(rid)
        elif kind == "DONE" and not rec.meets_slo(self.ttft_slo, self.tpot_slo):
            self.failed.add(rid)
        if len(self.failed) > self.fail_limit and not self.stop.is_set():
            self.stop_t = time.time()
            self.stop.set()
            print(f"[controller] early stop: {len(self.failed)} failures, "
                  f"{self.n_dispatched} dispatched", flush=True)

    def run(self, drain_timeout=180.0, ready_timeout=600.0):
        self.server.wait_ready()
        n_workers = len(set(self.prefill_ranks) | set(self.decode_ranks))
        ready, deadline = 0, time.time() + ready_timeout
        while ready < n_workers:
            if time.time() > deadline:
                raise RuntimeError(f"only {ready}/{n_workers} workers READY")
            msg = self.server.poll(timeout=5.0)
            if msg and msg.get("type") == "READY":
                ready += 1
        arrivals = self._arrival_times()
        self.t0 = time.time()
        threading.Thread(target=self._dispatch_loop, args=(arrivals, self.t0), daemon=True).start()
        last_progress = time.time()
        self.timed_out = False
        while not (self.dispatched.is_set() and self._n_done >= self.n_dispatched):
            msg = self.server.poll(timeout=0.05)
            if msg is None:
                if time.time() - last_progress > drain_timeout:
                    print(f"[controller] drain timed out at {self._n_done}/{self.n_dispatched}")
                    self.timed_out = True
                    break
                continue
            self._handle(msg)
            last_progress = time.time()
        self.server.broadcast({"type": "SHUTDOWN"})
        time.sleep(0.5)
        self.server.close()


class Meter:
    """Busy-time counters wrapped around one engine instance's entry points."""

    def __init__(self, engine):
        self.engine, self.depth = engine, 0
        self.reset()
        for name in ("prefill", "prefill_batch"):
            setattr(engine, name, self._wrap_prefill(getattr(engine, name)))
        if engine.batch is not None:
            engine.decode_step = self._wrap_decode(engine.decode_step)

    def reset(self):
        self.t_reset = time.time()
        self.prefill_s = self.decode_s = self.batch_s = 0.0
        self.prefill_calls = self.steps = 0
        self.bins = defaultdict(lambda: [0.0, 0.0, 0.0, 0])

    def _wrap_prefill(self, fn):
        def wrapped(*args, **kwargs):
            self.depth += 1
            start = time.time()
            try:
                return fn(*args, **kwargs)
            finally:
                self.depth -= 1
                if self.depth == 0:
                    dt = time.time() - start
                    self.prefill_s += dt
                    self.prefill_calls += 1
                    self.bins[int(start)][0] += dt
        return wrapped

    def _wrap_decode(self, fn):
        def wrapped(*args, **kwargs):
            b = len(self.engine.batch)
            start = time.time()
            try:
                return fn(*args, **kwargs)
            finally:
                dt = time.time() - start
                self.decode_s += dt
                self.batch_s += b * dt
                self.steps += 1
                cell = self.bins[int(start)]
                cell[1] += dt
                cell[2] += b * dt
                cell[3] += 1
        return wrapped

    def snapshot(self, rank, role):
        return dict(rank=rank, role=role, t_reset=self.t_reset, t_end=time.time(),
                    prefill_s=self.prefill_s, prefill_calls=self.prefill_calls,
                    decode_s=self.decode_s, steps=self.steps, batch_s=self.batch_s,
                    mean_batch=self.batch_s / self.decode_s if self.decode_s else 0.0,
                    bins={str(k): v for k, v in sorted(self.bins.items())})


def matching(path, expect):
    try:
        with open(path) as fh:
            header = json.loads(fh.readline())
    except (OSError, ValueError):
        return None
    config = header.get("config", {})
    if all(config.get(k) == expect[k] for k in MATCH_KEYS) and header.get("summary", {}).get("done"):
        return header
    return None


def find_result(stage, tag, expect):
    """(tag, path, prior) for a run: the version whose recorded config matches `expect` if any,
    else the first free version. An existing file with a different config is never overwritten:
    the new run gets the next _vN tag (measured data is never replaced)."""
    v = 1
    while True:
        t = tag if v == 1 else f"{tag}_v{v}"
        path = HERE / "raw" / stage / f"{t}.jsonl"
        if not path.exists():
            return t, path, None
        prior = matching(path, expect)
        if prior is not None:
            return t, path, prior
        v += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    layout, stage = plan["layout"], plan["stage"]
    run_seconds, min_n = plan.get("run_seconds", 60), plan.get("min_n", 150)
    fail_frac, suffix = plan.get("fail_frac", 0.10), plan.get("suffix", "")
    ladder_stop = plan.get("ladder_stop", True)
    # TPOT SLO the ladder stop is scored at; None keeps 02's rule (the recorded tpot_slo_s)
    ladder_tpot = plan.get("ladder_tpot_slo_s")
    prefill_ranks, decode_ranks = LAYOUTS[layout]
    colocated = layout == "coloc"

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    assert world == 4
    role = "mixed" if colocated else "prefill" if rank in prefill_ranks else "decode"
    os.environ.setdefault("NCCL_MAX_P2P_NCHANNELS", "4")
    assert os.environ["NCCL_MAX_P2P_NCHANNELS"] == "4", os.environ["NCCL_MAX_P2P_NCHANNELS"]
    import transfer
    import torch.distributed as dist
    transfer.init_transfer_group(rank, world)
    device = torch.device(f"cuda:{local_rank}")

    entries = []
    for e in plan["entries"]:
        trace = load_trace(e["trace"])
        totals = {r["prompt_len"] + r["output_len"] for r in trace}
        assert totals == {S}, (e["trace"], totals)
        assert len({r["prompt_len"] for r in trace}) == 1
        entries.append(dict(e, requests=trace, isl=trace[0]["prompt_len"]))

    os.environ["DISAGG_ENGINE"] = "flash2"
    os.environ["DISAGG_CHUNK_SIZE"] = "0"
    os.environ["DISAGG_PREFILL_BATCH"] = "1"
    os.environ["DISAGG_MAX_SEQ"] = str(S)
    slots = plan.get("max_slots", SLOTS)
    from system.engine import Engine, Mode, make_prompt
    from system.worker import _warmup, run_worker
    mode = {"prefill": Mode.PREFILL_ONLY, "decode": Mode.DECODE_ONLY, "mixed": Mode.MIXED}[role]
    engine = Engine(mode, device, slots)
    import constants
    assert engine.model.config._commit_hash == constants.MODEL_REVISION, engine.model.config._commit_hash
    _warmup(engine, mode)
    torch.cuda.synchronize()
    if not colocated:
        probe = torch.zeros(1, dtype=torch.bfloat16, device=device)
        for src in prefill_ranks:
            for dst in decode_ranks:
                if rank == src:
                    dist.send(probe, dst)
                elif rank == dst:
                    dist.recv(probe, src)
                dist.barrier()
        del probe
    meter = Meter(engine)
    sources = sorted([*ROOT.glob("system/*.py"), *ROOT.glob("system/*.cu"), ROOT / "transfer.py", ROOT / "constants.py",
                      *HERE.glob("*.py")])
    source_hash = hashlib.sha256(b"".join(
        str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() for p in sources)).hexdigest()

    warmed = set()
    for ei, e in enumerate(entries):
        isl, osl = e["isl"], S - e["isl"]
        seed = e.get("seed", plan.get("seed", 1234))
        slos = slo.slos(isl)
        stopped = False
        for rate in sorted(e["rates"]):
            rs = e.get("run_seconds", run_seconds)  # an entry may override the plan's run length
            n = max(min_n, math.ceil(rate * rs))
            trace = [e["requests"][i % len(e["requests"])] for i in range(n)]
            tag = f"{layout}_i{isl}_r{rate:g}" + (f"_s{seed}" if seed != 1234 else "") + suffix
            out_path = HERE / "raw" / stage / f"{tag}.jsonl"
            config = dict(
                tag=tag, stage=stage, layout=layout, source_sha256=source_hash,
                model_revision=engine.model.config._commit_hash, full_shape_warmup=True,
                colocated=colocated, prefill_ranks=prefill_ranks, decode_ranks=decode_ranks,
                world_size=world, trace=e["trace"], isl=isl, osl=osl, rate=rate,
                n_requests=n, n_planned=n, trace_repeated=n > len(e["requests"]),
                engine="flash2", chunk_size=0, prefill_batch=1, seed=seed,
                max_seq_len=S, max_slots=slots, run_seconds=rs, fail_frac=fail_frac,
                nccl_max_p2p_nchannels=os.environ.get("NCCL_MAX_P2P_NCHANNELS"),
                pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), **slos)
            decision = [None, tag]
            if rank == 0:
                tag, out_path, prior = find_result(stage, tag, config)
                if stopped:
                    decision = ["skip", tag]
                elif prior is not None:
                    decision = ["resume", tag]
                    print(f"RESUME {tag}: {prior['summary']['attainment_planned_pct']:.1f}%", flush=True)
                    att_l = prior["summary"].get("attainment_ladder_planned_pct",
                                                 prior["summary"]["attainment_planned_pct"])
                    stopped = ladder_stop and att_l < 90
                else:
                    decision = ["run", tag]
            dist.broadcast_object_list(decision, src=0)
            tag = decision[1]
            out_path = HERE / "raw" / stage / f"{tag}.jsonl"
            config["tag"] = tag
            if decision[0] == "skip" and rank == 0:
                print(f"SKIP {tag} (ladder stop)", flush=True)
            if decision[0] != "run":
                continue
            if role != "decode" and isl not in warmed:
                engine.prefill_batch([make_prompt(isl, seed=0)])
                torch.cuda.synchronize()
            warmed.add(isl)
            dist.barrier()
            meter.reset()
            if rank == 0:
                print("=" * 70 + f"\nRUN {tag}: n={n} ttft_slo={slos['ttft_slo_s']*1e3:.1f} ms",
                      flush=True)
                controller = EarlyStopController(
                    trace=trace, rate=rate, prefill_ranks=prefill_ranks,
                    decode_ranks=decode_ranks, colocated=colocated, config=config, seed=seed,
                    ttft_slo=slos["ttft_slo_s"], tpot_slo=slos["tpot_slo_s"],
                    fail_limit=fail_frac * n)
                thread = threading.Thread(target=run_worker, daemon=True,
                                          args=(rank, role, device, slots), kwargs=dict(engine=engine))
                thread.start()
                controller.run()
                thread.join(timeout=30.0)
            else:
                run_worker(rank, role, device, slots, engine=engine)
            torch.cuda.synchronize()
            util = meter.snapshot(rank, role)
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(util, gathered, dst=0)
            if rank == 0:
                m = controller.metrics
                ok = sum(r.meets_slo(slos["ttft_slo_s"], slos["tpot_slo_s"]) for r in m.completed())
                done = len(m.completed())
                config.update(n_dispatched=controller.n_dispatched,
                              early_stopped=controller.stop.is_set(),
                              early_stop_t=controller.stop_t, t0=controller.t0,
                              drain_timed_out=controller.timed_out,
                              n_failed_seen=len(controller.failed), utilization=gathered)
                summary = m.summary(slos["ttft_slo_s"], slos["tpot_slo_s"])
                summary.update(done=True, n_ok=ok, n_completed=done,
                               attainment_planned_pct=100 * ok / n,
                               attainment_dispatched_pct=100 * ok / max(controller.n_dispatched, 1))
                lt = slos["tpot_slo_s"] if ladder_tpot is None else ladder_tpot
                ok_l = sum(r.meets_slo(slos["ttft_slo_s"], lt) for r in m.completed())
                summary.update(ladder_tpot_slo_s=lt, attainment_ladder_planned_pct=100 * ok_l / n)
                m.summary = lambda *a, _s=summary: _s
                m.write(str(out_path), slos["ttft_slo_s"], slos["tpot_slo_s"])
                att = summary["attainment_planned_pct"]
                print(f"DONE {tag}: planned {att:.1f}% dispatched "
                      f"{summary['attainment_dispatched_pct']:.1f}% ({controller.n_dispatched}/{n}, "
                      f"completed {done}) early_stop={controller.stop.is_set()} "
                      f"util={[round(u['prefill_s'] + u['decode_s'], 1) for u in gathered]} "
                      f"ladder@{lt*1e3:g}ms {summary['attainment_ladder_planned_pct']:.1f}%",
                      flush=True)
                stopped = ladder_stop and summary["attainment_ladder_planned_pct"] < 90
            dist.barrier()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
