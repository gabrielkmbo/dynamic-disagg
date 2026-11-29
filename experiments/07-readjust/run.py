"""Readjustment-interval runner: one launch per (segment, layout) replays one Azure 2024 trace segment.

    torchrun --nproc_per_node=4 experiments/07-readjust/run.py --plan experiments/07-readjust/plans/seg1_2p2d.json

Experiment 7 port of experiments/05-burstiness/run.py. Changes (workload-experiments.md, "Experiment 7"):
- lengths vary per request: assert ISL + OSL <= 2048 (no constant-ISL assertion);
- each record carries its own TTFT SLO (slo.slos(ISL')), its service and the `scored` flag (false in the lead-in);
- no CV and no instability rule; one run per plan, tag {layout}_seg{k};
- arrival time is t0 + arrival_s as in experiment 5; no early stop, every request drains.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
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
TPOT_SLO = 0.026
MATCH_KEYS = ["layout", "segment", "trace_sha256", "n_planned", "seed", "max_slots", "engine", "tpot_slo_s",
              "prefill_batch", "chunk_size", "cut_s"]


def load_trace(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


class ReplayController(Controller):
    """Replays arrival_s exactly; no early stop. Arrival time = t0 + arrival_s."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dispatched = threading.Event()
        self.n_dispatched = 0

    def _dispatch_loop(self, arrivals, t0):
        for rid, (req, offset) in enumerate(zip(self.trace, arrivals)):
            target = t0 + offset
            now = time.time()
            if target > now:
                time.sleep(target - now)
            dispatch_t = time.time()
            self.metrics.create(rid, req["prompt_len"], req["output_len"], target)
            worker = self.prefill_ranks[self._rr_prefill % len(self.prefill_ranks)]
            self._rr_prefill += 1
            if self.colocated:
                decode_rank = worker
            else:
                decode_rank = self.decode_ranks[self._rr_decode % len(self.decode_ranks)]
                self._rr_decode += 1
            rec = self.metrics.get(rid)
            rec.dispatch_t, rec.prefill_rank, rec.decode_rank = dispatch_t, worker, decode_rank
            self.n_dispatched += 1
            self.server.send_to(worker, {
                "type": "REQ_META", "rid": rid, "prompt_len": req["prompt_len"],
                "max_new": req["output_len"], "seed": self.seed + rid,
                "decode_rank": decode_rank, "arrival_t": target})
        self.dispatched.set()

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
        # No-progress timeout is a hang detector only (arrivals never pause for 180 s here).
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


def run_config(plan, trace):
    """The parts of a run's config that identify it (also used by stage.py's dry run)."""
    k = plan["segment"]
    tag = f"{plan['layout']}_seg{k}" + plan.get("suffix", "")
    body = json.dumps([[r["prompt_len"], r["output_len"], r["arrival_s"], r["scored"]] for r in trace])
    return tag, dict(layout=plan["layout"], segment=k, trace_sha256=hashlib.sha256(body.encode()).hexdigest(),
                     n_planned=len(trace), n_requests=len(trace), n_scored=sum(r["scored"] for r in trace),
                     seed=plan.get("seed", 1234), max_slots=plan.get("max_slots", SLOTS), engine="flash2",
                     tpot_slo_s=TPOT_SLO, prefill_batch=1, chunk_size=0, cut_s=plan.get("cut_s"), p=plan.get("p"))


def plan_trace(plan):
    trace = load_trace(plan["trace"])
    if plan.get("cut_s") is not None:
        trace = [r for r in trace if r["arrival_s"] < plan["cut_s"]]
    assert all(1 <= r["prompt_len"] and 1 <= r["output_len"] and r["prompt_len"] + r["output_len"] <= S
               for r in trace)
    return trace


def write_run(path, metrics, trace, config, summary):
    """Like MetricStore.write, plus each record's TTFT SLO, service and scored flag."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(json.dumps({"_type": "header", "config": config, "summary": summary}) + "\n")
        for rec in sorted(metrics.records.values(), key=lambda r: r.rid):
            row = trace[rec.rid]
            fh.write(json.dumps({"_type": "record", **rec.to_json(), "service": row["service"],
                                 "scored": row["scored"], "ttft_slo_s": slo.slos(row["prompt_len"])["ttft_slo_s"],
                                 "tpot_slo_s": TPOT_SLO}) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    layout, stage = plan["layout"], plan["stage"]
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
    trace = plan_trace(plan)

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
    if role != "decode":  # the trace has every length, so warm a spread of them
        for n in (16, 64, 256, 512, 1024, 2000):
            engine.prefill_batch([make_prompt(n, seed=0)])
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
    # Only the files that run code: analysis edits must not change the run hash.
    sources = sorted([*ROOT.glob("system/*.py"), *ROOT.glob("system/*.cu"), ROOT / "transfer.py",
                      ROOT / "constants.py", HERE / "run.py", HERE / "slo.py"])
    source_hash = hashlib.sha256(b"".join(
        str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() for p in sources)).hexdigest()

    tag, config = run_config(plan, trace)
    config.update(tag=tag, stage=stage, source_sha256=source_hash, model_revision=engine.model.config._commit_hash,
                  full_shape_warmup=True, colocated=colocated, prefill_ranks=prefill_ranks,
                  decode_ranks=decode_ranks, world_size=world, trace=plan["trace"], max_seq_len=S,
                  ttft_slo="per request: slo.slos(prompt_len)",
                  nccl_max_p2p_nchannels=os.environ.get("NCCL_MAX_P2P_NCHANNELS"),
                  pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    decision = [None, tag]
    if rank == 0:
        tag, out_path, prior = find_result(stage, tag, config)
        decision = ["resume" if prior is not None else "run", tag]
        if prior is not None:
            print(f"RESUME {tag}: {prior['summary']['attainment_scored_pct']:.1f}%", flush=True)
    dist.broadcast_object_list(decision, src=0)
    tag = decision[1]
    out_path = HERE / "raw" / stage / f"{tag}.jsonl"
    config["tag"] = tag
    if decision[0] == "run":
        dist.barrier()
        meter.reset()
        if rank == 0:
            print("=" * 70 + f"\nRUN {tag}: n={len(trace)} scored={config['n_scored']}", flush=True)
            controller = ReplayController(trace=trace, rate=None, prefill_ranks=prefill_ranks,
                                          decode_ranks=decode_ranks, colocated=colocated, config=config,
                                          seed=plan.get("seed", 1234))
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
            done = {r.rid for r in m.completed()}
            ok = [r.rid in done and r.meets_slo(slo.slos(r.prompt_len)["ttft_slo_s"], TPOT_SLO)
                  for r in m.records.values()]
            scored = [trace[r.rid]["scored"] for r in m.records.values()]
            recs = [r for r in m.records.values() if r.rid in done and trace[r.rid]["scored"]]
            lag = [r.dispatch_t - r.arrival_t for r in m.records.values()]
            dec = [u for u in gathered if u["role"] in ("decode", "mixed")]
            config.update(n_dispatched=controller.n_dispatched, early_stopped=False, t0=controller.t0,
                          drain_timed_out=controller.timed_out, utilization=gathered)
            n_sc = sum(scored)
            summary = dict(
                done=True, n_completed=len(done), n_scored=n_sc,
                n_ok_scored=sum(o and s for o, s in zip(ok, scored)),
                attainment_scored_pct=100 * sum(o and s for o, s in zip(ok, scored)) / max(n_sc, 1),
                attainment_all_pct=100 * sum(ok) / len(trace),
                **{f"ttft_p{q}": pct([r.ttft for r in recs], q / 100) for q in (50, 90, 99)},
                **{f"tpot_p{q}": pct([r.tpot for r in recs if r.output_len > 1], q / 100) for q in (50, 90, 99)},
                dispatch_lag_p50=pct(lag, 0.5), dispatch_lag_p99=pct(lag, 0.99), dispatch_lag_max=max(lag),
                drain_s=max(r.done_t for r in m.records.values()) - (controller.t0 + trace[-1]["arrival_s"]),
                mean_decode_batch=sum(u["batch_s"] for u in dec) / max(sum(u["decode_s"] for u in dec), 1e-9))
            write_run(out_path, m, trace, config, summary)
            print(f"DONE {tag}: scored attainment {summary['attainment_scored_pct']:.1f}% "
                  f"({len(done)}/{len(trace)} completed) p90 ttft {summary['ttft_p90']*1e3:.0f} ms "
                  f"tpot {summary['tpot_p90']*1e3:.1f} ms drain {summary['drain_s']:.1f} s "
                  f"lag p99 {summary['dispatch_lag_p99']*1e3:.2f} ms timeout={controller.timed_out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
