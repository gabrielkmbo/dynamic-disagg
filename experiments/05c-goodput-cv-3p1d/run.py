"""Workload B goodput-vs-CV runner: one launch per layout runs the ladder of each of its CVs.

    torchrun --nproc_per_node=4 experiments/05b-goodput-cv/run.py --plan experiments/05b-goodput-cv/plans/cv_coloc_1-4.json

Experiment 5b port of experiments/05-burstiness/run.py (workload-experiments.md, "Experiment 5b"):
- each rate is tested on two arrival schedules (seeds 1234, 2345), n = 1000 each, generated on demand
  (make_traces.py); seed 2345 runs only if seed 1234 reaches 80%, and a rate passes at >= 90% pooled over both;
- per-seed early stop at more than 20% known failures (fail_frac 0.2), counted at TTFT slo.slos(1728) and TPOT 26 ms;
  experiment 5's instability rule is dropped; arrival time is still t0 + arrival_s;
- rates come from ladder.walk() (stateless, so a relaunch resumes from the finished runs on disk);
- a thread in rank 0 samples nvidia-smi every 30 s into the run log and the header; a run that saw a foreign GPU
  process is rerun once (the next _vN), and a rerun that saw one too is kept and flagged;
- tags {layout}_cv{cv}_r{rate}_s{seed}, results in raw/<stage>/.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

from system.controller import Controller  # noqa: E402
import ladder  # noqa: E402
import make_traces  # noqa: E402
import slo  # noqa: E402

LAYOUTS = {"coloc": ([0, 1, 2, 3], [0, 1, 2, 3]), "1p3d": ([0], [1, 2, 3]),
           "2p2d": ([0, 1], [2, 3]), "3p1d": ([0, 1, 2], [3])}
S, SLOTS = 2048, 64
TTFT_SLO = slo.slos(make_traces.ISL)["ttft_slo_s"]   # 443 ms
TPOT_SLO = 0.026          # the experiment's TPOT SLO (slo.py's TPOT_SLO is experiment 4's recorded 97.2 ms)
FAIL_FRAC, SEED_GATE, PASS = 0.2, 80.0, 90.0
SEEDS = make_traces.SEEDS


class ReplayController(Controller):
    """Replays arrival_s exactly (arrival time = t0 + arrival_s) and stops dispatching once known failures exceed
    fail_limit; what was dispatched drains."""

    def __init__(self, *args, fail_limit, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail_limit = fail_limit
        self.failed = set()
        self.stop = threading.Event()
        self.dispatched = threading.Event()
        self.n_dispatched = 0
        self.stop_t = None

    def _dispatch_loop(self, arrivals, t0):
        for rid, (req, offset) in enumerate(zip(self.trace, arrivals)):
            target = t0 + offset
            now = time.time()
            if target > now:
                time.sleep(target - now)
            if self.stop.is_set():
                break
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

    def _handle(self, msg):
        super()._handle(msg)
        rid = msg.get("rid")
        rec = self.metrics.get(rid) if rid is not None else None
        if rec is None:
            return
        kind = msg.get("type")
        if kind == "HANDOFF" or (kind == "ADMITTED" and msg.get("prefill_end_t")):
            if rec.prefill_end_t - rec.arrival_t > TTFT_SLO:
                self.failed.add(rid)
        elif kind == "DONE" and not rec.meets_slo(TTFT_SLO, TPOT_SLO):
            self.failed.add(rid)
        if len(self.failed) > self.fail_limit and not self.stop.is_set():
            self.stop_t = time.time()
            self.stop.set()
            print(f"[controller] early stop: {len(self.failed)} failures, {self.n_dispatched} dispatched", flush=True)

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


class CoTenancy:
    """Samples nvidia-smi every 30 s on rank 0 during a run; a sample with a pid that isn't one of our ranks is foreign."""

    def __init__(self, ours, period=30.0):
        self.ours, self.period, self.samples = set(ours), period, []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while True:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()
            apps = [line.split(",")[0].strip() for line in out.splitlines() if line.strip()]
            foreign = [p for p in apps if p.isdigit() and int(p) not in self.ours]
            self.samples.append(dict(t=time.time(), apps=out.splitlines(), foreign=foreign))
            print(f"COTENANCY {time.strftime('%H:%M:%S', time.gmtime())} foreign={foreign} apps={out.splitlines()}",
                  flush=True)
            if self.stop.wait(self.period):
                return

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        return dict(n_samples=len(self.samples), n_foreign_samples=sum(bool(s["foreign"]) for s in self.samples),
                    samples=self.samples)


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


def versions(stage, tag):
    """Finished results for this tag in version order (tag, tag_v2, ...) and the next free (tag, path)."""
    out, v = [], 1
    while True:
        t = tag if v == 1 else f"{tag}_v{v}"
        path = HERE / "raw" / stage / f"{t}.jsonl"
        if not path.exists():
            return out, (t, path)
        try:
            header = json.loads(path.open().readline())
            if header.get("summary", {}).get("done"):
                out.append(header)
        except ValueError:
            pass
        v += 1


def usable(stage, tag):
    """(header to use, or None if a run is needed): the first clean run; a run with a foreign GPU process is rerun
    once, and if the rerun also had one, the last run is kept (flagged)."""
    done, _ = versions(stage, tag)
    clean = [h for h in done if not h["config"]["cotenancy"]["n_foreign_samples"]]
    if clean:
        return clean[0]
    return done[-1] if len(done) >= 2 else None


def tag_of(layout, cv, rate, seed, suffix=""):
    return f"{layout}_cv{cv:g}_r{rate:g}_s{seed}{suffix}"


def rate_status(plan, cv, rate):
    """(pass/fail/None, next seed to run or None, per-seed headers) for one rate, from the results on disk."""
    stage, lay, sfx = plan["stage"], plan["layout"], plan.get("suffix", "")
    hs = {}
    for seed in plan.get("seeds", SEEDS):
        h = usable(stage, tag_of(lay, cv, rate, seed, sfx))
        if h is None:
            return None, seed, hs
        hs[seed] = h
        if seed == SEEDS[0] and h["summary"]["attainment_pct"] < SEED_GATE and len(plan.get("seeds", SEEDS)) > 1:
            return False, None, hs   # the pool can't reach 90%: seed 2345 is skipped
    ok = sum(h["summary"]["n_ok"] for h in hs.values())
    n = sum(h["config"]["n_planned"] for h in hs.values())
    return 100 * ok / n >= PASS, None, hs


def next_job(plan, entry):
    """The next (rate, seed) to run in this CV's ladder, or None when it is done (bracketed + bisected or at a limit).
    Rates listed in entry['failed'] (crashed twice) count as failed without a result."""
    cv, passed = entry["cv"], {}
    failed = {float(r) for r in entry.get("failed", [])}
    while True:
        rate = (next((r for r in entry["rates"] if r not in passed), None) if "rates" in entry
                else ladder.walk(entry["center"], passed)[0])
        if rate is None:
            return None
        if rate in failed:
            passed[rate] = False
            continue
        verdict, seed, _ = rate_status(plan, cv, rate)
        if seed is not None:
            return rate, seed
        passed[rate] = verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    layout, stage = plan["layout"], plan["stage"]
    prefill_ranks, decode_ranks = LAYOUTS[layout]
    colocated = layout == "coloc"
    cut = plan.get("cut")   # smoke gate: the first `cut` requests of the n = 1000 schedule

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
    pids = [None] * world
    dist.all_gather_object(pids, os.getpid())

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
    if role != "decode":
        engine.prefill_batch([make_prompt(make_traces.ISL, seed=0)])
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
                      ROOT / "constants.py", *(HERE / f for f in ("run.py", "slo.py", "ladder.py", "make_traces.py"))])
    source_hash = hashlib.sha256(b"".join(
        str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() for p in sources)).hexdigest()
    deadline = plan.get("deadline_epoch")

    for entry in plan["entries"]:
        cv = entry["cv"]
        while True:
            job = [None, None, None]
            if rank == 0:
                nxt = next_job(plan, entry)
                if nxt is not None and deadline and time.time() > deadline:
                    print(f"DEADLINE: not starting cv {cv:g} r{nxt[0]:g} s{nxt[1]} (past the 3.5 h limit)", flush=True)
                    nxt = None
                if nxt is not None:
                    rate, seed = nxt
                    _, (tag, _) = versions(stage, tag_of(layout, cv, rate, seed, plan.get("suffix", "")))
                    job = [rate, seed, tag]
            dist.broadcast_object_list(job, src=0)
            if job[0] is None:
                break
            rate, seed, tag = job
            trace, info = make_traces.trace(rate, cv, seed)
            if cut:
                trace = trace[:cut]
                arr = [r["arrival_s"] for r in trace]
                info = dict(info, n=cut, cut=cut, arrival_sha256=make_traces.arrival_hash(arr),
                            realized_gap_cv=make_traces.gap_cv(arr))
            n_req = len(trace)
            config = dict(
                tag=tag, stage=stage, layout=layout, workload="B", isl=make_traces.ISL, osl=make_traces.OSL,
                rate=rate, cv=cv, seed=seed, n_planned=n_req, n_requests=n_req,
                **{k: v for k, v in info.items() if k not in ("rate", "cv", "seed", "n")},
                ttft_slo_s=TTFT_SLO, tpot_slo_s=TPOT_SLO, fail_frac=FAIL_FRAC, seed_gate_pct=SEED_GATE,
                pass_pct=PASS, center=entry.get("center"), source_sha256=source_hash,
                model_revision=engine.model.config._commit_hash, engine="flash2", chunk_size=0, prefill_batch=1,
                max_seq_len=S, max_slots=slots, colocated=colocated, prefill_ranks=prefill_ranks,
                decode_ranks=decode_ranks, world_size=world, rank_pids=pids,
                nccl_max_p2p_nchannels=os.environ.get("NCCL_MAX_P2P_NCHANNELS"),
                pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
            dist.barrier()
            meter.reset()
            if rank == 0:
                print("=" * 70 + f"\nRUN {tag}: n={n_req} cv={cv:g} realized CV {info['realized_gap_cv']:.3f}",
                      flush=True)
                cot = CoTenancy(pids)
                controller = ReplayController(
                    trace=trace, rate=rate, prefill_ranks=prefill_ranks, decode_ranks=decode_ranks,
                    colocated=colocated, config=config, seed=seed, fail_limit=FAIL_FRAC * n_req)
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
                done = m.completed()
                ok = sum(r.meets_slo(TTFT_SLO, TPOT_SLO) for r in done)
                config.update(n_dispatched=controller.n_dispatched, early_stopped=controller.stop.is_set(),
                              early_stop_t=controller.stop_t, t0=controller.t0,
                              drain_timed_out=controller.timed_out, utilization=gathered, cotenancy=cot.close())
                lag = [r.dispatch_t - r.arrival_t for r in m.records.values()]
                summary = m.summary(TTFT_SLO, TPOT_SLO)
                summary.update(done=True, n_ok=ok, n_completed=len(done), attainment_pct=100 * ok / n_req,
                               n_failed_seen=len(controller.failed),
                               dispatch_lag_p99=sorted(lag)[int(0.99 * (len(lag) - 1))] if lag else None)
                m.summary = lambda *a, _s=summary: _s
                out_path = HERE / "raw" / stage / f"{tag}.jsonl"
                m.write(str(out_path), TTFT_SLO, TPOT_SLO)
                print(f"DONE {tag}: {summary['attainment_pct']:.1f}% ({ok}/{n_req}, dispatched "
                      f"{controller.n_dispatched}) early_stop={controller.stop.is_set()} "
                      f"foreign_samples={config['cotenancy']['n_foreign_samples']}/{config['cotenancy']['n_samples']}",
                      flush=True)
            dist.barrier()
        if rank == 0 and "center" in entry:
            passed = {}
            while (r := ladder.walk(entry["center"], passed)[0]) is not None:
                v, s, _ = rate_status(plan, cv, r)
                if s is not None:
                    break
                passed[r] = v
            print(f"LADDER {layout} cv {cv:g}: pass {ladder.walk(entry['center'], passed)[1]} "
                  f"fail {ladder.walk(entry['center'], passed)[2]}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
