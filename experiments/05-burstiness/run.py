"""Burstiness runner: one launch per layout covers every workload and CV.

    torchrun --nproc_per_node=4 experiments/05-burstiness/run.py --plan experiments/05-burstiness/plans/cv_2p2d.json

Experiment 5 port of experiments/04-workload-split-flash2/run.py. Changes (workload-experiments.md, "Experiment 5"):
- traces carry arrival_s, replayed as scheduled; arrival time is t0 + arrival_s, not the dispatcher wake-up,
  so dispatch lag counts in TTFT;
- cv and the arrival-schedule hash are in the config and MATCH_KEYS;
- no early stop (fail_frac None) and no ladder stop: every request is dispatched and drained;
- instead, the instability rule: within an entry, CV 1 runs first; if it is unstable the other CVs are skipped;
- tags {layout}_{workload}_cv{cv}, results in raw/<stage>/.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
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
CV_ORDER = [1, 0.5, 2, 4, 8]
MATCH_KEYS = ["layout", "workload", "isl", "osl", "rate", "cv", "arrival_sha256", "n_planned", "seed",
              "max_slots", "engine", "ttft_slo_s", "tpot_slo_s", "duration_s", "prefill_batch", "chunk_size",
              "fail_frac"]
# Prediction table from the design doc (exp. 4 goodput at 26 ms); B 3P1D is "borderline".
PREDICTED = {("A", "2p2d"): "unstable", ("A", "3p1d"): "unstable", ("B", "1p3d"): "unstable",
             ("B", "3p1d"): "borderline", ("C", "1p3d"): "unstable"}
# Deviation (user, 2026-11-29 04:00 UTC): the design doc's q4/q2 threshold is 3, but a backlog growing linearly
# from t = 0 gives q4/q2 = (7/8)/(3/8) = 2.33, so 3 is never reached. Threshold 2; the drain condition is unchanged.
RATIO_THRESHOLD = 2.0
DRAIN_FRAC = 0.25


def is_unstable(stab):
    """Re-applied to stored ratios on resume, so results from before the threshold change classify the same way."""
    return bool(stab.get("q4_q2_ttft_ratio", 0) > RATIO_THRESHOLD and stab.get("drain_frac", 0) > DRAIN_FRAC)


def load_trace(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def arrival_hash(arrivals):
    return hashlib.sha256(json.dumps(list(arrivals)).encode()).hexdigest()


def gap_cv(arrivals):
    gaps = [b - a for a, b in zip([0.0, *arrivals[:-1]], arrivals)]
    mean = sum(gaps) / len(gaps)
    return statistics.pstdev(gaps) / mean


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def stability(records, duration):
    """The design doc's instability rule, from one run's records (dicts or RequestRecords as dicts)."""
    recs = sorted(records, key=lambda r: r["arrival_t"])
    n = len(recs)
    q2 = [r["ttft"] for r in recs[n // 4:n // 2]]
    q4 = [r["ttft"] for r in recs[3 * n // 4:]]
    last_arrival = max(r["arrival_t"] for r in recs)
    last_done = max(r["done_t"] for r in recs)
    ratio = statistics.median(q4) / statistics.median(q2)
    drain = last_done - last_arrival
    unstable = ratio > RATIO_THRESHOLD and drain > DRAIN_FRAC * duration
    return dict(unstable=unstable, ratio_threshold=RATIO_THRESHOLD, q4_q2_ttft_ratio=ratio, drain_s=drain, drain_frac=drain / duration)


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


def run_config(plan, e, cv, trace):
    """The parts of a run's config that identify it (also used by stage.py's dry run)."""
    isl, osl = trace[0]["prompt_len"], trace[0]["output_len"]
    arr = [r["arrival_s"] for r in trace]
    fail_frac = plan.get("fail_frac")
    tag = f"{plan['layout']}_{e['workload']}_cv{cv:g}" + plan.get("suffix", "")
    return tag, dict(
        layout=plan["layout"], workload=e["workload"], isl=isl, osl=osl, rate=e["rate"], cv=cv,
        arrival_sha256=arrival_hash(arr), realized_gap_cv=gap_cv(arr), realized_rate=len(arr) / arr[-1],
        n_planned=len(trace), n_requests=len(trace), seed=plan.get("seed", 1234),
        max_slots=plan.get("max_slots", SLOTS), engine="flash2", duration_s=e["duration_s"],
        prefill_batch=1, chunk_size=0, fail_frac=fail_frac, **slo.slos(isl))


def entry_traces(e, cut_s=None):
    out = {}
    for cv in e["cvs"]:
        trace = load_trace(e["traces"][f"{cv:g}"])
        if cut_s is not None:
            trace = [r for r in trace if r["arrival_s"] < cut_s]
        totals = {r["prompt_len"] + r["output_len"] for r in trace}
        assert totals == {S}, (e["traces"][f"{cv:g}"], totals)
        assert len({r["prompt_len"] for r in trace}) == 1
        assert all("arrival_s" in r for r in trace)
        out[cv] = trace
    return out


def ordered(cvs):
    return sorted(cvs, key=lambda c: CV_ORDER.index(c) if c in CV_ORDER else len(CV_ORDER) + c)


def progress(msg):
    line = f"- {time.strftime('%H:%M', time.gmtime())} {msg}"
    with (HERE / "PROGRESS.md").open("a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    layout, stage = plan["layout"], plan["stage"]
    cut_s = plan.get("cut_s")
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

    entries = [dict(e, by_cv=entry_traces(e, cut_s)) for e in plan["entries"]]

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
    # Only the files that run code: analysis edits must not change the run hash.
    sources = sorted([*ROOT.glob("system/*.py"), *ROOT.glob("system/*.cu"), ROOT / "transfer.py",
                      ROOT / "constants.py", HERE / "run.py", HERE / "slo.py"])
    source_hash = hashlib.sha256(b"".join(
        str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() for p in sources)).hexdigest()

    warmed = set()
    for e in entries:
        seed = plan.get("seed", 1234)
        unstable = False
        for cv in ordered(e["cvs"]):
            trace = e["by_cv"][cv]
            tag, config = run_config(plan, e, cv, trace)
            isl = config["isl"]
            slos = slo.slos(isl)
            config.update(tag=tag, stage=stage, source_sha256=source_hash,
                          model_revision=engine.model.config._commit_hash, full_shape_warmup=True,
                          colocated=colocated, prefill_ranks=prefill_ranks, decode_ranks=decode_ranks,
                          world_size=world, trace=e["traces"][f"{cv:g}"], cut_s=cut_s, max_seq_len=S,
                          nccl_max_p2p_nchannels=os.environ.get("NCCL_MAX_P2P_NCHANNELS"),
                          pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
            decision = [None, tag]
            if rank == 0:
                tag, out_path, prior = find_result(stage, tag, config)
                if unstable:
                    decision = ["skip", tag]
                elif prior is not None:
                    decision = ["resume", tag]
                    print(f"RESUME {tag}: {prior['summary']['attainment_planned_pct']:.1f}%", flush=True)
                    if cv == 1 and plan.get("instability_rule", True):
                        unstable = is_unstable(prior["summary"]["stability"])
                else:
                    decision = ["run", tag]
            dist.broadcast_object_list(decision, src=0)
            tag = decision[1]
            out_path = HERE / "raw" / stage / f"{tag}.jsonl"
            config["tag"] = tag
            if decision[0] == "skip" and rank == 0:
                print(f"SKIP {tag} (unstable at CV 1)", flush=True)
            if decision[0] != "run":
                continue
            if role != "decode" and isl not in warmed:
                engine.prefill_batch([make_prompt(isl, seed=0)])
                torch.cuda.synchronize()
            warmed.add(isl)
            dist.barrier()
            meter.reset()
            if rank == 0:
                print("=" * 70 + f"\nRUN {tag}: n={len(trace)} cv={cv:g} "
                      f"ttft_slo={slos['ttft_slo_s']*1e3:.1f} ms", flush=True)
                controller = ReplayController(
                    trace=trace, rate=e["rate"], prefill_ranks=prefill_ranks,
                    decode_ranks=decode_ranks, colocated=colocated, config=config, seed=seed)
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
                n = len(trace)
                done = m.completed()
                ok = sum(r.meets_slo(slos["ttft_slo_s"], slos["tpot_slo_s"]) for r in done)
                recs = [r.to_json() for r in done]
                lag = [r.dispatch_t - r.arrival_t for r in m.records.values()]
                dec = [u for u in gathered if u["role"] in ("decode", "mixed")]
                stab = (stability(recs, e["duration_s"] if cut_s is None else cut_s)
                        if len(done) == n else dict(unstable=None, incomplete=True))
                config.update(n_dispatched=controller.n_dispatched, early_stopped=False, t0=controller.t0,
                              drain_timed_out=controller.timed_out, utilization=gathered)
                summary = m.summary(slos["ttft_slo_s"], slos["tpot_slo_s"])
                summary.update(
                    done=True, n_ok=ok, n_completed=len(done), attainment_planned_pct=100 * ok / n,
                    ttft_p99=pct([r["ttft"] for r in recs], 0.99), tpot_p99=pct([r["tpot"] for r in recs], 0.99),
                    dispatch_lag_p50=pct(lag, 0.5), dispatch_lag_p99=pct(lag, 0.99), dispatch_lag_max=max(lag),
                    drain_s=max(r["done_t"] for r in recs) - (controller.t0 + trace[-1]["arrival_s"])
                    if recs else None,
                    mean_decode_batch=sum(u["batch_s"] for u in dec) / max(sum(u["decode_s"] for u in dec), 1e-9),
                    stability=stab)
                m.summary = lambda *a, _s=summary: _s
                m.write(str(out_path), slos["ttft_slo_s"], slos["tpot_slo_s"])
                print(f"DONE {tag}: {summary['attainment_planned_pct']:.1f}% ({len(done)}/{n} completed) "
                      f"p90 ttft {summary['ttft_p90']*1e3:.0f} ms tpot {summary['tpot_p90']*1e3:.1f} ms "
                      f"drain {summary['drain_s']:.1f} s lag p99 {summary['dispatch_lag_p99']*1e3:.2f} ms "
                      f"max {summary['dispatch_lag_max']*1e3:.2f} ms timeout={controller.timed_out}", flush=True)
                if cv == 1 and plan.get("instability_rule", True):
                    unstable = bool(stab.get("unstable"))
                    pred = PREDICTED.get((e["workload"], layout), "stable")
                    got = "unstable" if unstable else "stable"
                    agree = "agrees" if pred == got or pred == "borderline" else "**disagrees**"
                    progress(f"stability {layout} {e['workload']} CV 1: {got} (q4/q2 median TTFT "
                             f"{stab.get('q4_q2_ttft_ratio', float('nan')):.2f}, drain {summary['drain_s']:.1f} s = "
                             f"{stab.get('drain_frac', float('nan')):.2f}x duration); predicted {pred}: {agree}"
                             + ("; other CVs skipped" if unstable else ""))
            dist.barrier()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
