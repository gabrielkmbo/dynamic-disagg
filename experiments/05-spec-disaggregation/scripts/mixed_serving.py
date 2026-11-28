"""Run a mixed four-chip physical_serving trace over one bidirectional SSH stdio pipe.

Start on either VM. The verifier's host always schedules the trace and writes --out.
Pass the peer's full command after --peer, ending its arguments with --stdio.
Both invocations must specify the same --slots and --layout and their local model paths.
"""

import argparse
import asyncio
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
from time import perf_counter_ns

from experiment_paths import RUNS
from bulk_order import frame_order
from light_predictor import add_options, build, configure
from physical_serving import (
    TPUWorker,
    controls_for_hardware,
    load_placement_controls,
    trace,
    warm,
)
from score import presets
from spec_replay import TARGET_KV, DRAFT_KV

TARGET = "b968826d9c46dd6066d109eabc6255188de91218"
DRAFT = "c1899de289a04d12100db370d81485cdf75e47ca"
METHODS = frozenset(("start", "verify", "propose", "forecast", "resolve", "evict"))
TIMED_METHODS = METHODS | {"resolve-and-call"}
CASES = presets()
CAPACITIES = {w: 128 * ((p["isl"] + p["osl"] + 127) // 128) for w, p in CASES.items()}
MAX_CAPACITY = max(CAPACITIES.values())
MAX_BYTES = max(TARGET_KV, DRAFT_KV) * MAX_CAPACITY


def send(out, header, data=b"", recorded=None):
    header = {
        **header,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest() if data else "",
    }
    h = json.dumps(header, separators=(",", ":")).encode()
    out.write(struct.pack("!I", len(h)))
    if recorded is not None:
        recorded(header)
    out.write(h)
    if data:
        out.write(data)
    out.flush()


def receive(src):
    size = src.read(4)
    if not size:
        raise EOFError("peer closed role transport")
    if len(size) != 4 or not 0 < (n := struct.unpack("!I", size)[0]) <= 1_000_000:
        raise ValueError("invalid role frame")
    header = json.loads(src.read(n))
    size = header["size"]
    if type(size) is not int or not 0 <= size <= MAX_BYTES:
        raise ValueError("invalid KV payload length")
    data = src.read(size)
    if (
        len(data) != size
        or (hashlib.sha256(data).hexdigest() if data else "") != header["sha256"]
    ):
        raise ValueError("incorrect KV payload length or checksum")
    return header, data


class Peer:
    """One receive thread routes out-of-order replies to per-call futures."""

    def __init__(self, src, out, profile=False):
        self.bulk = None
        self.timings = defaultdict(list) if profile else None
        self.out, self.lock = out, threading.Lock()
        self.pending, self.error, self.sequence = {}, None, itertools.count()
        self.reader = threading.Thread(target=self.read, args=(src,), daemon=True)
        self.reader.start()

    def read(self, src):
        try:
            while True:
                msg, data = receive(src)
                if self.bulk is not None:
                    self.bulk.reply(msg)
                with self.lock:
                    future = self.pending.pop(msg["id"])
                if "error" in msg:
                    future.set_exception(RuntimeError(msg["error"]))
                else:
                    future.set_result((msg.get("value"), data, msg.get("worker_ns")))
                if msg.get("closed"):
                    return
        except Exception as exc:
            with self.lock:
                self.error = exc
                for f in self.pending.values():
                    f.set_exception(exc)
                self.pending.clear()

    def call(self, op, *args, data=b""):
        measure = self.timings is not None and op in TIMED_METHODS and args[1] >= 0
        if measure:
            started = perf_counter_ns()
        recorded = self.bulk.before(op, args) if self.bulk is not None else None
        with self.lock:
            if self.error:
                raise self.error
            i = next(self.sequence)
            future = self.pending[i] = Future()
            try:
                header = dict(id=i, op=op, args=args)
                if measure:
                    header["time_worker"] = True
                send(self.out, header, data, recorded)
            except Exception:
                self.pending.pop(i)
                raise
        value, payload, worker_ns = future.result()
        if measure:
            if worker_ns is None:
                raise RuntimeError("remote role did not return its synchronized duration")
            end = perf_counter_ns()
            self.timings[args[1]].append(
                dict(slot=args[0], op=op, started_ns=started, elapsed_ms=(end - started) / 1e6,
                     worker_ms=worker_ns / 1e6)
            )
        return value, payload

    def close(self):
        self.call("close")
        self.reader.join()


class TPUWireWorker(TPUWorker):
    def start(self, rid, prompt, capacity):
        first = super().start(rid, prompt, capacity)
        self.request(rid).first = first
        return first

    def export_kv(self, rid, isl):
        from native_tpu import frozen
        import numpy as np

        ctx = self.request(rid)
        wire = np.asarray(frozen.pack(ctx.cache, 0, isl))
        return (
            ctx.first,
            list(wire.shape),
            wire.view(np.uint16).astype("<u2", copy=False).tobytes(),
        )

    def import_kv(self, rid, first, shape, data, capacity):
        ctx = self.request(rid)
        ctx.admit(data, shape, capacity)
        ctx.first = first


def model_kind(layout, i):
    return "target" if layout == "pd-1p3d" or i in (0, 3) or (layout == "direct" and i == 1) else "draft"


class Node:
    def __init__(self, hw, slots, layout, workers, copy_kv):
        self.hw, self.slots, self.layout = hw, slots, layout
        self.launcher = None
        self.workers, self.copy_kv = workers, copy_kv
        if set(workers) != {i for i, s in enumerate(slots) if s == hw}:
            raise ValueError("worker placement differs from the four-slot assignment")
        self.revisions = {i: w.runner.revision for i, w in workers.items()}
        for i, rev in self.revisions.items():
            if rev != (TARGET if model_kind(layout, i) == "target" else DRAFT):
                raise ValueError(f"unexpected checkpoint revision for slot {i}")

    def manifest(self):
        return dict(
            protocol=1,
            launcher=self.launcher,
            hw=self.hw,
            slots=self.slots,
            layout=self.layout,
            devices={
                str(i): dict(
                    revision=self.revisions[i],
                    device=str(
                        getattr(w.runner, "chip", getattr(w.runner, "device", ""))
                    ),
                )
                for i, w in self.workers.items()
            },
        )

    def edge(self, src, dst, isl, cap):
        edges = ((0, 3), (1, 3)) if self.layout == "direct" else ((0, 3), (1, 2))
        if (src, dst) not in edges or not 0 < isl < cap <= MAX_CAPACITY:
            raise ValueError("invalid prefill handoff or capacity")
        return [36 if dst == 3 else 28, 2, 8, isl, 128]

    def dispatch(self, op, args, data=b""):
        if data and op != "import":
            raise ValueError("unexpected body on role operation")
        if op == "light-init":
            device, chip, cap, depth = args
            if (
                device not in ("cpu", "gpu" if self.hw == "G" else "tpu")
                or not 0 <= chip < 4
                or not 1 <= depth < cap <= MAX_CAPACITY
            ):
                raise ValueError("invalid physical predictor placement or shape")
            self.light = build(device, chip, cap, depth)
            return self.light.info, b""
        if op == "light-query":
            return self.light(*args), b""
        if op in METHODS:
            i, *rest = args
            return getattr(self.workers[i], op)(*rest), b""
        if op == "resolve-and-call":
            i, rid, hit, method, *rest = args
            if (
                i != 2
                or type(hit) is not bool
                or method not in ("propose", "forecast", "evict")
            ):
                raise ValueError("invalid coalesced drafter operation")
            worker = self.workers[i]
            worker.resolve(rid, hit)
            return getattr(worker, method)(rid, *rest), b""
        if op not in ("copy", "export", "import"):
            raise ValueError(f"unknown role operation {op}")
        src, dst, rid, isl, cap, *meta = args
        shape = self.edge(src, dst, isl, cap)
        size = (TARGET_KV if dst == 3 else DRAFT_KV) * isl
        if op == "copy":
            n = self.copy_kv(
                self.workers[src].request(rid),
                self.workers[dst].admission(rid),
                isl,
                cap,
            )
            if n != size:
                raise ValueError("incomplete local KV handoff")
            return n, b""
        if self.slots[src] == self.slots[dst]:
            raise ValueError("same-host KV must stay on device")
        if op == "export":
            first, got, payload = self.workers[src].export_kv(rid, isl)
            if list(got) != shape or len(payload) != size:
                raise ValueError("incomplete exported BF16 KV")
            return [first, shape, self.revisions[src]], payload
        first, got, revision = meta
        if (
            got != shape
            or len(data) != size
            or self.revisions[dst] != revision
            or not 0 <= first < 151936
        ):
            raise ValueError("incompatible incoming KV metadata")
        self.workers[dst].import_kv(rid, first, shape, data, cap)
        return size, b""


def service(node, src, out):
    writer = threading.Lock()

    def run(msg, data):
        try:
            if msg.get("time_worker"):
                start = perf_counter_ns()
            value, body = node.dispatch(msg["op"], msg["args"], data)
            reply = dict(id=msg["id"], value=value)
            if msg.get("time_worker"):
                reply["worker_ns"] = perf_counter_ns() - start
        except Exception as exc:
            reply, body = dict(id=msg["id"], error=f"{type(exc).__name__}: {exc}"), b""
        with writer:
            send(out, reply, body)

    with ThreadPoolExecutor(max_workers=len(node.workers) + 1) as pool:
        while True:
            msg, data = receive(src)
            if msg["op"] == "close":
                break
            pool.submit(run, msg, data)
    send(out, dict(id=msg["id"], closed=True))


class RemoteRole:
    def __init__(self, peer, i):
        self.peer, self.i = peer, i

    def __getattr__(self, name):
        if name not in METHODS:
            raise AttributeError(name)
        return lambda *args: self.peer.call(name, self.i, *args)[0]


class MeasuredDrafter(RemoteRole):
    """Carry a completed forecast's decision on the next actual call for that request."""

    def __init__(self, peer, policy):
        super().__init__(peer, 2)
        self.policy = policy
        self.pending = {}
        self.calls = defaultdict(Counter)

    def __getattr__(self, name):
        if name not in METHODS:
            raise AttributeError(name)
        return lambda rid, *args: self.invoke(name, rid, args)

    def invoke(self, name, rid, args):
        if rid < 0:  # Keep warmup identical in both arms.
            return self.peer.call(name, self.i, rid, *args)[0]
        if self.policy == "coalesced" and name == "resolve":
            if rid in self.pending:
                raise RuntimeError("unconsumed drafter decision")
            self.pending[rid] = args[0]
            return
        label = name
        if rid in self.pending:
            hit = self.pending.pop(rid)
            label, name, args = (
                "resolve+" + name,
                "resolve-and-call",
                (hit, name, *args),
            )
        self.calls[rid][label] += 1
        return self.peer.call(name, self.i, rid, *args)[0]

    def metrics(self, rid):
        if rid in self.pending:
            raise RuntimeError("drafter decision outstanding after eviction")
        calls = self.calls.pop(rid)
        return dict(
            drafter_rpc_policy=self.policy,
            drafter_rpc_count=sum(calls.values()),
            drafter_rpc_by_method=dict(calls),
        )


def handshake(node, src, out):
    # Each endpoint sends its greeting first; differing placements fail before
    # choosing coordinator/service, including when both hosts expect to serve.
    send(out, node.manifest())
    hello, body = receive(src)
    expected = {
        str(i): (TARGET if model_kind(node.layout, i) == "target" else DRAFT)
        for i in range(4)
        if i not in node.workers
    }
    if (
        body
        or hello["protocol"] != 1
        or {hello["hw"], node.hw} != {"G", "T"}
        or (hello["slots"], hello["layout"]) != (node.slots, node.layout)
        or {i: v["revision"] for i, v in hello["devices"].items()} != expected
    ):
        raise ValueError("peer does not match declared layout, hardware or revisions")
    return hello


class MixedFabric:
    def __init__(self, node, peer, hello):
        if node.slots[-1] != node.hw:
            raise ValueError("mixed scheduler must run on the verifier host")
        self.node, self.peer = node, peer
        self.run_metadata = dict(
            cross_host_transport=f"{node.launcher or hello.get('launcher') or 'pipe'}-stdio-sha256",
            coordinator_hardware=node.hw,
            role_devices=[node.manifest(), hello],
            draft_revision=DRAFT,
        )
        self.roles = [
            node.workers[i] if i in node.workers else RemoteRole(peer, i)
            for i in range(4)
        ]

    def bulk_route(self, src, dst):
        return self.node.slots[src], self.node.slots[dst]

    def handoff(self, source, dest, rid, isl, cap):
        src, dst = self.roles.index(source), self.roles.index(dest)
        args = (src, dst, rid, isl, cap)

        def call(i, method, *extra, data=b""):
            if i in self.node.workers:
                return self.node.dispatch(method, [*args, *extra], data)
            return self.peer.call(method, *args, *extra, data=data)

        if self.node.slots[src] == self.node.slots[dst]:
            return call(src, "copy")[0]
        meta, body = call(src, "export")
        return call(dst, "import", *meta, data=body)[0]


def build_node(args, hw, cap):
    if hw == "G":
        import torch
        from exact_gpu import Draft
        from four_chip import gpu_handoff as copy_kv
        from frozen_gpu import FrozenGPU
        from physical_serving import GPUWorker as wrap

        chips = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
        factories = {
            "target": partial(FrozenGPU, capacity=cap),
            "draft": partial(Draft, capacity=cap),
        }
    else:
        import jax
        from four_chip import tpu_handoff as copy_kv
        from native_tpu import Runner

        wrap = TPUWireWorker
        chips = jax.local_devices(backend="tpu")
        factories = {"target": Runner, "draft": Runner}
    assigned = {}
    for i, s in enumerate(args.slots):
        if s == hw:
            kind = model_kind(args.layout, i)
            assigned[i] = wrap(factories[kind](getattr(args, kind), chips[i]))
    return Node(hw, args.slots, args.layout, assigned, copy_kv)


@contextmanager
def streams(args):
    if args.stdio:
        # Model load/compile may print. Reserve the original stdout exclusively
        # for frames and redirect all native/third-party logs to stderr.
        with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as out:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            yield sys.stdin.buffer, out
    else:
        proc = subprocess.Popen(
            args.peer, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        try:
            yield proc.stdout, proc.stdin
        finally:
            proc.stdin.close()
            proc.stdout.close()
            if proc.wait():
                raise RuntimeError("remote role process failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hardware", required=True, choices=["a100", "v6e"])
    ap.add_argument("--slots", required=True)
    ap.add_argument(
        "--layout", choices=["direct", "split-draft", "paired"], required=True
    )
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--draft", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="required on the verifier host")
    ap.add_argument(
        "--references",
        type=Path,
        default=RUNS / "token-audits/exact-native.jsonl.gz",
    )
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument(
        "--bulk-order",
        nargs="+",
        choices=("export", "import"),
        help="replay each framed KV order on the same warmed opposite-flow split placement",
    )
    ap.add_argument(
        "--drafter-rpc",
        choices=("separate", "coalesced"),
        help="measure SSD drafter RPCs; coalesced applies resolve inside the next call",
    )
    ap.add_argument("--workloads", nargs="+", choices=list("ABC"), default=list("CBA"))
    ap.add_argument(
        "--modes", nargs="+", choices=["ar", "sd", "ssd"], default=["sd", "ssd"]
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--stdio", action="store_true")
    group.add_argument(
        "--peer",
        nargs=argparse.REMAINDER,
        help="peer command including SSH and remote runner arguments",
    )
    add_options(ap)
    args = ap.parse_args()
    if (
        len(args.slots) != 4
        or set(args.slots) != {"G", "T"}
        or not 1 <= args.requests <= 10
    ):
        ap.error("specify a mixed four-chip placement and 1–10 requests")
    hw = "G" if args.hardware == "a100" else "T"
    if args.bulk_order and (
        args.layout != "split-draft"
        or args.slots not in ("GTGT", "TGTG")
        or "ar" in args.modes
    ):
        ap.error("--bulk-order requires opposite split KV flows and speculative decode")
    if args.layout == "paired" and (args.slots[0] != args.slots[3] or args.drafter_rpc):
        ap.error(
            "paired serving requires both target workers on the verifier host and the default RPC policy"
        )
    if args.drafter_rpc and (args.slots[2] == args.slots[3] or args.modes != ["ssd"]):
        ap.error("--drafter-rpc requires a remote neural drafter and --modes ssd")
    coordinator = hw == args.slots[-1]
    if coordinator and args.out is None:
        ap.error("the verifier host requires --out")
    if not args.stdio and not args.peer:
        ap.error("missing peer command")
    with streams(args) as (src, out):
        node = build_node(args, hw, MAX_CAPACITY)
        node.launcher = None if args.stdio else Path(args.peer[0]).name
        hello = handshake(node, src, out)
        if not coordinator:
            return service(node, src, out)
        peer = Peer(src, out, args.profile_rounds)
        try:
            fabric = MixedFabric(node, peer, hello)
            if args.drafter_rpc:
                drafter = MeasuredDrafter(peer, args.drafter_rpc)
                fabric.roles[2] = drafter
                fabric.drafter_metrics = drafter.metrics
            print(json.dumps(fabric.run_metadata), file=sys.stderr, flush=True)
            controls = controls_for_hardware(args.references, args.hardware)
            fabric.placement_controls = load_placement_controls(args.placement_ar)
            fabric.require_placement = bool(args.placement_ar)
            local_hw = "gpu" if hw == "G" else "tpu"
            with (
                configure(fabric, args, MAX_CAPACITY, local_hw, peer),
                args.out.open("x", buffering=1) as results,
            ):
                for w in args.workloads:
                    refs = [controls[w, i] for i in range(args.requests)]
                    if any(
                        r["target_revision"] != TARGET
                        or len(r["prompt_ids"]) != CASES[w]["isl"]
                        or len(r["token_ids"]) != CASES[w]["osl"]
                        for r in refs
                    ):
                        raise ValueError(
                            "frozen controls differ from selected workload or checkpoint"
                        )
                    warm(
                        fabric,
                        fabric.roles,
                        args.layout,
                        refs[0]["prompt_ids"],
                        CAPACITIES[w],
                    )
                    for mode in args.modes:
                        for rep, order in enumerate(args.bulk_order or (None,)):
                            with frame_order(fabric, order, rep, len(refs)):
                                asyncio.run(
                                    trace(
                                        fabric,
                                        fabric.roles,
                                        args.layout,
                                        mode,
                                        args.slots,
                                        refs,
                                        CASES[w],
                                        CAPACITIES[w],
                                        results,
                                    )
                                )
        finally:
            peer.close()


if __name__ == "__main__":
    main()
