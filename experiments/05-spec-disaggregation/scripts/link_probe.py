"""Measure speculative control RPCs and checksummed mock KV on the serving SSH transport."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import socket
import subprocess
import sys
from threading import Barrier, Event, local
from time import perf_counter_ns

from experiment_paths import RUNS
from mixed_serving import Peer, receive, send, service
from score import presets
from ssd import jan_prompt, predict_outcome, records
from spec_replay import DRAFT_KV, TARGET_KV

# These use the serving RPC signature and representative token IDs; no model runs.
CONTROL = {
    "propose": ([2, 0, 15103, 1050, 4, None], [12, 124, 6437, 198]),
    "forecast": ([2, 0, 1050, 4, 220, 1053, 4, None], [220, 1043, 220, 16]),
    "resolve": ([2, 0, True], None),
}


def payload(size):
    block = random.Random(size).randbytes(65536)
    return (block * ((size + len(block) - 1) // len(block)))[:size]


def server():
    src, out = sys.stdin.buffer, sys.stdout.buffer
    expected, cached, checksum = 0, b"", ""
    while True:
        msg, data = receive(src)
        op = msg["op"]
        result, body = None, b""
        if op == "close":
            return
        if op == "prepare":
            expected = msg["bytes"]
            cached = payload(expected)
            checksum = hashlib.sha256(cached).hexdigest()
            result = [socket.gethostname(), checksum]
        elif op in CONTROL:
            args, result = CONTROL[op]
            if msg["args"] != args:
                raise ValueError("unexpected speculative control")
        elif op == "import":
            if len(data) != expected or msg["sha256"] != checksum:
                raise ValueError("unexpected synthetic cache")
            result = expected
        elif op == "export":
            body = cached
        else:
            raise ValueError(op)
        send(out, dict(id=msg["id"], value=result), body)


def measure(peer, samples, warmups):
    with subprocess.Popen(peer, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:

        def call(op, data=b"", **kwargs):
            send(proc.stdin, dict(id=0, op=op, **kwargs), data)
            return receive(proc.stdout)

        def run(op, category, data=b"", **kwargs):
            times = []
            for i in range(warmups + samples):
                start = perf_counter_ns()
                resp, received = call(op, data, **kwargs)
                elapsed = (perf_counter_ns() - start) / 1e6
                if op == "export":
                    if len(received) != size or resp["sha256"] != checksum:
                        raise ValueError("unexpected response KV")
                elif resp["value"] != (size if op == "import" else CONTROL[op][1]):
                    raise ValueError("unexpected peer acknowledgement")
                if i >= warmups:
                    times.append(elapsed)
            print(
                json.dumps(
                    dict(
                        host=socket.gethostname(),
                        peer=remote,
                        op=op,
                        case=category,
                        body_bytes=size,
                        rtt_ms=times,
                    )
                ),
                flush=True,
            )

        cases = [("controls", 0), ("fit-small", 1 << 20), ("fit-large", 32 << 20)]
        for w, p in presets().items():
            cases.extend(
                [
                    (w + "-target", p["isl"] * TARGET_KV),
                    (w + "-draft", p["isl"] * DRAFT_KV),
                ]
            )
        for case, size in cases:
            blob = payload(size)
            checksum = hashlib.sha256(blob).hexdigest()
            remote, actual = call("prepare", bytes=size)[0]["value"]
            if actual != checksum:
                raise ValueError("endpoints generated different reference caches")
            if not size:
                for op, (args, _) in CONTROL.items():
                    run(op, case, args=args)
            else:
                run("import", case, blob)
                run("export", case)
        send(proc.stdin, dict(id=0, op="close"))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("benchmark peer failed")


class DuplexPeer:
    """CPU substitute for a pair of device workers behind the normal role stream."""

    workers = range(2)

    def dispatch(self, op, args, data=b""):
        if op == "prepare":
            src, dst = args
            self.incoming = payload(src)
            self.outgoing = payload(dst)
            return True, b""
        if op == "import" and data == self.incoming:
            return len(data), b""
        if op == "export":
            return len(self.outgoing), self.outgoing
        raise ValueError("unexpected synthetic KV or operation")


class FrameOrder:
    """Observe the first writer while Peer holds its normal frame lock."""

    def __init__(self, stream):
        self.stream = stream
        self.started = Event()
        self.worker = local()
        self.first = None

    def write(self, data):
        if self.first is None and getattr(self.worker, "op", None):
            self.first = self.worker.op
            self.started.set()
        return self.stream.write(data)

    def flush(self):
        return self.stream.flush()


def duplex(peer_command, samples, warmups, order="race", workloads="ABC"):
    if not peer_command:
        service(DuplexPeer(), sys.stdin.buffer, sys.stdout.buffer)
        return
    with subprocess.Popen(
        peer_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        stream = FrameOrder(proc.stdin)
        peer = Peer(proc.stdout, stream)
        try:
            for w in workloads:
                p = presets()[w]
                for outbound_role in ("target", "draft"):
                    sizes = (p["isl"] * TARGET_KV, p["isl"] * DRAFT_KV)
                    size_out, size_in = (
                        sizes if outbound_role == "target" else sizes[::-1]
                    )
                    blob, expected = (
                        payload(size_out),
                        hashlib.sha256(payload(size_in)).digest(),
                    )
                    peer.call("prepare", size_out, size_in)
                    for i in range(warmups + samples):
                        gate = Barrier(3)
                        stream.first = None
                        stream.started.clear()

                        def xfer(op):
                            stream.worker.op = op
                            gate.wait()
                            start = perf_counter_ns()
                            if order not in ("race", op) and not stream.started.wait(
                                30
                            ):
                                raise TimeoutError("first KV frame was never admitted")
                            n, body = peer.call(
                                op, data=blob if op == "import" else b""
                            )
                            end = perf_counter_ns()
                            if op == "import":
                                if n != size_out:
                                    raise ValueError("incomplete import")
                            elif (
                                n != size_in
                                or hashlib.sha256(body).digest() != expected
                            ):
                                raise ValueError("incomplete export")
                            return start, end

                        with ThreadPoolExecutor(2) as pool:
                            push, pull = [
                                pool.submit(xfer, mode) for mode in ("import", "export")
                            ]
                            gate.wait()
                            a, b = push.result(), pull.result()
                        if i >= warmups:
                            print(
                                json.dumps(
                                    dict(
                                        workload=w,
                                        gpu_to_tpu_role=outbound_role,
                                        order=order,
                                        first_frame=stream.first,
                                        gpu_to_tpu_bytes=size_out,
                                        tpu_to_gpu_bytes=size_in,
                                        export_tpu_ms=(b[1] - b[0]) / 1e6,
                                        import_tpu_ms=(a[1] - a[0]) / 1e6,
                                        both_ms=(max(a[1], b[1]) - min(a[0], b[0]))
                                        / 1e6,
                                    )
                                ),
                                flush=True,
                            )
        finally:
            peer.close()
        if proc.wait():
            raise RuntimeError("duplex peer failed")


def cpu_responder(src, out):
    while True:
        msg, _ = receive(src)
        if msg["op"] == "end":
            return
        if msg["op"] != "light-query":
            raise ValueError("unexpected predictor operation")
        started = perf_counter_ns()
        prediction, count = predict_outcome(*msg["args"])
        elapsed = (perf_counter_ns() - started) / 1e6
        send(out, dict(id=msg["id"], value=[prediction, count], compute_ms=elapsed))


def cpu_queries(src, out, hw):
    """Sample early, middle and late eligible rounds from each independent SD control."""
    samples, seen = [], set()
    for r in records([RUNS / "token-audits/exact-native.jsonl.gz"]):
        if (
            r.get("mode") != "sd"
            or r.get("target_device") != hw
            or r.get("draft_device") != hw
        ):
            continue
        key = r["workload"], r["rid"]
        if key in seen:
            continue
        seen.add(key)
        prompt = jan_prompt(r["isl"], r["seed"])
        pos, eligible = 1, []
        for j, q in enumerate(r["rounds"]):
            if r["osl"] - pos > 10 and len(q["proposed_token_ids"]) == 4:
                eligible.append((j, pos, q))
            pos += q["emitted"]
        for j, pos, q in (eligible[0], eligible[len(eligible) // 2], eligible[-1]):
            history, proposal = prompt + r["token_ids"][:pos], q["proposed_token_ids"]
            start = perf_counter_ns()
            pred, calls = predict_outcome(history, proposal)
            local_ms = (perf_counter_ns() - start) / 1e6
            start = perf_counter_ns()
            send(out, dict(id=j, op="light-query", args=[history, proposal]))
            reply, _ = receive(src)
            rtt = (perf_counter_ns() - start) / 1e6
            if reply["id"] != j or reply["value"] != [
                list(pred) if pred else None,
                calls,
            ]:
                raise ValueError("remote CPU predictor disagrees with local CPU")
            truth = (q["accepted"], r["token_ids"][pos + q["accepted"]])
            samples.append(
                dict(
                    origin=hw,
                    workload=r["workload"],
                    rid=r["rid"],
                    round=j,
                    prefix_tokens=len(history),
                    lookup_calls=calls,
                    ready=pred is not None,
                    correct_forecast=pred == truth if pred is not None else None,
                    local_ms=local_ms,
                    remote_compute_ms=reply["compute_ms"],
                    remote_rtt_ms=rtt,
                    isolated_verify_ms=q["verify_ms"],
                )
            )
    if len(seen) != 30:
        raise ValueError("incomplete source corpus")
    send(out, dict(op="end"))
    return samples


def predictor_probe(peer):
    """Reverse the two roles on the same physical connection, independent of SSH direction."""
    if not peer:
        src, out = sys.stdin.buffer, sys.stdout.buffer
        cpu_responder(src, out)
        send(out, dict(samples=cpu_queries(src, out, "v6e")))
        return
    with subprocess.Popen(peer, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        rows = cpu_queries(proc.stdout, proc.stdin, "a100")
        cpu_responder(proc.stdout, proc.stdin)
        remote, _ = receive(proc.stdout)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("predictor peer failed")
    for row in [*rows, *remote["samples"]]:
        print(json.dumps(row, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--peer", nargs=argparse.REMAINDER)
    parser.add_argument("--cpu-predictor", action="store_true")
    parser.add_argument(
        "--duplex",
        action="store_true",
        help="time concurrent full-size target and draft KV in opposite directions",
    )
    parser.add_argument(
        "--first-frame", choices=("race", "import", "export"), default="race"
    )
    parser.add_argument(
        "--workloads", choices=tuple("ABC"), nargs="+", default=list("ABC")
    )
    args = parser.parse_args()
    if args.duplex and (args.peer or args.stdio):
        duplex(args.peer, args.samples, args.warmups, args.first_frame, args.workloads)
    elif args.cpu_predictor and (args.peer or args.stdio):
        predictor_probe(args.peer)
    elif args.stdio:
        server()
    elif args.peer and args.samples > 0 and args.warmups >= 0:
        measure(args.peer, args.samples, args.warmups)
    else:
        parser.error("pass --stdio or --peer COMMAND and positive sample count")
