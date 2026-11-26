"""Measure speculative control RPCs and checksummed mock KV on the serving SSH transport."""

import argparse
import hashlib
import json
import random
import socket
import subprocess
import sys
from time import perf_counter_ns

from mixed_serving import receive, send
from score import presets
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--peer", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.stdio:
        server()
    elif args.peer and args.samples > 0 and args.warmups >= 0:
        measure(args.peer, args.samples, args.warmups)
    else:
        parser.error("pass --stdio or --peer COMMAND and positive sample count")
