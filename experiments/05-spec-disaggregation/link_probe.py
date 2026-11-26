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
from score import HERE, presets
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
    for r in records([HERE / "exact-native.jsonl.gz"]):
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
    args = parser.parse_args()
    if args.cpu_predictor and (args.peer or args.stdio):
        predictor_probe(args.peer)
    elif args.stdio:
        server()
    elif args.peer and args.samples > 0 and args.warmups >= 0:
        measure(args.peer, args.samples, args.warmups)
    else:
        parser.error("pass --stdio or --peer COMMAND and positive sample count")
