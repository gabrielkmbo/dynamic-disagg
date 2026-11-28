"""Send simultaneous checksummed Qwen KV frames over the frozen engine's private TCP ports."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import socket
import struct
import threading
from time import monotonic_ns

from zone_probe import read_into

HEADER = struct.Struct("!III32s")
ACK = struct.Struct("!I")
BYTES_PER_TOKEN = 147456
STREAMS = (1, 2, 3, 4, 8, 16)
# Active port offsets from the recorded round-robin (prefill, decode) rank pairs.
PORTS = {"A": (2, 3, 4), "B": (3, 8), "C": (3, 8)}
LENGTHS = {"A": 576, "B": 1728, "C": 1984}
# Request zero in each direct-{A,B,C}/kv-*.jsonl in zone-transport.zip.
DIGESTS = {
    "A": "02c988a3831f537d26b88a3d73a07337e325af34b68c3aa2c37b3db820495974",
    "B": "b481934e141298d126fa552778bead04b99cc9871aaee5f287df7ed1121eb462",
    "C": "9eab971e5f477efd2e3cb451d39919619b7e8bad445765a6fe974b4b8b908c78",
}


def export_frames(folder, weights):
    import jax
    import numpy as np
    from sim.tpu import TpuEngine, load_models
    from system.engine import make_prompt

    folder.mkdir(exist_ok=True, parents=True)
    (chip,) = jax.devices("tpu")
    (model,) = load_models(weights, [chip])
    engine = TpuEngine(model, chip, 64, 2048)
    for w, seq in LENGTHS.items():
        ((_, cache),) = engine.prefill_batch([make_prompt(seq, 1234)])
        bits = np.ascontiguousarray(np.asarray(engine.pack_kv(cache, 0, seq)).view(np.uint16))
        data = memoryview(bits).cast("B")
        if len(data) != seq * BYTES_PER_TOKEN or sha256(data).hexdigest() != DIGESTS[w]:
            raise ValueError(f"{w}: cache differs from the committed serving receipt")
        tmp = folder / f"{w}.partial"
        tmp.write_bytes(data)
        tmp.replace(folder / f"{w}.kv")
        print(w, len(data), DIGESTS[w], flush=True)


def ports(args):
    active = PORTS[args.workload]
    return [args.base_port + active[i % len(active)] for i in range(args.streams)]


def receive_stream(sock, w):
    seq = LENGTHS[w]
    digest = bytes.fromhex(DIGESTS[w])
    head = bytearray(HEADER.size)
    count = 0
    while True:
        read_into(sock, head)
        rid, length, size, expected = HEADER.unpack(head)
        if size == 0:
            return count
        if (length, size, expected) != (seq, seq * BYTES_PER_TOKEN, digest):
            raise ValueError("unexpected KV frame")
        buf = bytearray(size)
        read_into(sock, buf)
        if sha256(buf).digest() != digest:
            raise ValueError("bad payload checksum")
        sock.sendall(ACK.pack(rid))
        count += 1


def receive(args):
    with ExitStack() as stack:
        listeners = {}
        for port, count in Counter(ports(args)).items():
            listener = stack.enter_context(socket.socket())
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.settimeout(120)
            listener.bind((args.host, port))
            listener.listen(count)
            listeners[listener] = count
        print("ready", flush=True)
        sockets = []
        for listener, count in listeners.items():
            for _ in range(count):
                sock, (peer, _) = listener.accept()
                stack.enter_context(sock)
                if peer != args.peer:
                    raise ConnectionError(f"unexpected KV source {peer}")
                sock.settimeout(120)
                sockets.append(sock)
        with ThreadPoolExecutor(len(sockets)) as pool:
            checked = sum(pool.map(lambda s: receive_stream(s, args.workload), sockets))
    print(json.dumps({"verified_frames": checked, "sha256": DIGESTS[args.workload]}), flush=True)


def send(args):
    w = args.workload
    seq = LENGTHS[w]
    data = (args.folder / f"{w}.kv").read_bytes()
    if len(data) != seq * BYTES_PER_TOKEN or sha256(data).hexdigest() != DIGESTS[w]:
        raise ValueError("sender cache does not match the serving receipt")
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.create_connection((args.host, p), 120)) for p in ports(args)]
        pool = stack.enter_context(ThreadPoolExecutor(len(sockets)))
        for repeat in range(4):
            start = []
            barrier = threading.Barrier(
                len(sockets), action=lambda: start.append(monotonic_ns()), timeout=120
            )

            def transfer(i):
                sock = sockets[i]
                ack = bytearray(ACK.size)
                frames = []
                barrier.wait()
                while True:
                    rid = (repeat << 24) + (i << 16) + len(frames)
                    begin = monotonic_ns()
                    sock.sendall(HEADER.pack(rid, seq, len(data), sha256(data).digest()))
                    sock.sendall(data)
                    read_into(sock, ack)
                    end = monotonic_ns()
                    if ACK.unpack(ack)[0] != rid:
                        raise ValueError("acknowledgement does not match frame")
                    frames.append([begin - start[0], end - start[0]])
                    if repeat == 0 or end - start[0] >= args.seconds * 1e9:
                        return frames

            timings = list(pool.map(transfer, range(len(sockets))))
            print(
                json.dumps(
                    dict(
                        workload=w,
                        streams=len(sockets),
                        ports=ports(args),
                        repeat=repeat,
                        bytes=len(data),
                        sha256=DIGESTS[w],
                        seconds=args.seconds,
                        frames_ns=timings,
                    )
                ),
                flush=True,
            )
        for sock in sockets:
            sock.sendall(HEADER.pack(0, 0, 0, bytes(32)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    export = actions.add_parser("export")
    export.add_argument("folder", type=Path)
    export.add_argument("weights", type=Path)
    for action in ("send", "receive"):
        sub = actions.add_parser(action)
        sub.add_argument("workload", choices=LENGTHS)
        sub.add_argument("streams", type=int, choices=STREAMS)
        sub.add_argument("host")
        sub.add_argument("--base-port", type=int, default=34601)
        if action == "receive":
            sub.add_argument("--peer", required=True)
        else:
            sub.add_argument("--folder", required=True, type=Path)
            sub.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    if args.action == "export":
        export_frames(args.folder, args.weights)
    elif args.action == "receive":
        receive(args)
    else:
        send(args)
