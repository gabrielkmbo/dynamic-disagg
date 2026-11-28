"""Serve Jan's TPU-prefill / A100-decode traces with actual BF16 KV over TCP.

Use one loopback port per rank pair, forwarded by SSH between the two VMs.
The frozen worker loops retain their normal arrival, scheduling and token clocks.

Run from this directory with the repository root on PYTHONPATH. Start the
controller on the A100 host. Each worker sees one chip and takes its logical
rank via --rank. Jan A uses prefill rank 0 and decode ranks 1,2,3; B and C
use prefill ranks 0,1 and decode ranks 2,3. Forward the controller port and
each port + 1 + 4 * prefill_rank + decode_rank from TPU loopback to GPU
loopback. Keep the tunnel open through the last request. For example, with
the frozen runtime environments already active on each host:

  python physical_pd.py controller C 34341 requests.jsonl
  CUDA_VISIBLE_DEVICES=0 python physical_pd.py decode C 34341 kv-2.jsonl --rank 2
  python physical_pd.py prefill C 34341 /dev/null --rank 0 --weights /path/to/Qwen3-8B

Start the other ranks with their own visible chips and receipt files.
For direct KV, pass --kv-host GPU_PRIVATE_IP --kv-source TPU_PRIVATE_IP to
all ranks and forward only the controller port. The decoder binds that GPU
interface and accepts the configured prefill peer.
"""

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from ipaddress import IPv4Address
import os
from pathlib import Path
import socket
import struct
from threading import Lock
import time

from scripts.jan_workload import apply_workload, workload_metadata
from scripts.run_experiment import load_trace, prepare_trace
from experiment_paths import RUNS

HEADER = struct.Struct("!III32s")
KV_BYTES_PER_TOKEN = 36 * 2 * 8 * 128 * 2


def read_into(sock, buf):
    view = memoryview(buf).cast("B")
    while view:
        size = sock.recv_into(view)
        if not size:
            raise EOFError("incomplete physical KV frame")
        view = view[size:]


class Work:
    def __init__(self, future):
        self.future = future

    def is_completed(self):
        if self.future.done():
            self.future.result()
            return True
        return False


class Channel:
    """A FIFO stream per sender/receiver pair, with at most one active frame."""

    def __init__(self, stack, port, receive, host, source, sock=None, lane=None, receipt_lock=None):
        self.address = (host, port)
        self.source = source
        self.sock = sock
        self.lane = lane
        self.receipt_lock = receipt_lock
        self.stack = stack
        self.listener = None
        if receive and sock is None:
            self.listener = stack.enter_context(socket.socket())
            self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.listener.bind(self.address)
            self.listener.listen(1)
            self.listener.settimeout(90)
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))

    def stream(self):
        if self.sock is None:
            if self.listener:
                conn, (peer, _) = self.listener.accept()
                if peer != self.source:
                    conn.close()
                    raise ConnectionError("unexpected KV source address")
            else:
                conn = socket.create_connection(self.address, timeout=90)
            self.sock = self.stack.enter_context(conn)
            self.sock.settimeout(180)
        return self.sock

    def send(self, payload, rid):
        import numpy as np

        bits = np.asarray(payload).view(np.uint16)
        assert bits.ndim == 5 and bits.shape[:3] == (36, 2, 8) and bits.shape[-1] == 128
        view = memoryview(np.ascontiguousarray(bits)).cast("B")
        sock = self.stream()
        sock.sendall(HEADER.pack(rid, bits.shape[-2], len(view), sha256(view).digest()))
        sock.sendall(view)
        ack = bytearray(4)
        read_into(sock, ack)
        if struct.unpack("!I", ack)[0] != rid:
            raise ValueError(f"wrong acknowledgement for {rid}")

    def receive(self, rid, seq, receipt):
        header = bytearray(HEADER.size)
        sock = self.stream()
        read_into(sock, header)
        actual, length, nbytes, digest = HEADER.unpack(header)
        if (actual, length, nbytes) != (rid, seq, KV_BYTES_PER_TOKEN * seq):
            raise ValueError(f"wrong physical KV header for {rid}: {(actual, length, nbytes)}")
        if self.lane is not None:
            start = time.monotonic_ns()
        buf = bytearray(nbytes)
        read_into(sock, buf)
        if sha256(buf).digest() != digest:
            raise ValueError(f"KV checksum mismatch for {rid}")
        row = dict(rid=rid, bytes=nbytes, sha256=digest.hex())
        if self.lane is None:
            receipt.write(json.dumps(row) + "\n")
        else:
            row.update(
                lane=self.lane,
                port=sock.getsockname()[1],
                peer_port=sock.getpeername()[1],
                payload_start_ns=start,
                verified_ns=time.monotonic_ns(),
            )
            with self.receipt_lock:
                receipt.write(json.dumps(row) + "\n")
        sock.sendall(struct.pack("!I", rid))
        return buf


def open_channels(stack, port, receive, host, source, count):
    if count == 1:
        return [Channel(stack, port, receive, host, source)]
    sockets = []
    if receive:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.settimeout(240)
            listener.bind((host, port))
            listener.listen(count)
            for lane in range(count):
                sock, (peer, _) = listener.accept()
                stack.enter_context(sock)
                sock.settimeout(180)
                if peer != source:
                    raise ConnectionError("unexpected KV source address")
                tag = bytearray(1)
                read_into(sock, tag)
                if tag[0] != lane:
                    raise ValueError("KV stream index mismatch")
                sockets.append(sock)
    else:
        deadline = time.monotonic() + 240
        for lane in range(count):
            while True:
                try:
                    sock = socket.create_connection((host, port), timeout=10)
                    break
                except ConnectionRefusedError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.25)
            stack.enter_context(sock)
            sock.settimeout(180)
            sock.sendall(bytes([lane]))
            sockets.append(sock)
    lock = Lock()
    return [Channel(stack, port, receive, host, source, sock, i, lock) for i, sock in enumerate(sockets)]


class Transport:
    def __init__(self, channels, device, receipt, engine, decode_ranks):
        self.channels, self.device, self.receipt, self.engine = channels, device, receipt, engine
        self.decode_ranks = decode_ranks

    def channel(self, rid, peer):
        lanes = self.channels[peer]
        # Jan A assigns successive request IDs round-robin to its three decoders.
        return lanes[(rid // self.decode_ranks) % len(lanes)]

    def pack_kv(self, cache, request_id, seq_len):
        return self.engine.pack_kv(cache, request_id, seq_len)

    def send_kv_async(self, payload, rid, dst):
        chan = self.channel(rid, dst)
        return [Work(chan.pool.submit(chan.send, payload, rid))]

    def recv_kv_async(self, rid, seq, src, device):
        chan = self.channel(rid, src)
        work = chan.pool.submit(chan.receive, rid, seq, self.receipt)
        return [Work(work)], work

    def finish_recv_kv(self, work, seq):
        import torch
        from transfer import finish_recv_kv

        bits = torch.frombuffer(work.result(), dtype=torch.bfloat16)
        return finish_recv_kv(bits.to(self.device), seq)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("controller", "prefill", "decode"))
    ap.add_argument("workload", choices=list("ABC"))
    ap.add_argument("port", type=int)
    ap.add_argument("output", type=Path)
    ap.add_argument("--rank", type=int)
    ap.add_argument("--n-requests", type=int)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--kv-host", type=IPv4Address, help="private decoder address for direct TCP")
    ap.add_argument("--kv-source", type=IPv4Address, help="private source address for direct TCP")
    ap.add_argument(
        "--kv-streams", type=int, choices=(16,), help="use 16 persistent sockets on A's three direct KV ports"
    )
    a = ap.parse_args()
    if bool(a.kv_host) != bool(a.kv_source) or any(
        ip.is_unspecified or not ip.is_private for ip in (a.kv_host, a.kv_source) if ip
    ):
        ap.error("direct KV requires two concrete private addresses")
    if a.kv_streams and (a.workload != "A" or not a.kv_host):
        ap.error("the 16-stream experiment uses workload A and direct TCP")
    a.trace = a.rate = a.ttft_slo = a.tpot_slo = a.seed = a.max_slots = None
    apply_workload(a)
    trace, _ = prepare_trace(load_trace(a.trace), a.n_requests, [a.rate])
    npf = 1 if a.workload == "A" else 2
    pf = list(range(npf))
    dec = list(range(npf, 4))
    os.environ.update(
        DISAGG_ENGINE="flash2", DISAGG_PREFILL_BATCH="1", DISAGG_MAX_SEQ="2048", DISAGG_CHUNK_SIZE="0"
    )
    if a.role == "controller":
        import system.controller as ctrl
        from constants import MODEL_REVISION

        ctrl.CONTROLLER_PORT = a.port
        config = dict(
            **workload_metadata(a.workload),
            prefill_ranks=pf,
            decode_ranks=dec,
            n_requests=len(trace),
            rate=a.rate,
            seed=a.seed,
            max_slots=a.max_slots,
            model_revision=MODEL_REVISION,
            transport="real BF16 KV over direct TCP" if a.kv_host else "real BF16 KV over SSH/TCP",
            trace_sha256=sha256(
                json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            ttft_slo_s=a.ttft_slo,
            tpot_slo_s=a.tpot_slo,
        )
        if a.kv_streams:
            config["kv_streams"] = a.kv_streams
        controller = ctrl.Controller(trace, a.rate, pf, dec, False, config, a.seed)
        summary = controller.run(str(a.output), a.ttft_slo, a.tpot_slo)
        if summary["n_completed"] != len(trace):
            raise RuntimeError(f"incomplete trace: {summary['n_completed']}/{len(trace)}")
        if a.n_requests == 2:
            with a.output.open() as stream:
                next(stream)
                actual = {r["rid"]: r["tokens"] for r in map(json.loads, stream)}

            with gzip.open(RUNS / "verification/ablations.jsonl.gz", "rt") as stream:
                refs = {
                    r["rid"]: r["token_ids"]
                    for r in map(json.loads, stream)
                    if r["slots"] == "TTTG"
                    and r["architecture"] == "direct"
                    and r["mode"] == "ar"
                    and r["workload"] == a.workload
                    and r["rid"] in actual
                }
            if refs != actual:
                raise ValueError("mixed smoke outputs differ from archived TPU-prefill/A100 greedy tokens")
        return
    from system.comms import ControlClient
    from system.worker import _warmup, run_decode_worker, run_prefill_worker
    import torch

    if a.role == "prefill":
        import jax
        from sim.tpu import TpuEngine, load_models

        if a.rank not in pf or not a.weights:
            ap.error("prefill requires prefill rank and weights")
        (device,) = jax.devices("tpu")
        (model,) = load_models(a.weights, [device])
        engine = TpuEngine(model, device, a.max_slots, 2048)
        engine.warmup("prefill", [trace[0]["prompt_len"]])
    else:
        from system.engine import Engine, Mode

        if a.rank not in dec:
            ap.error("invalid decode rank")
        device = torch.device("cuda:0")
        engine = Engine(Mode.DECODE_ONLY, device, a.max_slots)
        _warmup(engine, Mode.DECODE_ONLY)
    with ExitStack() as stack:
        receiving = a.role == "decode"
        channels = {}
        for peer in pf if receiving else dec:
            p, d = (peer, a.rank) if receiving else (a.rank, peer)
            count = 1
            if a.kv_streams:
                per_rank, extra = divmod(a.kv_streams, len(dec))
                count = per_rank + (dec.index(d) < extra)
            channels[peer] = open_channels(
                stack,
                a.port + 1 + p * 4 + d,
                receiving,
                str(a.kv_host or "127.0.0.1"),
                str(a.kv_source or "127.0.0.1"),
                count,
            )
        receipt = stack.enter_context(a.output.open("w", buffering=1)) if receiving else None
        transport = Transport(channels, device, receipt, engine, len(dec))
        client = ControlClient("127.0.0.1", a.port, a.rank)
        stack.callback(client.close)
        client.send({"type": "READY", "rank": a.rank, "role": a.role})
        run = run_decode_worker if receiving else run_prefill_worker
        run(a.rank, engine, client, transport)


if __name__ == "__main__":
    main()
