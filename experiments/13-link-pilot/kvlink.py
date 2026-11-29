"""Move KV-sized buffers between two hosts' memory over N TCP streams and time each one.

Experiment 13 (CARD.md). Standard library only, so it runs under the system
python3 on both hosts; run.sh feeds this file to the sending host over stdin.

    kvlink.py recv HOST PORT STREAMS --peer SENDER_IP
    kvlink.py send HOST PORT STREAMS [--warm N --lone N --idle N --replay N ...]

One transfer is one buffer cut into 1 MB chunks that the STREAMS connections
take from a shared queue, so the link carries one cache at a time as the
model's pipe does (DESIGN.md, D3) and a slow connection carries less instead of
holding the transfer up. The sender stamps `start_t` when it posts a transfer.
The receiver stamps the last byte of every chunk and returns, per connection,
the last stamp and the bytes carried, so `done_t - start_t` is what the model
calls `latency + bytes / bandwidth`. That needs the two clocks to agree:
run.sh checks them, and `ack_t - done_t`, which should be the one-way latency,
checks them again on every transfer.

Stages, in order (a count of zero skips one), one JSON row per transfer:
    warm    transfers of the largest size, to fault in buffers and open windows
    lone    each size in turn, the next posted `--gap` s after the last is delivered
    idle    the largest size after `--idle-gap` s of silence
    burst   the largest size back to back; the gap between deliveries is the rate
            the link sustains under load, which is below the rate of a lone transfer
    replay  once per `--rho`: the largest size at seeded Poisson arrivals, at that
            share of the sustained rate (of the rate fitted from `lone` if there
            was no burst). The gaps are scaled so that the arrival rate over the
            stage is exactly the nominal one. A transfer is posted at its arrival
            or when the one before has left the sender, whichever is later
    lone    again, to show whether the link changed during the run
"""

import argparse
import json
import os
import queue
import random
import socket
import struct
import threading
import time

BYTES_PER_TOKEN = 147456  # sim/link.py KV_BYTES_PER_TOKEN
SIZES = {"A": 576 * BYTES_PER_TOKEN, "B": 1728 * BYTES_PER_TOKEN, "C": 1984 * BYTES_PER_TOKEN}
CHUNK = 1 << 20
# Transfer id, its total bytes, this chunk's offset and bytes, then the id again as
# the chunk's first eight bytes. A chunk of zero bytes ends the stream.
HEAD = struct.Struct("!QQQQQ")
UNSENT = 1 << 17  # most bytes a stream may hold unsent, so that a slow one cannot hoard chunks
TCP_INFO_CWND, TCP_INFO_RETRANS = 80, 100  # offsets of tcpi_snd_cwnd, tcpi_total_retrans


def read_exact(sock, view):
    got = 0
    while got < len(view):
        n = sock.recv_into(view[got:], len(view) - got, socket.MSG_WAITALL)
        if n == 0:
            raise ConnectionError("peer closed mid-slice")
        got += n


def host_facts():
    def read(path):
        with open(path) as f:
            return f.read().split()

    return dict(
        host=socket.gethostname(),
        load=os.getloadavg()[0],
        tcp_rmem=read("/proc/sys/net/ipv4/tcp_rmem"),
        tcp_wmem=read("/proc/sys/net/ipv4/tcp_wmem"),
        congestion=read("/proc/sys/net/ipv4/tcp_congestion_control")[0],
        slow_start_after_idle=read("/proc/sys/net/ipv4/tcp_slow_start_after_idle")[0],
    )


# ---------------------------------------------------------------- receiver


def recv(args):
    n = args.streams
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.host, args.port))
    listener.listen(n)
    print("ready", flush=True)
    socks = [None] * n
    for _ in range(n):
        s, (peer, _) = listener.accept()
        if peer != args.peer:
            raise ConnectionError(f"unexpected sender {peer}")
        (i,) = struct.unpack("!I", s.recv(4, socket.MSG_WAITALL))
        socks[i] = s
    listener.close()

    dest = memoryview(bytearray(max(SIZES.values())))
    stamps = queue.Queue()

    def stream(i):
        head = memoryview(bytearray(HEAD.size))
        while True:
            read_exact(socks[i], head)
            tid, total, off, nbytes, mark = HEAD.unpack(head)
            if nbytes == 0:
                return stamps.put(None)
            read_exact(socks[i], dest[off + 8:off + nbytes])
            stamps.put((tid, total, i, time.time(), nbytes, mark == tid))

    for i in range(n):
        threading.Thread(target=stream, args=(i,), daemon=True).start()

    facts, seen, open_streams = host_facts(), {}, n
    chunks = bad = payload = 0
    while open_streams:
        item = stamps.get()
        if item is None:
            open_streams -= 1
            continue
        tid, total, i, t, nbytes, ok = item
        chunks, bad, payload = chunks + 1, bad + (not ok), payload + nbytes
        last, carried = seen.setdefault(tid, ([0.0] * n, [0] * n))
        last[i], carried[i] = t, carried[i] + nbytes
        if sum(carried) == total:
            # Stream 0 carries the stamps back; only this thread writes to it.
            socks[0].sendall(struct.pack(f"!Q{n}d{n}Q", tid, *last, *carried))
            del seen[tid]
    print(json.dumps(dict(stage="receiver", streams=n, chunks=chunks, bad_chunks=bad, payload_bytes=payload,
                          unfinished=len(seen), load_end=os.getloadavg()[0], **facts)), flush=True)


# ---------------------------------------------------------------- sender


class Sender:
    def __init__(self, args):
        self.n = n = args.streams
        self.socks = [socket.create_connection((args.host, args.port), 30) for _ in range(n)]
        for i, s in enumerate(self.socks):
            s.settimeout(None)
            s.setsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_NOTSENT_LOWAT", 25), UNSENT)
            s.sendall(struct.pack("!I", i))
        self.data = bytearray(os.urandom(max(SIZES[k] for k in args.sizes)))
        self.view = memoryview(self.data)
        self.jobs = queue.Queue()   # chunks of the transfer on the pipe; every stream takes from it
        self.left = queue.Queue()   # one token per chunk that has left the sender
        self.acks = {}              # transfer id -> (ack_t, last stamp per stream, bytes per stream)
        self.acked = threading.Condition()
        self.next_id = 1
        self.threads = [threading.Thread(target=self._stream, args=(i,), daemon=True) for i in range(n)]
        for t in self.threads + [threading.Thread(target=self._acks, daemon=True)]:
            t.start()

    def _stream(self, i):
        while True:
            tid, total, off, nbytes = self.jobs.get()
            self.socks[i].sendall(HEAD.pack(tid, total, off, nbytes, tid))
            if nbytes == 0:
                return
            self.socks[i].sendall(self.view[off + 8:off + nbytes])
            self.left.put(tid)

    def _acks(self):
        n = self.n
        ack = struct.Struct(f"!Q{n}d{n}Q")
        buf = memoryview(bytearray(ack.size))
        while True:
            read_exact(self.socks[0], buf)
            ack_t = time.time()
            tid, *rest = ack.unpack(buf)
            with self.acked:
                self.acks[tid] = (ack_t, rest[:n], rest[n:])
                self.acked.notify_all()

    def post(self, nbytes):
        """Send one buffer; return (id, start_t, sent_t). Delivery is reported separately."""
        tid = self.next_id
        self.next_id += 1
        cuts = [(off, min(CHUNK, nbytes - off)) for off in range(0, nbytes, CHUNK)]
        start_t = time.time()
        for off, size in cuts:
            self.jobs.put((tid, nbytes, off, size))
        for _ in cuts:
            self.left.get()
        return tid, start_t, time.time()

    def delivered(self, tid):
        with self.acked:
            self.acked.wait_for(lambda: tid in self.acks, timeout=600)
            return self.acks.pop(tid)

    def tcp(self):
        """Retransmitted segments so far and the congestion window, summed over the streams."""
        retrans = cwnd = 0
        for s in self.socks:
            info = s.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 128)
            cwnd += struct.unpack_from("I", info, TCP_INFO_CWND)[0]
            retrans += struct.unpack_from("I", info, TCP_INFO_RETRANS)[0]
        return dict(retrans=retrans, cwnd_segments=cwnd)

    def close(self):
        for _ in self.threads:
            self.jobs.put((0, 0, 0, 0))
        for t in self.threads:
            t.join()


def row(stage, size, nbytes, start_t, sent_t, ack, **extra):
    ack_t, last, carried = ack
    return dict(stage=stage, size=size, bytes=nbytes, start_t=start_t, sent_t=sent_t, done_t=max(last),
                ack_t=ack_t, stream_done=[round(t - start_t, 5) if t else None for t in last],
                stream_bytes=carried, **extra)


def emit(rows):
    for r in rows:
        print(json.dumps(r), flush=True)


def fit(rows):
    """Least squares of delivery time on bytes: seconds per byte and the intercept."""
    xs, ys = [r["bytes"] for r in rows], [r["done_t"] - r["start_t"] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my / mx, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, my - slope * mx


def send(args):
    link = Sender(args)
    big = max(args.sizes, key=SIZES.get)
    print(json.dumps(dict(stage="config", streams=args.streams, sizes=args.sizes, chunk=CHUNK, unsent=UNSENT,
                          rho=args.rho, seed=args.seed,
                          gap=args.gap, idle_gap=args.idle_gap, **host_facts())), flush=True)

    def lone(stage, names, gap):
        rows = []
        for name in names:
            time.sleep(gap)
            tid, start_t, sent_t = link.post(SIZES[name])
            rows.append(row(stage, name, SIZES[name], start_t, sent_t, link.delivered(tid), **link.tcp()))
        emit(rows)
        return rows

    lone("warm", [big] * args.warm, args.gap)
    first = lone("lone1", args.sizes * args.lone, args.gap)
    lone("idle", [big] * args.idle, args.idle_gap)

    per_byte, latency = fit(first)
    sustained = None
    if args.burst:
        posted = [link.post(SIZES[big]) + (link.tcp(),) for _ in range(args.burst)]
        rows = [row("burst", big, SIZES[big], start_t, sent_t, link.delivered(tid), **tcp)
                for tid, start_t, sent_t, tcp in posted]
        emit(rows)
        # The first transfer starts on an empty pipe, so its gap is left out.
        gaps = sorted(b["done_t"] - a["done_t"] for a, b in zip(rows[1:], rows[2:]))
        sustained = gaps[len(gaps) // 2] / SIZES[big]

    for rho in args.rho if args.replay else []:
        rate = rho / (SIZES[big] * (sustained or per_byte))   # rho = rate x bytes / bandwidth
        print(json.dumps(dict(stage="fit", gbps=8e-9 / per_byte, latency_ms=latency * 1e3, rho=rho, rate=rate,
                              gbps_sustained=sustained and 8e-9 / sustained)), flush=True)
        rng = random.Random(args.seed)
        gaps = [rng.expovariate(1.0) for _ in range(args.replay)]
        # A hundred gaps can run 16% fast by chance; from first arrival to last, hold the rate.
        scale = (args.replay - 1) / (rate * sum(gaps[1:]))
        t, posted = time.time() + 0.5, []
        for gap in gaps:
            t += gap * scale
            time.sleep(max(0.0, t - time.time()))
            tid, start_t, sent_t = link.post(SIZES[big])
            posted.append((tid, t, start_t, sent_t, link.tcp()))
        emit(row("replay", big, SIZES[big], start_t, sent_t, link.delivered(tid), arrival_t=arrival, rho=rho, **tcp)
             for tid, arrival, start_t, sent_t, tcp in posted)
        time.sleep(args.idle_gap)

    lone("lone2", args.sizes * args.lone, args.gap)
    link.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("role", choices=("recv", "send"))
    ap.add_argument("host", help="the receiver's address")
    ap.add_argument("port", type=int)
    ap.add_argument("streams", type=int)
    ap.add_argument("--peer", help="recv: the only address allowed to connect")
    ap.add_argument("--sizes", default="ABC", type=list, help="cache sizes to send, by workload letter")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--lone", type=int, default=5, help="transfers per size in each of the two lone passes")
    ap.add_argument("--idle", type=int, default=5)
    ap.add_argument("--replay", type=int, default=100)
    ap.add_argument("--gap", type=float, default=0.1)
    ap.add_argument("--idle-gap", type=float, default=3.0)
    ap.add_argument("--burst", type=int, default=0, help="back-to-back transfers that measure the sustained rate")
    ap.add_argument("--rho", type=float, nargs="+", default=[0.9], help="one replay per value")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    recv(args) if args.role == "recv" else send(args)
