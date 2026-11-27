"""Measure warmed, checksummed KV-size frames over a direct or forwarded TCP stream."""

import argparse
from hashlib import sha256
import json
import os
import random
import socket
import struct
from time import perf_counter

HEADER = struct.Struct("!I32s")
SIZES = [m * 2**20 for m in (81, 243, 279)]


def read_into(sock, buf):
    dest = memoryview(buf)
    while dest:
        n = sock.recv_into(dest)
        if not n:
            raise EOFError("short KV frame")
        dest = dest[n:]


def receive(args):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.host, args.port))
        listener.listen(1)
        listener.settimeout(40)
        print("ready", flush=True)
        sock, (peer, _) = listener.accept()
        with sock:
            if peer != args.peer:
                raise ValueError("unexpected source address")
            sock.settimeout(40)
            head = bytearray(HEADER.size)
            for _ in schedule():
                read_into(sock, head)
                size, digest = HEADER.unpack(head)
                if size not in (1, *SIZES):
                    raise ValueError("unexpected payload length")
                data = bytearray(size)
                read_into(sock, data)
                if sha256(data).digest() != digest:
                    raise ValueError("KV checksum mismatch")
                sock.sendall(b"K")


def schedule():
    rng = random.Random(1234)
    for repeat in range(6):
        sizes = SIZES.copy()
        rng.shuffle(sizes)
        for size in [1] * 5 + sizes:
            yield repeat, size


def send(args):
    data = memoryview(os.urandom(max(SIZES)))
    with socket.create_connection((args.host, args.port), timeout=35) as sock:
        sock.settimeout(60)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for repeat, size in schedule():
            payload = data[:size]
            start = perf_counter()
            sock.sendall(HEADER.pack(size, sha256(payload).digest()))
            sock.sendall(payload)
            if sock.recv(1) != b"K":
                raise ValueError("missing checksum acknowledgement")
            print(json.dumps(dict(repeat=repeat, bytes=size, seconds=perf_counter() - start)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["send", "receive"])
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("--peer", default="127.0.0.1")
    args = parser.parse_args()
    (send if args.mode == "send" else receive)(args)
