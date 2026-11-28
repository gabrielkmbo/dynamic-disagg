"""Time a warmed, host-memory TCP transfer over 127.0.0.1 on Linux."""
import argparse
import csv
import math
import multiprocessing
from pathlib import Path
import platform
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time

MIB = 1024**2
# One token ID, four token IDs, forty token IDs, then the three target KV sizes.
SIZES = (4, 16, 160, 81 * MIB, 243 * MIB, 279 * MIB)
STAMP = struct.Struct("!Q")
HEADER = ("node", "hostname", "transport", "status", "payload_bytes",
          "warmups", "samples", "median_us", "p95_us", "median_payload_GB_s",
          "mem_available_GiB", "interfaces", "rdma_probe")


def sample_count(size):
    return (100, 1000) if size <= 160 else (3, 20)


def receive_exact(sock, buf, size):
    remaining = size
    while remaining:
        count = sock.recv_into(buf, min(len(buf), remaining))
        if not count:
            raise EOFError("loopback peer disconnected")
        remaining -= count


def receive(listener):
    with listener, listener.accept()[0] as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buf = bytearray(MIB)
        for size in SIZES:
            for _ in range(sum(sample_count(size))):
                receive_exact(sock, buf, size)
                # Both processes use the same host monotonic clock.
                sock.sendall(STAMP.pack(time.monotonic_ns()))


def inventory():
    links = sorted(p.name for p in Path("/sys/class/net").glob("*"))
    mem = Path("/proc/meminfo").read_text().split("MemAvailable:", 1)[1].split()[0]
    ports = sorted(p.name for p in Path("/sys/class/infiniband").glob("*"))
    devices = sorted(p.name for p in Path("/dev/infiniband").glob("uverbs*"))
    probe = [f"sysfs={','.join(ports) or 'none'}", f"uverbs={','.join(devices) or 'none'}"]
    if shutil.which("rdma"):
        result = subprocess.run(["rdma", "link", "show"], capture_output=True, text=True)
        probe.append(f"rdma_links={result.stdout.strip() or ('none' if result.returncode == 0 else 'unknown')}")
    probe.append(f"ib_write_bw={shutil.which('ib_write_bw') or 'absent'}")
    return round(int(mem) / 1024**2, 1), " ".join(links), " ".join(probe), bool(ports and devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", required=True)
    args = parser.parse_args()
    mem, links, probe, verbs = inventory()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    host = platform.node()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        peer = multiprocessing.get_context("fork").Process(target=receive, args=(listener,))
        peer.start()
        try:
            with socket.create_connection(listener.getsockname()) as sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                for size in SIZES:
                    # Materialize the source pages once before warmup.
                    data = bytes([0xAB]) * size
                    warmups, count = sample_count(size)
                    durations = []
                    for i in range(warmups + count):
                        start = time.monotonic_ns()
                        sock.sendall(data)
                        ack = sock.recv(STAMP.size, socket.MSG_WAITALL)
                        if len(ack) != STAMP.size:
                            raise EOFError("incomplete receiver timestamp")
                        if i >= warmups:
                            durations.append((STAMP.unpack(ack)[0] - start) / 1000)
                    med = statistics.median(durations)
                    tail = sorted(durations)[math.ceil(.95 * count) - 1]
                    writer.writerow((args.node, host, "TCP-lo", "measured", size,
                                     warmups, count, f"{med:.3f}", f"{tail:.3f}",
                                     f"{size / (med * 1000):.6f}", mem, links, probe))
        finally:
            peer.join(timeout=3)
            if peer.is_alive():
                peer.terminate()
                peer.join()
        if peer.exitcode:
            raise RuntimeError(f"receiver exited with code {peer.exitcode}")
    status = "verbs-exposed-untested" if verbs else "no-verbs-device"
    writer.writerow((args.node, host, "RDMA", status, "", "", "", "", "", "", mem, links, probe))


if __name__ == "__main__":
    main()
