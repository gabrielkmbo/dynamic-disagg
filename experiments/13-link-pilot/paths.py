"""Experiment 13, check 2: the round trip on 48 fresh TCP connections, one at a time.

    ssh TPU "python3 - serve 10.91.0.2" < paths.py &
    python3 paths.py probe 10.91.0.2

The server answers each 8-byte ping with its wall clock, so the two directions are
seen separately (the clocks must agree). It exits after 25 s.
"""
import collections
import socket
import struct
import sys
import threading
import time
if sys.argv[1] == "serve":
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((sys.argv[2], 34802)); s.listen(64)
    def h(c):
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while c.recv(8, socket.MSG_WAITALL): c.sendall(struct.pack("!d", time.time()))
    threading.Timer(25, lambda: __import__("os")._exit(0)).start()
    while True:
        c, _ = s.accept(); threading.Thread(target=h, args=(c,), daemon=True).start()
else:
    rows = []
    for i in range(48):
        c = socket.create_connection((sys.argv[2], 34802), 5); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        best = None
        for _ in range(6):
            a = time.time(); c.sendall(b"x" * 8); (m,) = struct.unpack("!d", c.recv(8, socket.MSG_WAITALL)); b = time.time()
            if best is None or b - a < best[0]: best = (b - a, m - a, b - m)
        rows.append(best); c.close()
    print("per connection, ms (round trip, there, back), sorted by round trip:")
    for r in sorted(rows): print("  %.2f  %.2f  %.2f" % tuple(1e3 * x for x in r))
    print("round trips rounded to 0.1 ms:", sorted(collections.Counter(round(1e3 * r[0], 1) for r in rows).items()))
