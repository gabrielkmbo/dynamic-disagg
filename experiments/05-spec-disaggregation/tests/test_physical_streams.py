"""Exercise both endpoints with more than one request per persistent KV connection."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import io
import json
from pathlib import Path
import socket
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from physical_pd import Transport, open_channels  # noqa: E402


class PhysicalStreamTest(unittest.TestCase):
    def test_frozen_and_parallel(self):
        import numpy as np

        for widths in ((1, 1, 1), (6, 5, 5)):
            with self.subTest(widths=widths), ExitStack() as stack:
                send_channels, receivers, receipts = {}, {}, {}
                pool = stack.enter_context(ThreadPoolExecutor(1))
                for rank, width in enumerate(widths, 1):
                    with socket.socket() as probe:
                        probe.bind(("127.0.0.1", 0))
                        port = probe.getsockname()[1]
                    args = ("127.0.0.1", "127.0.0.1", width)
                    recv = pool.submit(open_channels, stack, port, True, *args)
                    send_channels[rank] = open_channels(stack, port, False, *args)
                    receipts[rank] = io.StringIO()
                    receivers[rank] = Transport({0: recv.result()}, None, receipts[rank], None, 3)
                sender = Transport(send_channels, None, None, None, 3)
                pending = []
                for rid in range(36):
                    rank = rid % 3 + 1
                    frame = np.full((36, 2, 8, 1, 128), rid, dtype=np.uint16)
                    _, future = receivers[rank].recv_kv_async(rid, 1, 0, None)
                    (work,) = sender.send_kv_async(frame, rid, rank)
                    pending.append((rid, work, future))
                for rid, work, future in pending:
                    work.future.result(timeout=10)
                    self.assertTrue((np.frombuffer(future.result(), np.uint16) == rid).all())
                for rank, width in enumerate(widths, 1):
                    rows = list(map(json.loads, receipts[rank].getvalue().splitlines()))
                    self.assertEqual(sorted(r["rid"] for r in rows), list(range(rank - 1, 36, 3)))
                    if width > 1:
                        self.assertEqual(len({r["peer_port"] for r in rows}), width)
                        self.assertTrue(all(r["lane"] == (r["rid"] // 3) % width for r in rows))
