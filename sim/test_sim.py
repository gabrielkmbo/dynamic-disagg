"""Simulator logic that needs neither a GPU nor a model.

    python -m unittest sim.test_sim
"""

import tempfile
import unittest
from queue import Queue
from unittest.mock import patch

from sim.client import GpuKv, SimClient
from sim.link import KV_BYTES_PER_TOKEN, Link, SimConfig


class FakeControl:
    """A ControlClient without the socket: tests feed `inbox` and read `sent`."""

    def __init__(self):
        self.inbox = Queue()
        self.sent = []

    def send(self, obj):
        self.sent.append(obj)

    def drain(self):
        out = []
        while not self.inbox.empty():
            out.append(self.inbox.get())
        return out


def make(role, lag_s=0.040, gbps=8.0, latency_s=0.0):
    control = FakeControl()
    cfg = SimConfig(Link(gbps, latency_s), Link(1), lag_s=lag_s)
    return control, SimClient(control, rank=1, role=role, cfg=cfg)


class LinkTest(unittest.TestCase):
    def test_kv_size_matches_the_wire_format(self):
        # transfer.pack_kv sends 722 tokens as 106,463,232 bytes.
        self.assertEqual(KV_BYTES_PER_TOKEN * 722, 106_463_232)

    def test_transfer_time_is_latency_plus_bytes_over_bandwidth(self):
        self.assertAlmostEqual(Link(8, 0.002).transfer_s(10**9), 1.002)

    def test_link_is_chosen_by_host(self):
        cfg = SimConfig(Link(100), Link(1), hosts={0: "gpu", 1: "gpu", 2: "tpu"})
        self.assertIs(cfg.link(0, 1), cfg.intra)
        self.assertIs(cfg.link(0, 2), cfg.inter)
        # Ranks without a host entry share one host.
        self.assertEqual(SimConfig(Link(100), Link(1)).link(0, 3), Link(100))


class SharedLinkTest(unittest.TestCase):
    """Ranks 0 and 1 are on one host, 2 and 3 on another; 1 GB takes one second between them."""

    TOKENS = 10**9 // KV_BYTES_PER_TOKEN

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        patcher = patch("sim.link.PIPE_DIR", directory.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = SimConfig(Link(80), Link(8, 0.25), hosts={2: "far", 3: "far"})
        self.second = self.cfg.kv_transfer_s(0, 2, self.TOKENS) - 0.25

    def done(self, src, dst, ready_t):
        return self.cfg.kv_done_t(src, dst, self.TOKENS, ready_t)

    def test_transfers_between_hosts_queue_first_come_first_served(self):
        self.assertAlmostEqual(self.done(0, 2, 100.0), 100.0 + self.second + 0.25)
        # Ready while the first still holds the pipe, and to another decode worker.
        self.assertAlmostEqual(self.done(1, 3, 100.2), 100.0 + 2 * self.second + 0.25)
        # Ready after the pipe has freed: no wait.
        self.assertAlmostEqual(self.done(0, 2, 110.0), 110.0 + self.second + 0.25)

    def test_latency_delays_delivery_without_holding_the_pipe(self):
        first, second = self.done(0, 2, 100.0), self.done(0, 2, 100.0)
        self.assertAlmostEqual(second - first, self.second)

    def test_the_two_directions_are_separate_pipes(self):
        self.done(0, 2, 100.0)
        self.assertAlmostEqual(self.done(2, 0, 100.0), 100.0 + self.second + 0.25)

    def test_transfers_within_a_host_do_not_queue(self):
        alone = self.cfg.kv_transfer_s(0, 1, self.TOKENS)
        self.assertAlmostEqual(self.done(0, 1, 100.0), 100.0 + alone)
        self.assertAlmostEqual(self.done(0, 1, 100.0), 100.0 + alone)
        self.assertAlmostEqual(self.done(2, 3, 100.0), 100.0 + alone)


@patch("sim.client.time.time")
class ClientTest(unittest.TestCase):
    """Wall time is patched; the decode clock reads `lag_s` behind it."""

    def test_message_is_withheld_until_due_and_not_reported_late(self, wall):
        control, client = make("prefill")
        wall.return_value = 100.0
        control.inbox.put({"type": "REQ_META", "rid": 0, "deliver_t": 100.1})
        self.assertEqual(client.drain(), [])
        wall.return_value = 100.1
        self.assertEqual([m["rid"] for m in client.drain()], [0])
        self.assertEqual(control.sent, [])

    def test_messages_are_released_in_the_order_they_take_effect(self, wall):
        control, client = make("prefill")
        wall.return_value = 100.0
        for rid, due in ((0, 100.3), (1, 100.2)):
            control.inbox.put({"type": "REQ_META", "rid": rid, "deliver_t": due})
        wall.return_value = 101.0
        self.assertEqual([m["rid"] for m in client.drain()], [1, 0])

    def test_late_arrival_is_delivered_at_once_and_reported(self, wall):
        control, client = make("prefill")
        wall.return_value = 100.5
        control.inbox.put({"type": "REQ_META", "rid": 0, "deliver_t": 100.0})
        self.assertEqual(len(client.drain()), 1)
        (report,) = control.sent
        self.assertEqual((report["type"], report["of"]), ("SIM_LATE", "REQ_META"))
        self.assertAlmostEqual(report["late_s"], 0.5)

    def test_decode_lag_absorbs_the_real_link_delay(self, wall):
        control, client = make("decode", lag_s=0.040)
        # Sent at 100.000, physically arrives 17 ms later: early on a lagged clock.
        wall.return_value = 100.017
        control.inbox.put({"type": "HANDOFF", "rid": 0, "deliver_t": 100.0})
        self.assertEqual(client.drain(), [])
        wall.return_value = 100.040
        self.assertEqual(len(client.drain()), 1)
        self.assertEqual(control.sent, [])

    def test_outgoing_messages_carry_the_senders_clock(self, wall):
        control, client = make("decode", lag_s=0.040)
        wall.return_value = 100.0
        client.send({"type": "DONE"})
        self.assertAlmostEqual(control.sent[0]["deliver_t"], 99.96)

    @patch.object(GpuKv, "synthetic", return_value="kv")
    def test_transfer_starts_when_both_sides_have_posted(self, _, wall):
        # 1 GB over 8 Gbit/s is one second.
        tokens = 10**9 // KV_BYTES_PER_TOKEN
        seconds = Link(8).transfer_s(KV_BYTES_PER_TOKEN * tokens)
        for send_t, recv_wall, expected_start in (
            (100.0, 100.0, 100.0),      # receiver waiting: starts at the send
            (100.0, 103.04, 103.0),     # no free slot until 103.0 on the decode clock
        ):
            control, client = make("decode", lag_s=0.040)
            wall.return_value = 100.0
            control.inbox.put({"type": "HANDOFF", "rid": 7, "deliver_t": send_t})
            wall.return_value = recv_wall
            client.drain()
            (handle,), buffer = client.recv_kv_async(7, tokens, src_rank=0, device=None)
            done = expected_start + seconds
            (notice,) = control.sent
            self.assertEqual((notice["type"], notice["to"], notice["rid"]), ("KV_DONE", 0, 7))
            self.assertAlmostEqual(notice["done_t"], done)
            wall.return_value = done + 0.040 - 0.001
            self.assertFalse(handle.is_completed())
            wall.return_value = done + 0.040
            self.assertTrue(handle.is_completed())
            self.assertEqual(buffer, "kv")

    def test_send_completes_when_the_receiver_says_so(self, wall):
        control, client = make("prefill")
        wall.return_value = 100.0
        (handle,) = client.send_kv_async(None, 7, dst_rank=2)
        self.assertFalse(handle.is_completed())
        control.inbox.put({"type": "KV_DONE", "rid": 7, "done_t": 100.2, "deliver_t": 100.2})
        self.assertFalse(handle.is_completed())
        wall.return_value = 100.2
        self.assertTrue(handle.is_completed())
        self.assertEqual(client.drain(), [])     # never reaches the worker loop


if __name__ == "__main__":
    unittest.main()
