"""Simulator logic that needs neither a GPU nor a model.

    python -m unittest sim.test_sim
"""

import unittest

from sim.link import KV_BYTES_PER_TOKEN, Link, SimConfig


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


if __name__ == "__main__":
    unittest.main()
