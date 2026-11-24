"""Regression checks for link contention, arrival queues and joint tail scoring."""
import unittest

from score import summarize
from spec_replay import serve
from ssd import transition

PARAMS = dict(osl=2, ttft=100.0, tpot=100.0)


class Replay(unittest.TestCase):
    def test_joint_bounds_cover_the_same_requests(self):
        points = [(1, 1)] * 8 + [(100, 1), (1, 100)]
        rows = [dict(rid=i, ttft_ms=a, tpot_ms=b) for i, (a, b) in enumerate(points)]
        metrics, frontier = summarize(rows, 1, 1)
        self.assertEqual(metrics['slo_passes'], 8)
        self.assertEqual(frontier, [[1, 100], [100, 1]])

    def test_two_lanes_share_kv_serialization(self):
        posts = [(1.0, ('a100', 'v6e'), 3.0, 7.0)]
        metrics, _, _ = serve(PARAMS, [0.0, 0.0], [(1.0, 12.0)], 2, (1.0, 11.0, posts))
        self.assertEqual(metrics['joint90_ttft_ms'], 1.0)
        self.assertEqual(metrics['joint90_tpot_ms'], 18.0)

    def test_two_model_caches_on_one_link(self):
        posts = [(1.0, ('a100', 'v6e'), 1.0, 3.0)] * 2
        metrics, _, _ = serve(PARAMS, [0.0], [(1.0, 9.0)], 1, (1.0, 5.0, posts))
        self.assertEqual(metrics['joint90_tpot_ms'], 11.0)

    def test_wrong_ssd_branch_releases_the_drafter_before_retry(self):
        self.assertEqual(transition(6, 5, 2, True), -3)
        self.assertEqual(transition(6, 5, 2, False), 3)
        self.assertEqual(transition(6, 5, 6, True), 0)


if __name__ == '__main__':
    unittest.main()
