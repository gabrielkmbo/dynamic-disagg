"""Regression checks for link contention, arrival queues and joint tail scoring."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from exact_replay import Corpus, checked_samples, layouts, role_slots, simulate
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

    def test_disaggregated_prefill_can_run_ahead_of_pinned_decode(self):
        sample = dict(
            workload="C",
            seed=1234,
            mode="sd",
            v="T",
            tp="T",
            d="T",
            dp="T",
            target_pf=10.0,
            draft_pf=1.0,
            source="test",
            rounds=[[0, 1, 0.0, 100.0, 0, None]],
            paired_worker=True,
        )
        corpus = Corpus([sample])
        with patch("exact_replay.arrival_trace", return_value=[0.0, 0.0]):
            row, _ = simulate(
                corpus, dict(PARAMS, isl=1), "C", "direct", "TTTT", "SD", "intra"
            )
        self.assertEqual(row["chips"], 4)
        self.assertEqual(row["decode_lanes"], 1)
        self.assertEqual(row["joint90_ttft_ms"], 10.0)
        self.assertGreater(row["joint90_tpot_ms"], 200.0)

    def test_moved_prefill_is_conditional(self):
        sample = dict(
            workload="C",
            seed=1234,
            mode="sd",
            v="T",
            tp="T",
            d="T",
            dp="T",
            target_pf=10.0,
            draft_pf=1.0,
            source="test",
            rounds=[],
        )
        group, label = Corpus([sample]).source("C", "GTTT", "SD", False)
        self.assertEqual(group, [sample])
        self.assertEqual(label, "conditional-target-kv")

    def test_quarantine_entire_placement_if_any_source_seed_mismatches(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "samples.jsonl"
            trials = []
            for rid in (0, 1):
                base = dict(
                    kind="request",
                    workload="C",
                    seed=1234 + rid,
                    rid=rid,
                    isl=1984,
                    token_ids=[23] * 64,
                    target_device="v6e",
                    target_prefill_ms=1.0,
                    draft_prefill_ms=0.0,
                    ttft_ms=1.0,
                    tpot_ms=5.0,
                    rounds=[],
                )
                trials.append(
                    dict(
                        base,
                        mode="ar",
                        argmax="device",
                        draft_width=0,
                        draft_device=None,
                    )
                )
                trials.append(
                    dict(
                        base,
                        mode="sd",
                        draft_width=4,
                        draft_device="v6e",
                        token_ids=[23] * 63 + [23 + rid],
                    )
                )
            source.write_text("".join(json.dumps(row) + "\n" for row in trials))
            samples = checked_samples([source])
            self.assertEqual([r["mode"] for r in samples], ["ar", "ar"])

    def test_four_separate_slots_for_every_split_assignment(self):
        configs = [(s, m) for a, s, m in layouts() if a == "split-draft"]
        self.assertEqual(len(configs), 16)
        self.assertTrue(all(m == ("SD", "SSD") for _, m in configs))
        self.assertEqual(role_slots("split-draft", 0, 7), (0, 1, 2, 3))
        for rid in (0, 1):
            self.assertEqual(role_slots("direct", 0, rid), (rid, 2, 2, 3))


if __name__ == '__main__':
    unittest.main()
