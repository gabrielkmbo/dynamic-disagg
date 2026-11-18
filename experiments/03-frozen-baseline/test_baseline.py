import io
import json
import random
import unittest
from decimal import Decimal
from unittest.mock import Mock, patch

from attainment import frontier, read_jsonl, read_tpu, score


from scripts.run_experiment import prepare_trace
from system.controller import Controller, recorded_arrivals


class AttainmentTest(unittest.TestCase):
    def test_input_count_in_header_includes_missing_rows(self):
        path = Mock()
        path.open.return_value = io.StringIO(json.dumps(
            {"_type": "header", "config": {"n_requests": 10}}
        ))
        with self.assertRaisesRegex(ValueError, "offered count"):
            read_jsonl(path, 8)

    def test_tpu_cohorts_expand_to_offered_requests(self):
        arm = dict(arm="1P3D", batch=4, cohorts=2, osl=1,
                   rows=[dict(ttft_s=.125, tpot_s=0, token_digest="digest")])
        path = Mock()
        path.open.return_value = io.StringIO(json.dumps(arm))
        records, offered, _ = read_tpu(path, 8)["1P3D"]
        result = score(records, offered, Decimal(".5"), 125, 0)
        self.assertEqual((result["missing"], result["completed_single_token"]), (4, 4))
        self.assertEqual(result["frontier_ms"], [[125, 0]])

    def test_frontier_matches_enumeration_with_ties_and_missing_requests(self):
        rng = random.Random(42)
        for _ in range(300):
            points = [
                (rng.randrange(4), rng.randrange(4)) for _ in range(rng.randrange(11))
            ]
            for needed in range(1, len(points) + 2):
                feasible = {
                    (x, y)
                    for x, _ in points
                    for _, y in points
                    if sum(a <= x and b <= y for a, b in points) >= needed
                }
                optimal = sorted(
                    (x, y)
                    for x, y in feasible
                    if not any(
                        (u < x or v < y) and u <= x and v <= y for u, v in feasible
                    )
                )
                self.assertEqual(frontier(points, needed), [list(p) for p in optimal])

    def test_partial_missing_and_one_token_requests(self):
        rows = [
            (1, True, 0.125, None, 1, 1),
            (2, True, 0.125, 0.03125, 2, 2),
            (3, True, 0.001, 0.001, 1, 2),
        ]
        result = score(rows, 4, Decimal(".50"), 125, 31.25)
        self.assertEqual(result["joint_passes"], 2)
        self.assertEqual(result["completed_single_token"], 1)
        self.assertEqual(result["attainment"], 0.5)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["frontier_ms"], [[125, 31.25]])
        self.assertEqual(score(rows, 4, Decimal(".51"), 125, 31.25)["frontier_ms"], [])

    def test_reject_invalid_timings_and_duplicate_ids(self):
        row = (1, True, 0, 0, 2, 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score([row, row], 2, Decimal(".9"), 1, 1)
        with self.assertRaisesRegex(ValueError, "invalid completed timing"):
            score([(1, True, float("nan"), 0, 2, 2)], 1, Decimal(".9"), 1, 1)

    def test_jsonl_reads_actual_token_history_including_handoff_gap(self):
        rows = [
            {"_type": "header"},
            {
                "_type": "record",
                "rid": 0,
                "arrival_t": 3,
                "tokens": [1, 2, 3],
                "output_len": 3,
                "done_t": 4,
                "token_times": [3.125, 3.5, 3.625],
            },
            {
                "_type": "record",
                "rid": 1,
                "arrival_t": 3,
                "tokens": [1],
                "output_len": 2,
                "done_t": 0,
                "token_times": [3.125],
            },
        ]
        path = Mock()
        path.name = "trace.jsonl"
        path.open.return_value = io.StringIO("\n".join(map(json.dumps, rows)))
        records, offered, _ = read_jsonl(path, 3)[path.name]
        result = score(records, offered, Decimal(".3"), 125, 250)
        self.assertEqual(result["joint_passes"], 1)
        self.assertEqual(result["frontier_ms"], [[125, 250]])


class ReplayTest(unittest.TestCase):
    def test_recorded_bursts_keep_offered_and_actual_dispatch_times(self):
        source = [
            {"arrival_s": time, "prompt_len": 63 + i, "output_len": i + 1}
            for i, time in enumerate([0.5, 0.5, 1.25])
        ]
        trace, offsets = prepare_trace(source, None, [])
        with patch("system.controller.ControlServer"):
            ctl = Controller(trace, None, [0], [1], False, {})
        self.assertEqual(ctl._arrival_times(), offsets)
        with patch("system.controller.time.time", return_value=12):
            ctl._dispatch_loop(offsets, 10)
        self.assertEqual(
            [r.arrival_t for r in ctl.metrics.records.values()], [10.5, 10.5, 11.25]
        )
        self.assertEqual([r.dispatch_t for r in ctl.metrics.records.values()], [12] * 3)
        self.assertEqual(
            [call.args[1]["max_new"] for call in ctl.server.send_to.call_args_list],
            [1, 2, 3],
        )

    def test_poisson_legacy_trace_repetition_and_seed(self):
        trace, offsets = prepare_trace([{"rid": 0}, {"rid": 1}], None, [2.0])
        self.assertEqual(len(trace), 300)
        self.assertEqual(trace[:4], [{"rid": 0}, {"rid": 1}] * 2)
        self.assertIsNone(offsets)
        ctl = Mock(trace=trace[:2], seed=1234, rate=2.0)
        rng = random.Random(1234)
        first = rng.expovariate(2.0)
        self.assertEqual(
            Controller._arrival_times(ctl), [first, first + rng.expovariate(2.0)]
        )

    def test_rejects_ambiguous_or_invalid_timestamps(self):
        for times in [[0, -1], [2, 1], [0, float("nan")], [float("inf")], [True]]:
            with self.assertRaises(ValueError):
                recorded_arrivals([{"arrival_s": t} for t in times])
        with self.assertRaises(ValueError):
            recorded_arrivals([{"arrival_s": 0}, {}])
        with self.assertRaises(ValueError):
            prepare_trace([{"arrival_s": 0}], 2, [])
        with self.assertRaises(ValueError):
            prepare_trace([{"arrival_s": 0}], 1, [2.0])


if __name__ == "__main__":
    unittest.main()
