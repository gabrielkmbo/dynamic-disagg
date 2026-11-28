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
    def test_framed_cloud_fit_uses_direction_and_holds_out_workload_kv(self):
        from matched_replay import Protocol

        probes = [
            dict(case=case, op=op, body_bytes=size, rtt_ms=[intercept + size * slope])
            for op, intercept, slope in (("import", 9, 2), ("export", 1, 3))
            for case, size in (("fit-small", 4), ("fit-large", 12))
        ]
        probes += [dict(case="A-target", op="import", body_bytes=20, rtt_ms=[999])]
        link = Protocol(probes)
        self.assertEqual(link.handoff("framed-ssh", "G", "T", 20), 49)
        self.assertEqual(link.handoff("framed-ssh", "T", "G", 20), 61)
        self.assertEqual(link.handoff("zero", "G", "T", 20), 0)
        edges = [dict(workload=w, role="target", source="G", destination="T",
                      bytes=size, device_handoff_p50_ms=ms) for w,size,ms in
                 (("A",1,5),("B",2,8),("C",3,1000))]
        link.fit_other_workloads(edges)
        self.assertEqual(link.handoff("framed-ssh-loo", "G", "T", 3, "C", "target"), 11)
        self.assertNotIn(("C","draft","G","T"), link.device_fits)

    def test_remote_ssd_forecast_and_resolve_are_charged_on_misses(self):
        from types import SimpleNamespace
        from matched_replay import decode

        protocol = SimpleNamespace(rpc=lambda link, op="propose":
                                   {"propose": 5, "forecast": 7, "resolve": 3}[op])
        corpus = SimpleNamespace(ngram={"C": 2.})
        costs = [(4, 10), (4, 10)]
        def elapsed(mode, hit):
            sample = {"rounds": [[4, 1, 0, 0, 1, hit], [4, 2, 0, 0, 0, None]]}
            return decode(corpus, protocol, "C", mode, "framed-ssh", True, sample, costs)
        self.assertEqual(elapsed("sd", None), 38)
        self.assertEqual(elapsed("ssd", None), 40)
        self.assertEqual(elapsed("ssd", True), 35)
        self.assertEqual(elapsed("ssd", False), 44)

    def test_joint_bounds_cover_the_same_requests(self):
        points = [(1, 1)] * 8 + [(100, 1), (1, 100)]
        rows = [dict(rid=i, ttft_ms=a, tpot_ms=b) for i, (a, b) in enumerate(points)]
        metrics, frontier = summarize(rows, 1, 1)
        self.assertEqual(metrics['slo_passes'], 8)
        self.assertEqual(frontier, [[1, 100], [100, 1]])

    def test_opposite_bulk_frames_can_overlap_or_serialize_on_one_stream(self):
        from types import SimpleNamespace
        from matched_replay import simulate as replay

        corpus = SimpleNamespace(source=lambda *a, **kw: ([{"rounds": []}], "exact"),
                                 stage_costs=lambda *a: (0, 0, []))
        protocol = SimpleNamespace(rpc=lambda *a: 0, handoff=lambda *a: 10)
        with patch("matched_replay.arrival_trace", return_value=[0.0, 0.0]):
            def drain(link):
                result, _ = replay(corpus, protocol, "C", dict(PARAMS, isl=1, seed=1234),
                                   "split-draft", "TGTG", "sd", link)
                return result["trace_drain_s"]
            self.assertEqual(drain("framed-ssh"), 0.020)
            self.assertEqual(drain("framed-ssh-serialized"), 0.040)

    def test_async_predictor_skips_late_and_busy_lookups(self):
        from matched_replay import decode

        rounds = [[4, 1, 0, 0, 1, True]] * 3 + [[4, 1, 0, 0, 0, None]]
        costs = [(4, 10)] * len(rounds)
        def run(latency):
            calls = []
            def lookup(produced, index):
                self.assertTrue(produced)
                calls.append(index)
                return latency
            elapsed = decode(None, None, "C", "ssd", "intra", False,
                             {"rounds": rounds}, costs, lookup)
            return elapsed, calls

        # Early predictions hide all three next proposals. A tie goes to verify.
        self.assertEqual(run(1), (44, [0, 1, 2]))
        self.assertEqual(run(10), (56, [0, 1, 2]))
        # The second round begins before the first lookup has returned.
        self.assertEqual(run(20), (56, [0, 2]))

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

    def test_physical_trace_pins_one_decode_and_one_prefill_buffer(self):
        import asyncio
        import io
        from physical_serving import trace

        class Worker:
            active = None

            def admit(self, rid):
                if self.active is not None:
                    raise AssertionError("second live KV on chip")
                self.active = rid

            def start(self, rid, prompt, capacity):
                self.admit(rid)
                return 7

            def evict(self, rid):
                assert self.active == rid
                self.active = None

            def verify(self, rid, tokens, pos):
                assert self.active == rid
                return [7] * len(tokens)

            def propose(self, rid, previous, pos, width, catchup):
                assert self.active == rid
                return [7] * width

        class Fabric:
            def handoff(self, source, dest, rid, isl, cap):
                assert source.active == rid
                dest.admit(rid)
                return 20

        refs = [dict(rid=i, seed=1234+i, workload="C", target_revision="toy",
                     prompt_ids=[11, 12], token_ids=[7]*6) for i in range(6)]
        for layout in ("direct", "split-draft"):
            output = io.StringIO()
            asyncio.run(trace(Fabric(), [Worker() for _ in range(4)], layout, "sd", "TTTT",
                              refs, dict(rate=1e8,seed=1234), 8, output))
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([r["rid"] for r in rows], list(range(6)))
            self.assertTrue(all(r["matches_reference"] for r in rows))
            self.assertTrue(all(b["decode_start_ms"] >= a["last_ms"] for a,b in zip(rows,rows[1:])))
            self.assertTrue(all(r["draft_kv_bytes"] == (0 if layout == "direct" else 20) for r in rows))

        # Each target/drafter pair serves its own FIFO and keeps both model caches resident.
        for mode in ("ar", "sd", "ssd"):
            output = io.StringIO()
            asyncio.run(trace(Fabric(), [Worker() for _ in range(4)], "paired", mode, "GTTG",
                              refs, dict(rate=1e8,seed=1234), 8, output))
            rows = sorted(map(json.loads, output.getvalue().splitlines()), key=lambda row: row["rid"])
            for r in rows:
                target, draft = (0, 1) if r["rid"] % 2 == 0 else (3, 2)
                self.assertEqual(r["role_chip_ids"], [target, None, None, target] if mode == "ar"
                                 else [target, draft, draft, target])
                self.assertTrue(r["matches_reference"])
                self.assertEqual((r["target_kv_bytes"], r["draft_kv_bytes"]), (0, 0))
            self.assertTrue(all(b["first_ms"] >= a["last_ms"] for a, b in zip(rows, rows[2:])))

    def test_gpu_slot_requires_correct_request_across_handoffs(self):
        from unittest.mock import Mock
        from physical_serving import GPUWorker

        runner = Mock()
        worker = GPUWorker(runner)
        with self.assertRaises(RuntimeError):
            worker.verify(7, [1], 2)
        worker.start(7, [2, 4], 8)
        with self.assertRaises(RuntimeError):
            worker.start(9, [3, 4], 8)
        with self.assertRaises(RuntimeError):
            worker.evict(9)
        runner.call.return_value = ([1, 2], 0.5)
        self.assertEqual(worker.forecast(7, 3, 1, 0, 4, 2, None), [1, 2])
        worker.resolve(7, False)
        runner.call.assert_called_with("resolve", False)
        worker.evict(7)
        runner.engine.batch.evict.assert_called_once_with(0)
        with self.assertRaises(RuntimeError):
            worker.request(7)
        self.assertIs(worker.admission(9), runner)

    def test_paired_warmup_resets_the_target_for_each_verify_shape(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from physical_serving import warm

        class Target:
            cursor = None

            def start(self, rid, prompt, cap):
                assert self.cursor is None
                self.cursor = len(prompt)
                return 7

            def verify(self, rid, tokens, pos):
                assert self.cursor == pos and tokens[0] == 7
                self.cursor += len(tokens)

            def evict(self, rid):
                self.cursor = None

        targets = [Target(), Target()]
        warm(SimpleNamespace(depth=4), [targets[0], Mock(), Mock(), targets[1]], "paired", [3, 4], 16)
        self.assertTrue(all(t.cursor is None for t in targets))

    def test_gpu_wire_preserves_bf16_bits_and_cursor_on_cpu(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        try:
            import torch
            from four_chip import gpu_handoff
        except ModuleNotFoundError as error:
            self.skipTest(f"requires project inference dependencies: {error}")
        from physical_serving import GPUWorker

        def worker():
            r = Mock(device=torch.device("cpu"), capacity=8)
            r.engine.batch.kv = torch.zeros((2, 2, 1, 2, 8, 4), dtype=torch.bfloat16)
            def admit(rid, legacy, first, remaining):
                self.assertEqual((rid, first, remaining), (0, 37, 5))
                for i, (k, v) in enumerate(legacy):
                    for pair, buf in enumerate((k, v)):
                        r.engine.batch.kv[i, pair, :, :, :3].copy_(buf)
            r.engine.admit.side_effect = admit
            return GPUWorker(r)

        p, v, local_v = worker(), worker(), worker()
        src = p.admission(4)
        src.pos, src.last = 3, 37
        storage = src.engine.batch.kv
        # Include signs, exponent extremes and NaN bit patterns.
        bits = (torch.arange(storage.numel(), dtype=torch.int32) * 769).to(torch.int16)
        storage.copy_(bits.reshape(storage.shape).view(torch.bfloat16))
        with patch("torch.cuda.device", return_value=nullcontext()):
            first, shape, payload = p.export_kv(4, 3)
            self.assertEqual(shape, [2, 2, 2, 3, 4])
            self.assertEqual(len(payload), 192)
            with self.assertRaises(ValueError):
                v.import_kv(4, first, shape, payload[:-1], 8)
            with self.assertRaises(ValueError):
                v.import_kv(4, first, [2, 2, 1, 3, 8], payload, 8)
            self.assertIsNone(v.owner)
            v.import_kv(4, first, shape, payload, 8)
            self.assertEqual(gpu_handoff(src, local_v.admission(4), 3, 8), len(payload))
            self.assertEqual(v.export_kv(4, 3), (first, shape, payload))
            self.assertEqual(local_v.export_kv(4, 3), (first, shape, payload))

    def test_four_separate_slots_for_every_split_assignment(self):
        configs = [(s, m) for a, s, m in layouts() if a == "split-draft"]
        self.assertEqual(len(configs), 16)
        self.assertTrue(all(m == ("SD", "SSD") for _, m in configs))
        self.assertEqual(role_slots("split-draft", 0, 7), (0, 1, 2, 3))
        for rid in (0, 1):
            self.assertEqual(role_slots("direct", 0, rid), (rid, 2, 2, 3))


if __name__ == '__main__':
    unittest.main()
