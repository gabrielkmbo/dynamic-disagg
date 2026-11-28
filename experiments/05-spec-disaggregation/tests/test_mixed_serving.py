"""Exercise the SSH byte stream and real scheduler over buffered pipes on CPU."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import io
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from mixed_serving import (
    DRAFT,
    TARGET,
    DRAFT_KV,
    TARGET_KV,
    MixedFabric,
    MeasuredDrafter,
    Node,
    Peer,
    handshake,
    model_kind,
    receive,
    send,
    service,
)
from physical_serving import Stages, trace
from bulk_order import frame_order
from rpc_results import score as score_rpc
from spec_replay import arrival_trace


class Worker:
    def __init__(self, i, kind, layout):
        self.layout = layout
        self.i, self.runner, self.device, self.role = i, self, f"CPU-{i}", kind
        self.revision = TARGET if kind == "target" else DRAFT
        self.owner, self.payload, self.barrier = None, b"", None
        self.imports = self.exports = 0

    def admission(self, rid):
        if self.owner is not None and self.owner != rid:
            raise ValueError("occupied buffer")
        self.owner = rid
        return self

    def request(self, rid):
        if self.owner != rid:
            raise ValueError("wrong owner")
        return self

    def start(self, rid, prompt, cap):
        self.admission(rid)
        unit = TARGET_KV if self.role == "target" else DRAFT_KV
        self.payload = bytes((self.i, rid % 256)) * (unit * len(prompt) // 2)
        return 7

    def export_kv(self, rid, isl):
        self.request(rid)
        self.exports += 1
        return 7, [36 if self.role == "target" else 28, 2, 8, isl, 128], self.payload

    def import_kv(self, rid, first, shape, body, cap):
        self.admission(rid)
        src = (rid % 2 if self.layout == "direct" else 0) if self.i == 3 else 1
        if first != 7 or body != bytes((src, rid % 256)) * (len(body) // 2):
            raise AssertionError("changed KV or first token in transit")
        self.imports += 1
        self.payload = body

    def propose(self, rid, previous, pos, width, catchup):
        self.request(rid)
        return [7] * width

    def verify(self, rid, tokens, pos):
        self.request(rid)
        if self.barrier:
            self.barrier.wait(3)
        return [7] * len(tokens)

    def forecast(self, rid, old_pos, old_width, *args):
        if self.barrier:
            self.barrier.wait(3)
        return self.propose(rid, *args)

    def resolve(self, rid, hit):
        self.request(rid)

    def evict(self, rid):
        self.request(rid)
        self.owner = None


@contextmanager
def loopback(slots, layout="split-draft", profile=False):
    local = slots[-1]
    other = "T" if local == "G" else "G"
    workers = [Worker(i, model_kind(layout, i), layout) for i in range(4)]
    copies = []

    def copy_kv(src, dst, isl, cap):
        copies.append((src.i, dst.i))
        dst.payload = src.payload
        return len(dst.payload)

    def node(hw):
        return Node(
            hw,
            slots,
            layout,
            {i: w for i, w in enumerate(workers) if slots[i] == hw},
            copy_kv,
        )

    coordinator, remote = node(local), node(other)
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:

        def pipe():
            a, b = os.pipe()
            return stack.enter_context(os.fdopen(a, "rb")), stack.enter_context(
                os.fdopen(b, "wb")
            )

        cr, sw = pipe()
        sr, cw = pipe()

        def run():
            handshake(remote, sr, sw)
            service(remote, sr, sw)

        server = pool.submit(run)
        hello = handshake(coordinator, cr, cw)
        peer = Peer(cr, cw, profile)
        try:
            yield MixedFabric(coordinator, peer, hello), workers, copies
        finally:
            peer.close()
            server.result(3)


class Mixed(unittest.TestCase):
    def test_paper_pd_uses_three_target_decode_lanes(self):
        from paper_serving import LocalPaperFabric

        layout = "pd-1p3d"
        slots = "GGGG"
        workers = {i: Worker(i, model_kind(layout, i), layout) for i in range(4)}
        def copy_cache(src, dst, isl, cap):
            dst.payload = src.payload
            return len(src.payload)
        fabric = LocalPaperFabric(Node("G", slots, layout, workers, copy_cache))
        refs = [dict(rid=i, seed=1234, prompt_ids=[7, 7], token_ids=[7] * 8,
                     workload="sample", target_revision=TARGET) for i in range(4)]
        out = io.StringIO()
        asyncio.run(trace(fabric, fabric.roles, layout, "ar", slots, refs, {}, 32, out,
                          due_ms=[0.0] * len(refs)))
        rows = sorted(map(json.loads, out.getvalue().splitlines()), key=lambda r: r["rid"])
        self.assertEqual([r["role_chip_ids"][-1] for r in rows], [1, 2, 3, 1])
        self.assertTrue(all(r["matches_reference"] for r in rows))

    def test_profile_measures_the_first_verified_release_and_remote_draft(self):
        ref = dict(rid=0, seed=1234, prompt_ids=[7, 7], token_ids=[7] * 8,
                   workload="sample", target_revision=TARGET)
        with loopback("GGTG", layout="direct", profile=True) as (fabric, _, _):
            fabric.profile_rounds = True
            out = io.StringIO()
            asyncio.run(trace(fabric, fabric.roles, "direct", "sd", "GGTG", [ref],
                              {}, 32, out, due_ms=[0.0]))
            result = json.loads(out.getvalue())
        decisions = [e for e in result["stage_events"] if e["op"] == "verify"]
        self.assertEqual([len(e["inputs"]) for e in decisions], [5, 2])
        self.assertEqual([7] + [t for e in decisions for t in e["emitted"]], result["token_ids"])
        self.assertEqual(result["first_verified_ms"], decisions[0]["end_ms"])
        self.assertEqual(result["output_count_at_first_verify"], 6)
        self.assertGreaterEqual(result["first_verified_ms"], result["first_ms"])
        self.assertGreaterEqual(result["target_prefill_queue_ms"], 0)
        calls = [c for c in result["remote_calls"] if c["op"] == "propose"]
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c["elapsed_ms"] >= c["worker_ms"] > 0 for c in calls))

    def test_counterbalanced_real_frame_order_and_unchanged_payloads(self):
        refs = [
            dict(
                rid=i,
                seed=1234 + i,
                prompt_ids=[7, 7],
                token_ids=[7] * 13,
                workload="C",
                target_revision=TARGET,
            )
            for i in range(2)
        ]
        for slots in ("GTGT", "TGTG"):
            with self.subTest(slots=slots), loopback(slots) as (fabric, _, _):
                hashes = {}
                for rep, order in enumerate(("export", "import", "import", "export")):
                    out = io.StringIO()
                    with frame_order(fabric, order, rep, len(refs)):
                        asyncio.run(
                            trace(
                                fabric,
                                fabric.roles,
                                "split-draft",
                                "sd",
                                slots,
                                refs,
                                dict(rate=1e8, seed=1234),
                                32,
                                out,
                            )
                        )
                    for r in map(json.loads, out.getvalue().splitlines()):
                        ev = r["kv_order_evidence"]
                        self.assertEqual(
                            (r["kv_frame_order"], r["kv_repeat"], ev["first_frame"]),
                            (order, rep, order),
                        )
                        self.assertTrue(r["matches_reference"])
                        other = "import" if order == "export" else "export"
                        self.assertLessEqual(
                            ev[order]["frame_ms"], ev[other]["frame_ms"]
                        )
                        self.assertGreaterEqual(
                            ev[order]["frame_ms"],
                            max(ev[op]["ready_ms"] for op in (order, other)),
                        )
                        for op, unit in (("export", TARGET_KV), ("import", DRAFT_KV)):
                            edge = ev[op]
                            self.assertEqual(
                                edge["bytes"], len(refs[0]["prompt_ids"]) * unit
                            )
                            key = (r["rid"], op)
                            self.assertEqual(
                                hashes.setdefault(key, edge["sha256"]), edge["sha256"]
                            )

    def test_rpc_report_requires_both_arms_to_match_greedy(self):
        params = dict(seed=1234, rate=11.5, isl=2, osl=3, ttft=100, tpot=26)
        due = arrival_trace(dict(params, n=10))
        native = {("G", "C", i): ([7] * 3, TARGET) for i in range(10)}

        def line(r):
            return (json.dumps(r) + "\n").encode()

        with (
            TemporaryDirectory() as tmp,
            patch("rpc_results.presets", return_value={"C": params}),
            patch("rpc_results.load_native", return_value=native),
        ):
            path = Path(tmp) / "rows.jsonl.gz"
            for wrong in (set(), {"coalesced"}, {"separate", "coalesced"}):
                with gzip.open(path, "wb") as f:
                    f.write(
                        line(
                            dict(
                                record="sd-parent",
                                workload="C",
                                parent=dict(
                                    layout="direct",
                                    slots="GGTG",
                                    source_sha256="parent",
                                ),
                            )
                        )
                    )
                    for arm in ("separate", "coalesced"):
                        raw = []
                        for rid, t in enumerate(due):
                            correct = rid != 0 or arm not in wrong
                            raw.append(
                                line(
                                    dict(
                                        workload="C",
                                        mode="ssd",
                                        architecture="direct",
                                        slots="GGTG",
                                        trace_n=10,
                                        rid=rid,
                                        seed=1234 + rid,
                                        batch_size=1,
                                        isl=2,
                                        osl=3,
                                        due_ms=t,
                                        first_ms=t + 2,
                                        last_ms=t + 6,
                                        ttft_ms=2,
                                        tpot_ms=2,
                                        target_revision=TARGET,
                                        token_ids=[7] * 3 if correct else [7, 7, 8],
                                        matches_reference=correct,
                                        drafter_rpc_policy=arm,
                                        drafter_rpc_count=1,
                                        drafter_rpc_by_method={"evict": 1},
                                        forecasts=0,
                                        hits=0,
                                    )
                                )
                            )
                        blob = b"".join(raw)
                        f.write(
                            line(
                                dict(
                                    record="source",
                                    workload="C",
                                    policy=arm,
                                    allocation={"eligible": True},
                                    source_sha256=hashlib.sha256(blob).hexdigest(),
                                )
                            )
                        )
                        f.write(blob)
                for r in score_rpc(path, None):
                    self.assertEqual(r["slo_passes"], 9 if wrong else 10)
                    self.assertEqual(r["joint90_ttft_ms"], "" if wrong else 2)
                    self.assertEqual(r["joint90_tpot_ms"], "" if wrong else 2)
                    self.assertEqual(r["pair_passes"], "" if wrong else 10)
                    self.assertEqual(
                        r["status"], "token mismatch" if wrong else "measured exact"
                    )

    def test_remote_drafter_resolves_before_next_sent_operation(self):
        for policy in ("separate", "coalesced"):
            with self.subTest(policy=policy), loopback("GTGT") as (fabric, workers, _):
                rid, drafter = 4, MeasuredDrafter(fabric.peer, policy)
                worker = workers[2]
                worker.admission(rid)
                events = []
                checkpoint = []

                def forecast(rid, *args):
                    worker.request(rid)
                    self.assertFalse(checkpoint)
                    checkpoint.append("saved")
                    events.append("forecast")
                    return [9]

                def resolve(rid, hit):
                    worker.request(rid)
                    self.assertEqual(checkpoint.pop(), "saved")
                    events.append(("resolve", hit))

                def propose(rid, *args):
                    worker.request(rid)
                    self.assertFalse(checkpoint)
                    events.append("propose")
                    return [7]

                worker.forecast, worker.resolve, worker.propose = (
                    forecast,
                    resolve,
                    propose,
                )
                self.assertEqual(drafter.forecast(rid), [9])
                drafter.resolve(rid, False)

                async def cancel_before_draft_starts():
                    stages = Stages(fabric.roles, 1)
                    done = asyncio.get_running_loop().create_future()
                    done.set_result(None)
                    result, _, _ = await stages.call(
                        [2], drafter.forecast, rid, before=done
                    )
                    self.assertIsNone(result)

                asyncio.run(cancel_before_draft_starts())
                self.assertEqual(drafter.propose(rid), [7])
                self.assertEqual(drafter.forecast(rid), [9])
                drafter.resolve(rid, True)
                self.assertEqual(drafter.forecast(rid), [9])
                drafter.resolve(rid, False)
                drafter.evict(rid)
                self.assertIsNone(worker.owner)
                self.assertFalse(checkpoint)
                self.assertEqual(
                    events,
                    [
                        "forecast",
                        ("resolve", False),
                        "propose",
                        "forecast",
                        ("resolve", True),
                        "forecast",
                        ("resolve", False),
                    ],
                )
                metrics = drafter.metrics(rid)
                self.assertEqual(
                    metrics["drafter_rpc_count"], 8 if policy == "separate" else 5
                )
                if policy == "coalesced":
                    self.assertEqual(
                        metrics["drafter_rpc_by_method"],
                        {
                            "forecast": 2,
                            "resolve+propose": 1,
                            "resolve+forecast": 1,
                            "resolve+evict": 1,
                        },
                    )

    def test_checked_reciprocal_transfers_and_device_local_copies(self):
        for slots in ("GTGT", "TGTG", "GTTG", "TGGT"):
            with (
                self.subTest(slots=slots),
                loopback(slots) as (fabric, workers, copies),
            ):
                policy = {"GTGT": "coalesced", "TGTG": "separate"}.get(slots)
                if policy:
                    drafter = MeasuredDrafter(fabric.peer, policy)
                    fabric.roles[2] = drafter
                    fabric.drafter_metrics = drafter.metrics
                refs = [
                    dict(
                        rid=i,
                        seed=1234 + i,
                        prompt_ids=[7, 7],
                        token_ids=[7] * 15,
                        workload="C",
                        target_revision=TARGET,
                    )
                    for i in range(3)
                ]
                out = io.StringIO()
                asyncio.run(
                    trace(
                        fabric,
                        fabric.roles,
                        "split-draft",
                        "ssd",
                        slots,
                        refs,
                        dict(rate=1e8, seed=1234),
                        32,
                        out,
                    )
                )
                rows = [json.loads(line) for line in out.getvalue().splitlines()]
                self.assertEqual(len(rows), 3)
                for r in rows:
                    self.assertTrue(r["matches_reference"])
                    if policy:
                        self.assertEqual(r["drafter_rpc_policy"], policy)
                        methods = r["drafter_rpc_by_method"]
                        resolved = (
                            methods.get("resolve", 0)
                            if policy == "separate"
                            else sum(
                                n
                                for method, n in methods.items()
                                if method.startswith("resolve+")
                            )
                        )
                        self.assertEqual(resolved, r["forecasts"])
                    self.assertEqual(
                        (r["target_kv_bytes"], r["draft_kv_bytes"]),
                        (2 * TARGET_KV, 2 * DRAFT_KV),
                    )
                    self.assertEqual(r["coordinator_hardware"], slots[-1])
                self.assertTrue(all(w.owner is None for w in workers))
                if slots[0] == slots[3]:
                    self.assertCountEqual(copies, [(0, 3), (1, 2)] * 3)
                    self.assertFalse(any(w.exports for w in workers))
                else:
                    self.assertFalse(copies)
                    self.assertEqual([w.exports for w in workers], [3, 3, 0, 0])
                    self.assertEqual([w.imports for w in workers], [0, 0, 3, 3])
                    self.assertNotEqual(
                        fabric.bulk_route(0, 3), fabric.bulk_route(1, 2)
                    )

    def test_direct_alternates_target_prefills_without_shipping_draft_kv(self):
        for slots in ("GTTT", "TGGG", "TTGG", "GGTT"):
            with (
                self.subTest(slots=slots),
                loopback(slots, "direct") as (fabric, workers, _),
            ):
                refs = [
                    dict(
                        rid=i,
                        seed=1234 + i,
                        prompt_ids=[7, 7],
                        token_ids=[7] * 13,
                        workload="C",
                        target_revision=TARGET,
                    )
                    for i in range(2)
                ]
                out = io.StringIO()
                asyncio.run(
                    trace(
                        fabric,
                        fabric.roles,
                        "direct",
                        "sd",
                        slots,
                        refs,
                        dict(rate=1e8, seed=1234),
                        32,
                        out,
                    )
                )
                rows = [json.loads(line) for line in out.getvalue().splitlines()]
                self.assertEqual([r["role_chip_ids"][0] for r in rows], [0, 1])
                self.assertTrue(
                    all(
                        r["matches_reference"] and r["draft_kv_bytes"] == 0
                        for r in rows
                    )
                )
                self.assertEqual(workers[2].imports, 0)

    def test_forecast_and_verifier_can_overlap_across_pipe(self):
        with loopback("GTGT") as (fabric, workers, _), ThreadPoolExecutor(2) as pool:
            drafter, verifier = fabric.roles[2:]
            for i in (2, 3):
                workers[i].admission(1)
            workers[2].barrier = workers[3].barrier = Barrier(2)
            remote = pool.submit(drafter.forecast, 1, 1, 4, 7, 2, 4, None)
            local = pool.submit(verifier.verify, 1, [7, 7], 1)
            self.assertEqual(remote.result(4), [7] * 4)
            self.assertEqual(local.result(4), [7, 7])

    def test_corruption_and_misrouted_admission(self):
        source = io.BytesIO()
        send(source, {}, b"payload")
        buf = source.getvalue()
        for bad in [buf[:-1], buf[:-1] + b"x"]:
            with self.assertRaisesRegex(ValueError, "checksum"):
                receive(io.BytesIO(bad))
        with loopback("GTGT") as (fabric, _, _):
            with self.assertRaisesRegex(RuntimeError, "invalid prefill handoff"):
                fabric.peer.call("copy", 2, 0, 0, 1, 128)
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                fabric.peer.call(
                    "import",
                    1,
                    2,
                    0,
                    1,
                    128,
                    7,
                    [28, 2, 8, 1, 128],
                    TARGET,
                    data=b"z" * DRAFT_KV,
                )


if __name__ == "__main__":
    unittest.main()
