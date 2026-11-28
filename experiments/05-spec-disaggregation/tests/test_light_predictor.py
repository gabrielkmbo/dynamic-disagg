"""Parity, overlap and request matching for the optional serving controls."""

import asyncio
from argparse import Namespace
from io import StringIO
import json
from random import Random
from threading import Event
import unittest

import numpy as np

from light_predictor import PredictionGate, configure, outcome_kernel
from mixed_serving import TARGET
from physical_serving import placement_check, trace
from ssd import LOOKAHEAD, predict_outcome
from .test_mixed_serving import loopback


class Predictor(unittest.TestCase):
    def test_device_policy_matches_cpu(self):
        rng = Random(2711)
        cap = 64
        for depth in (1, 2, 4, 8):
            ix = [np.arange(n, dtype=np.int32) for n in (cap, depth + 1, LOOKAHEAD)]
            for _ in range(200):
                vocab = rng.randrange(1, 6)
                n = rng.randrange(1, cap - depth + 1)
                history = [rng.randrange(vocab) for _ in range(n)]
                proposal = [rng.randrange(vocab) for _ in range(depth)]
                tokens = np.zeros(cap + LOOKAHEAD + 3, dtype=np.int32)
                tokens[: n + depth] = history + proposal
                accepted, token, calls = outcome_kernel(np, tokens, n, *ix).tolist()
                self.assertEqual(
                    ((accepted, token) if accepted >= 0 else None, calls),
                    predict_outcome(history, proposal),
                )

    def test_late_lookup_never_blocks_target_or_starts_a_second_lookup(self):
        async def exercise():
            started, release = Event(), Event()

            def slow(history, proposal):
                started.set()
                if not release.wait(3):
                    raise AssertionError("target waited on a stale lookup")
                return predict_outcome(history, proposal)

            gate = PredictionGate(slow)
            decision = asyncio.get_running_loop().create_future()
            first = asyncio.create_task(gate.try_before(decision, [2] * 12, [2] * 2))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            decision.set_result(None)
            self.assertEqual(await asyncio.wait_for(first, 1), (None, "late"))
            self.assertEqual(await gate.try_before(decision, [], []), (None, "busy"))
            release.set()
            await gate.finish()
            undecided = asyncio.get_running_loop().create_future()
            self.assertEqual(
                await gate.try_before(undecided, [2] * 12, [2] * 2), ((2, 2), "ready")
            )
            await gate.finish()

        asyncio.run(exercise())

    def test_other_hosts_cpu_reuses_the_existing_four_chip_connection(self):
        with loopback("GTGT") as (fabric, _, _):
            args = Namespace(
                slots="GTGT",
                depth=2,
                modes=["ssd"],
                light_device="peer-cpu",
                light_peer=None,
                light_chip=0,
            )
            with configure(fabric, args, 64, "tpu", fabric.peer):
                self.assertEqual(
                    fabric.light([1] * 12, [1, 1]), predict_outcome([1] * 12, [1, 1])
                )
                self.assertEqual(fabric.light_metadata["accelerator_count"], 4)
                self.assertEqual(fabric.light_metadata["light_device"], "peer-cpu")
                self.assertEqual(
                    fabric.light_metadata["light_transport"], "existing-role-pipe"
                )
                self.assertIn("hostname", fabric.light_metadata["light_worker"])

    def test_mixed_ar_skips_the_draft_and_checks_the_matching_prefill(self):
        # Direct alternates P0 GPU and P1 TPU; the verifier is on TPU.
        with loopback("GTTT", "direct") as (fabric, workers, _):
            args = Namespace(
                depth=2,
                modes=["ar", "sd", "ssd"],
                slots="GTTT",
                light_device="cpu",
                light_chip=0,
                light_peer=None,
            )
            refs = [
                dict(
                    rid=i,
                    seed=1234 + i,
                    workload="C",
                    target_revision=TARGET,
                    prompt_ids=[7] * 3,
                    token_ids=[7] * 15,
                )
                for i in range(2)
            ]
            fabric.placement_controls, fabric.require_placement = {}, False
            out = StringIO()
            with configure(fabric, args, 64, "tpu"):
                for mode in args.modes:
                    asyncio.run(
                        trace(
                            fabric,
                            fabric.roles,
                            "direct",
                            mode,
                            args.slots,
                            refs,
                            dict(rate=1e8, seed=1234),
                            64,
                            out,
                        )
                    )
            rows = [json.loads(line) for line in out.getvalue().splitlines()]
            for r in rows:
                self.assertTrue(r["matches_reference"] and r["matches_placement_ar"])
                self.assertEqual(r["target_prefill_hardware"], args.slots[r["rid"]])
                self.assertEqual(r["verifier_hardware"], "T")
                if r["mode"] == "ar":
                    self.assertEqual(
                        (r["proposed"], r["draft_prefill_ms"], r["draft_kv_bytes"]),
                        (0, 0, 0),
                    )
                    self.assertEqual(r["role_chip_ids"][1:3], [None, None])
                elif r["mode"] == "ssd":
                    self.assertEqual(r["light_device"], "cpu")
                    self.assertGreater(sum(r["light_lookup_status"].values()), 0)
            self.assertTrue(all(w.owner is None for w in workers))
            candidate = rows[-1]
            with self.assertRaisesRegex(ValueError, "missing placement"):
                placement_check(fabric.placement_controls, dict(candidate, rid=4), True)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                placement_check(
                    fabric.placement_controls, dict(candidate, token_ids=[7]), True
                )
            altered = dict(candidate, token_ids=[8] + candidate["token_ids"][1:])
            self.assertEqual(
                placement_check(fabric.placement_controls, altered, True)[
                    "placement_ar_first_difference"
                ],
                0,
            )
            with self.assertRaisesRegex(ValueError, "revision or output length"):
                placement_check(
                    fabric.placement_controls, dict(candidate, seed=9999), True
                )


if __name__ == "__main__":
    unittest.main()
