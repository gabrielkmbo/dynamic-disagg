"""Merge rules of the calculator, on hand-built measurements.

    python -m unittest sim.test_calc

Durations are round numbers so every expected time can be worked out by hand.
"""

import argparse
import io
import json
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.jan_workload import add_trace_arguments, apply_workload
from sim.calc import load_workload, main, merge, trace_hash
from system.controller import arrival_times
from system.metrics import load_run

PREFILL, PACK, STEP, ADMIT, EVICT, XFER = 10.0, 1.0, 2.0, 0.5, 0.25, 3.0


def prefill_cost(n, prefill_s=PREFILL):
    return {rid: (prefill_s, PACK) for rid in range(n)}


def decode_cost(max_slots, step=lambda b: STEP):
    cost = {}
    for b in range(1, max_slots + 1):
        cost["step", b] = step(b)
        cost["admit", b - 1] = ADMIT
        cost["evict", b] = EVICT
    return cost


def run(arrivals, output_len=3, n_prefill=1, n_decode=1, max_slots=4, max_pending=16,
        xfer=lambda p, d, n: XFER, step=lambda b: STEP):
    n = len(arrivals)
    trace = [{"prompt_len": 100, "output_len": output_len}] * n
    return merge(trace, arrivals, [prefill_cost(n)] * n_prefill,
                 [decode_cost(max_slots, step)] * n_decode, xfer, max_slots, max_pending)


class OneRequest(unittest.TestCase):
    def test_timeline(self):
        (r,) = run([5.0])
        self.assertEqual((r.prefill_start_t, r.prefill_end_t), (5.0, 15.0))
        self.assertEqual(r.transfer_start_t, 16.0)          # after packing
        self.assertEqual(r.transfer_end_t, 19.0)            # idle decoder: posted at once
        self.assertEqual(r.admit_t, 19.5)
        self.assertEqual(r.token_times, [15.0, 21.5, 23.5])  # first token is prefill's
        self.assertEqual(r.done_t, 23.75)
        self.assertEqual(r.ttft, 10.0)
        self.assertEqual(r.tpot, (23.5 - 15.0) / 2)

    def test_one_token_request_ends_on_prefill(self):
        (r,) = run([0.0], output_len=1)
        self.assertEqual((r.done_t, r.decode_rank, r.token_times), (10.0, -1, [10.0]))


class SharedLink(unittest.TestCase):
    def test_two_receivers_share_serialization_but_overlap_propagation(self):
        trace = [{"prompt_len": 100, "output_len": 2}] * 2
        free = 0.
        def reserve(_, decoder, tokens, posted):
            nonlocal free
            self.assertEqual(tokens, 100)
            free = max(free, posted) + 3.
            return free + 7.
        result = merge(trace, [0., 0.], [prefill_cost(2)]*2, [decode_cost(1)]*2,
                       lambda *_: 0., 1, transfer_done=reserve)
        self.assertEqual([r.transfer_end_t for r in result], [21., 24.])
        self.assertEqual([r.ttft for r in result], [10., 10.])


class Prefill(unittest.TestCase):
    def test_requests_queue_in_arrival_order(self):
        a, b = run([0.0, 1.0])
        self.assertEqual(a.transfer_start_t, 11.0)
        self.assertEqual(b.prefill_start_t, 11.0)           # after a's pack, not its prefill

    def test_round_robin_over_workers(self):
        recs = run([0.0, 0.0, 0.0, 0.0], n_prefill=2, n_decode=3)
        self.assertEqual([r.prefill_rank for r in recs], [0, 1, 0, 1])
        self.assertEqual([r.decode_rank for r in recs], [0, 1, 2, 0])
        self.assertEqual([r.prefill_start_t for r in recs], [0.0, 0.0, 11.0, 11.0])

    def test_stalls_at_the_pending_send_cap(self):
        # One decode slot, long generation: the second send cannot start until
        # the first request leaves the decoder, and the cap of one holds the
        # third prefill until that second transfer completes.
        a, b, c = run([0.0, 0.0, 0.0], output_len=11, max_slots=1, max_pending=1)
        self.assertEqual(b.prefill_start_t, 14.0)           # a's transfer done at 11 + 3
        self.assertEqual(a.done_t, 14.5 + 10 * STEP + EVICT)
        posted = a.done_t                                   # slot free, receive posted
        self.assertEqual(c.prefill_start_t, posted + XFER)
        self.assertEqual(c.ttft, c.prefill_start_t + PREFILL)

    def test_no_stall_below_the_cap(self):
        a, b, c = run([0.0, 0.0, 0.0], output_len=11, max_slots=1, max_pending=2)
        self.assertEqual(c.prefill_start_t, 22.0)


class Decode(unittest.TestCase):
    def test_admission_waits_for_the_step_in_progress(self):
        # a steps every 2 s from 14.5. b is sent at 22, mid-step: its receive is
        # posted at the next loop top (22.5) and completes at 25.5, again
        # mid-step, so it is seen at 26.5 and admitted before the following step.
        a, b = run([0.0, 0.0], output_len=20)
        self.assertEqual(a.admit_t, 14.5)
        self.assertEqual(b.transfer_start_t, 22.0)
        self.assertEqual(b.transfer_end_t, 26.5)
        self.assertEqual(b.admit_t, 27.0)
        self.assertEqual(a.token_times[6:8], [26.5, 29.0])  # the step after pays admit

    def test_receive_is_posted_only_when_a_slot_is_free(self):
        a, b = run([0.0, 0.0], output_len=11, max_slots=1)
        self.assertEqual(b.transfer_start_t, 22.0)          # sent long before
        self.assertEqual(b.transfer_end_t, a.done_t + XFER) # posted when a left
        self.assertEqual(b.admit_t, a.done_t + XFER + ADMIT)

    def test_step_cost_follows_batch_size(self):
        a, b = run([0.0, 0.0], output_len=4, n_prefill=2, step=lambda b: float(b))
        # Both transfers complete together; a is admitted, then b, then they step as 2.
        self.assertEqual((a.admit_t, b.admit_t), (14.5, 15.0))
        self.assertEqual(a.token_times[1:], [17.0, 19.0, 21.0])
        self.assertEqual((a.done_t, b.done_t), (21.25, 21.5))

    def test_unmeasured_batch_size_is_an_error(self):
        cost = decode_cost(1)
        with self.assertRaisesRegex(KeyError, "no measured admit at batch size 1"):
            merge([{"prompt_len": 1, "output_len": 9}] * 2, [0.0, 0.0],
                  [prefill_cost(2)] * 2, [cost], lambda p, d, n: 0.0, max_slots=2)


class Links(unittest.TestCase):
    def test_transfer_time_depends_on_the_pair_and_the_prompt(self):
        seen = []

        def xfer(p, d, n):
            seen.append((p, d, n))
            return 1.0 if p == d else 7.0

        recs = run([0.0, 0.0], n_prefill=2, n_decode=1, xfer=xfer)
        self.assertEqual(sorted(seen), [(0, 0, 100), (1, 0, 100)])
        self.assertEqual(recs[0].transfer_end_t - recs[0].transfer_start_t, 1.0)
        # Receives are posted in handoff order, so worker 1's waits for worker 0's admit.
        self.assertEqual(recs[1].transfer_end_t, 11.0 + 7.0)


class JanWorkloads(unittest.TestCase):
    def resolve(self, name=None, **overrides):
        defaults = dict(trace=None, workload=name, rate=None, rates=None, seed=None,
                        n_requests=None, ttft_slo=None, tpot_slo=None, max_slots=None,
                        max_p2p_channels=None)
        args = argparse.Namespace(**{**defaults, **overrides})
        apply_workload(args, default_trace="chat")
        return args

    def test_committed_workloads_and_arrivals(self):
        # Digests of Jan's committed 400 rows repeated to the agreed run lengths.
        cases = [
            ("A", 576, 900, 5, 170.89009504293116, "0aaf406a3425fba0facc2125eb5418a6d3f399379ccf59256c7339a0bc6c635f"),
            ("B", 1728, 510, 8.5, 443.2340113415808, "fd25e4eb94f9bbb02f5c967b8d1b049fb67ee0a7a40ff4e0a4e3d6a606f234f5"),
            ("C", 1984, 690, 11.5, 508.67756545470723, "1432feebb64ece148f4797ca701725b5f5de78b8902c43f77d2dbfa9f5a59c9b"),
        ]
        for name, isl, count, rate, ttft_ms, digest in cases:
            with self.subTest(workload=name):
                args = self.resolve(name)
                rows = load_workload(args.trace, args.n_requests)
                self.assertEqual((len(rows), args.rate, args.seed), (count, rate, 1234))
                self.assertEqual({(r["prompt_len"], r["output_len"]) for r in rows},
                                 {(isl, 2048 - isl)})
                self.assertEqual(trace_hash(rows), digest)
                self.assertAlmostEqual(args.ttft_slo * 1000, ttft_ms)
                self.assertEqual(args.tpot_slo, .026)
                self.assertEqual((args.max_slots, args.max_p2p_channels), (64, "4"))
                rng = random.Random(1234)
                first = rng.expovariate(rate)
                self.assertEqual(arrival_times(rows[:2], args.rate, args.seed),
                                 [first, first + rng.expovariate(rate)])

    def test_overrides_and_historical_defaults(self):
        overrides = dict(rate=3, n_requests=8, max_slots=2, seed=99,
                         ttft_slo=.4, tpot_slo=.03)
        args = self.resolve("A", **overrides)
        self.assertEqual({k: getattr(args, k) for k in overrides}, overrides)
        sweep = self.resolve("A", rates=[4.0, 6.0])
        self.assertEqual((sweep.rate, sweep.rates, sweep.n_requests), (None, [4, 6], 900))
        old = self.resolve()
        self.assertEqual((old.trace, old.seed, old.rate, old.n_requests),
                         ("chat", 1234, None, None))
        self.assertEqual(self.resolve(trace="extract").trace, "extract")
        parser = argparse.ArgumentParser()
        add_trace_arguments(parser)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--workload", "A", "--trace", "extract"])

    def test_calculator_replays_preset_from_measurement_logs(self):
        row = {"rid": 0, "prompt_len": 1984, "output_len": 64}
        digest = trace_hash([row])
        with TemporaryDirectory() as directory:
            prefill, decode = [Path(directory, name) for name in ("p.jsonl", "d.jsonl")]

            def write_log(path, role, rows):
                header = {"role": role, "trace_sha256": digest, "max_slots": 1}
                path.write_text("\n".join(json.dumps(r) for r in [header, *rows]) + "\n")

            write_log(prefill, "prefill", [{"rid": 0, "prefill_s": .03, "pack_s": .001}])
            write_log(decode, "decode", [{"kind": kind, "b": b, "s": .001}
                                          for kind, b in (("step", 1), ("admit", 0), ("evict", 1))])
            cli = ["sim.calc", "--workload", "C", "--n-requests", "1", "--max-slots", "1",
                   "--prefill", str(prefill), "--decode", str(decode), "--intra", "100", ".05",
                   "--name", "smoke"]
            with patch("sys.argv", cli), patch("sim.calc.RESULTS_DIR", directory), redirect_stdout(io.StringIO()):
                main()
            run = load_run(str(Path(directory, "smoke.jsonl")))
            self.assertEqual(run["config"]["trace_sha256"], digest)
            self.assertEqual((run["summary"]["n_completed"], run["summary"]["tpot_slo"]), (1, .026))
            self.assertEqual(run["records"][0]["arrival_t"], random.Random(1234).expovariate(11.5))
            self.assertEqual(len(run["records"][0]["token_times"]), 64)


if __name__ == "__main__":
    unittest.main()
