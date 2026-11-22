"""Merge rules of the calculator, on hand-built measurements.

    python -m unittest sim.test_calc

Durations are round numbers so every expected time can be worked out by hand.
"""

import unittest

from sim.calc import merge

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


if __name__ == "__main__":
    unittest.main()
