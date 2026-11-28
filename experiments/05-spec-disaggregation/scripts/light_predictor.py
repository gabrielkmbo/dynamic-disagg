"""Prefix-causal trigram outcome prediction on the host, CUDA or TPU.

An outcome is (accepted draft tokens, target correction or bonus). Only the
committed history and current draft candidates are inputs. Both accelerator
paths run the complete selection on device and return three small integers.
"""

import argparse
import asyncio
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
from random import Random
import shlex
import socket
import subprocess
import sys

import numpy as np

from ssd import LOOKAHEAD, predict_outcome


def outcome_kernel(xp, tokens, length, starts, query, offsets):
    """Evaluate each reachable query position, then follow the CPU policy's chain."""
    depth = query.shape[0] - 1
    ends = length + query
    # At query q, earlier accepted candidates have extended history by q tokens.
    match = starts[None, :] <= ends[:, None] - 4
    for i in range(3):
        match = match & (tokens[starts + i] == tokens[ends[:, None] - 3 + i])
    latest = xp.amax(xp.where(match, starts, -1), -1)
    found = latest >= 0
    src = xp.where(found, latest + 3, 0)
    count = xp.minimum(ends - src, offsets[-1] + 1)
    guesses = tokens[src[:, None] + offsets]
    positions = query[:, None] + offsets
    disagree = guesses != tokens[length + positions]
    stop = (offsets[None, :] < count[:, None]) & (
        (positions == depth) | ((positions < depth) & disagree)
    )
    sentinel = LOOKAHEAD
    offset = xp.amin(xp.where(stop, offsets, sentinel), -1)
    result = offset < sentinel
    accept = query + offset
    bonus = tokens[src + offset]
    following = xp.minimum(query + count, query[-1])

    q = query[:1] * 0
    accepted, token, calls, active = q - 1, q - 1, q, q == 0
    for _ in range(depth + 1):
        calls = calls + active
        decided = active & found[q] & result[q]
        accepted = xp.where(decided, accept[q], accepted)
        token = xp.where(decided, bonus[q], token)
        active = active & found[q] & ~result[q]
        q = xp.where(active, following[q], 0)
    return xp.stack((accepted[0], token[0], calls[0]))


class AcceleratorPredictor:
    def __init__(self, hardware, chip, capacity, depth):
        self.capacity, self.depth = capacity, depth
        if hardware == "gpu":
            import torch

            self.device = torch.device("cuda", chip)
            self.upload = partial(torch.as_tensor, device=self.device)
            self.run = torch.compile(partial(outcome_kernel, torch), fullgraph=True)
            self.download = lambda out: out.tolist()
        else:
            import jax
            import jax.numpy as jnp

            self.device = jax.local_devices(backend="tpu")[chip]
            self.upload = lambda x: jax.device_put(x, self.device)
            self.run = jax.jit(partial(outcome_kernel, jnp))
            self.download = lambda out: np.asarray(out).tolist()
        self.indices = tuple(
            self.upload(np.arange(n, dtype=np.int32))
            for n in (capacity, depth + 1, LOOKAHEAD)
        )
        self.info = {"hardware": hardware, "device": str(self.device), "chip": chip}

    def __call__(self, history, candidates):
        if len(candidates) != self.depth or len(history) + self.depth > self.capacity:
            raise ValueError("lookup query exceeds its configured depth or capacity")
        # End padding bounds every gather, including masked candidates and lookahead.
        tokens = np.zeros(self.capacity + LOOKAHEAD + 3, dtype=np.int32)
        data = history + candidates
        tokens[: len(data)] = data
        output = self.run(
            self.upload(tokens), self.upload(np.int32(len(history))), *self.indices
        )
        n, token, calls = self.download(output)
        return ((n, token) if n >= 0 else None), calls


class CPUPredictor:
    info = {"hardware": "cpu", "device": "host CPU", "hostname": socket.gethostname()}
    __call__ = staticmethod(predict_outcome)


def build(device, chip, capacity, depth):
    return (
        CPUPredictor()
        if device == "cpu"
        else AcceleratorPredictor(device, chip, capacity, depth)
    )


class PredictionGate:
    """Permit one lookup in flight. When verification wins, continue decoding."""

    def __init__(self, lookup):
        self.lookup, self.pending = lookup, None

    async def try_before(self, decision, history, candidates):
        if self.pending is not None:
            if not self.pending.done():
                return None, "busy"
            self.pending.result()  # surface any background failure
        self.pending = asyncio.create_task(
            asyncio.to_thread(self.lookup, history, candidates)
        )
        done, _ = await asyncio.wait(
            (decision, self.pending), return_when=asyncio.FIRST_COMPLETED
        )
        if decision in done or decision.done():
            return None, "late"
        prediction, _ = self.pending.result()
        return prediction, "ready"

    async def finish(self):
        if self.pending is not None:
            await self.pending


class CommandPredictor:
    """One long-lived point-to-point pipe, carrying the actual history and proposal."""

    def __init__(self, cmd, device, chip, capacity, depth):
        self.p = subprocess.Popen(
            [
                *shlex.split(cmd),
                "--serve",
                "--device",
                device,
                "--chip",
                str(chip),
                "--capacity",
                str(capacity),
                "--depth",
                str(depth),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.info = self.read()
        if self.info["hardware"] != device:
            self.close()
            raise ValueError("predictor answered with unexpected hardware")

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"predictor exited with code {self.p.poll()}")
        return json.loads(line)

    def __call__(self, history, proposal):
        self.p.stdin.write(
            json.dumps([history, proposal], separators=(",", ":")) + "\n"
        )
        self.p.stdin.flush()
        result, n = self.read()
        return (tuple(result) if result is not None else None), n

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("remote predictor failed")
        self.p.stdout.close()


def add_options(parser):
    parser.add_argument("--depth", default=4, type=int)
    parser.add_argument(
        "--profile-rounds", action="store_true",
        help="record per-stage clocks, target decisions and remote role service times",
    )
    parser.add_argument(
        "--placement-ar",
        action="append",
        type=Path,
        default=[],
        help="compare each result to a measured AR JSONL on its prefill and verifier hardware",
    )
    parser.add_argument(
        "--light-device",
        choices=("cpu", "peer-cpu", "gpu", "tpu"),
        help="measure SSD prediction on the coordinating CPU, peer CPU, CUDA or TPU",
    )
    parser.add_argument("--light-chip", default=0, type=int)
    parser.add_argument(
        "--light-peer",
        help="remote command ending in light_predictor.py; one persistent pipe",
    )


@contextmanager
def configure(fabric, args, cap, local_hw, peer=None):
    fabric.depth = args.depth
    fabric.profile_rounds = getattr(args, "profile_rounds", False)
    fabric.ar_only = set(args.modes) == {"ar"}
    if args.depth < 1 or args.depth + 1 >= cap:
        raise ValueError("draft depth must fit the cache with a bonus token")
    if not 0 <= args.light_chip < 4:
        raise ValueError("light chip must be a physical slot index in 0..3")
    if args.light_device == "cpu" and args.light_peer:
        raise ValueError("CPU control runs on the coordinator")
    if not args.light_device:
        if args.light_peer:
            raise ValueError("--light-peer requires --light-device")
        yield
        return
    placement = args.light_device
    device = "cpu" if placement == "peer-cpu" else placement
    if placement == "peer-cpu" and (peer is None or args.light_peer):
        raise ValueError("peer-cpu uses the existing mixed serving connection")
    resident = [
        i for i, s in enumerate(args.slots) if s == ("G" if device == "gpu" else "T")
    ]
    if args.light_peer:
        lookup = CommandPredictor(
            args.light_peer, device, args.light_chip, cap, args.depth
        )
        transport = "command-stdio"
    elif placement == "cpu" or placement == local_hw:
        lookup = build(device, args.light_chip, cap, args.depth)
        transport = "local"
    else:
        if peer is None:
            raise ValueError("predictor on a different host requires --light-peer")
        info, _ = peer.call("light-init", device, args.light_chip, cap, args.depth)

        def lookup(history, proposal):
            (pred, n), _ = peer.call("light-query", history, proposal)
            return (tuple(pred) if pred is not None else None), n

        lookup.info = info
        transport = "existing-role-pipe"
    # Verify actual returned outcomes once outside timing, including repeats
    # which require a new query, and preserve the remote device identity.
    try:
        cases = [
            ([1, 2, 3, 4, 1, 2, 3], [17] * args.depth),
            ([5] * 15, [5] * args.depth),
            (list(range(16)), [9] * args.depth),
        ]
        for h, p in cases:
            h = h[: cap - args.depth]
            if lookup(h, p) != predict_outcome(h, p):
                raise ValueError("predictor disagrees with reference during warmup")
        fabric.light = lookup
        shared = device != "cpu" and args.light_chip in resident and not args.light_peer
        fabric.light_metadata = dict(
            light_device=placement,
            light_worker=lookup.info,
            light_transport=transport,
            light_query_payload="full committed prefix and current proposal",
            predictor_shares_slot=(args.light_chip if shared else None),
            accelerator_count=4 + int(device != "cpu" and not shared),
        )
        yield
    finally:
        if isinstance(lookup, CommandPredictor):
            lookup.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--serve", action="store_true")
    command.add_argument(
        "--check",
        action="store_true",
        help="check actual placement against reference outcomes",
    )
    parser.add_argument("--device", required=True, choices=("cpu", "gpu", "tpu"))
    parser.add_argument("--chip", type=int, default=0)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    args = parser.parse_args()
    predictor = build(args.device, args.chip, args.capacity, args.depth)
    if args.check:
        rng = Random(1234)
        nonempty = 0
        for i in range(27):
            period = [rng.randrange(4) for _ in range(1 + i % 5)]
            history = (period * (16 + i))[: args.capacity - args.depth]
            prefix = (period * (args.depth + 1))[: args.depth]
            if i % 2:
                prefix[-1] = 99
            answer = predictor(history, prefix)
            if answer != predict_outcome(history, prefix):
                raise ValueError(f"physical predictor parity failed at case {i}")
            nonempty += answer[0] is not None
        print(
            json.dumps(
                dict(**predictor.info, depth=args.depth, cases=27, nonempty=nonempty)
            )
        )
        return
    print(json.dumps(predictor.info), flush=True)
    for line in sys.stdin:
        print(json.dumps(predictor(*json.loads(line))), flush=True)


if __name__ == "__main__":
    main()
