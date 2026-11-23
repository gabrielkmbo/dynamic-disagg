"""TPU workers for the simulator: Gabe's JAX engine behind the worker loops.

    python -m sim.tpu --weights CKPT --workers 2:decode:0 3:decode:1 \
        <the driver's arguments: --trace, --n-requests, --max-slots, --sim-*>

Run on the TPU host by scripts/run_cross_host.sh. Each `rank:role:chip` is one
worker thread running system.worker's loop against a TpuEngine, connected to
the controller on the GPU host through the forwarded control port.

TpuEngine gives backends/tpu/engine.py (unmodified) the interface the GPU
Engine has: prefill_batch, admit, decode_step, the slot-batch queries, and the
handoff operations. Decode is continuous batching on a batch fixed at the slot
limit: admission overwrites a free row in place, every row has its own length,
and empty rows are computed and ignored. Every method returns when the chip
has finished. See docs/kv-sim/DESIGN.md, D9 to D11.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends" / "tpu"))
import engine as tpu       # noqa: E402  (Gabe's engine, imported as replay.py does)


@partial(jax.jit, donate_argnums=(0,))
def _write_row(cache, wire, row):
    """Overwrite one row's first positions with a packed cache [L,2,Hkv,seq,D]."""
    seq = wire.shape[-2]
    return tuple(c.at[:, row, :, :seq].set(wire[:, i]) for i, c in enumerate(cache))


class TpuEngine:
    def __init__(self, model, chip, max_slots: int, capacity: int):
        self.model, self.device, self.max_slots = model, chip, max_slots
        self.capacity = tpu.bucket(capacity)
        self.batch = self.kv = self          # one object plays all three parts
        self._cache = None                   # (K, V), each [L, slots, Hkv, capacity, D]
        self._rows: List[Optional[int]] = [None] * max_slots     # rid in each row
        self._len = np.zeros(max_slots, np.int32)
        self._tok = np.zeros(max_slots, np.int32)
        self._left: Dict[int, int] = {}
        self._pool: Dict[int, jax.Array] = {}

    def synchronize(self) -> None:
        pass

    # -- prefill and handoff --------------------------------------------------

    def prefill_batch(self, prompts):
        n = len(prompts[0])
        ids = np.zeros((len(prompts), tpu.bucket(n)), np.int32)
        ids[:, :n] = prompts
        logits, cache = tpu.prefill(self.model, jax.device_put(ids, self.device),
                                    jax.device_put(np.full(len(prompts), n, np.int32),
                                                   self.device))
        first = np.asarray(logits.argmax(-1))
        jax.block_until_ready(cache)
        return [(int(token), (cache, row)) for row, token in enumerate(first)]

    def pack_kv(self, cache, request_id: int, seq_len: int):
        return jax.block_until_ready(tpu.pack(*cache, seq_len))

    def synthetic(self, seq_len: int, device):
        if seq_len not in self._pool:
            with jax.default_device(self.device):
                self._pool[seq_len] = jax.random.normal(
                    jax.random.key(0), (36, 2, tpu.KV_HEADS, seq_len, tpu.D), tpu.BF16)
        return self._pool[seq_len]

    def finish_recv_kv(self, wire, seq_len: int):
        return wire

    # -- decode ---------------------------------------------------------------

    def admit(self, rid: int, wire, first_token: int, max_new: int) -> None:
        if self._cache is None:
            with jax.default_device(self.device):
                shape = (36, self.max_slots, tpu.KV_HEADS, self.capacity, tpu.D)
                self._cache = (jnp.zeros(shape, tpu.BF16), jnp.zeros(shape, tpu.BF16))
        row, seq = self._rows.index(None), wire.shape[-2]
        if seq + max_new > self.capacity:
            raise ValueError("request exceeds the decode batch's capacity")
        self._cache = jax.block_until_ready(_write_row(self._cache, wire, row))
        self._rows[row], self._len[row], self._tok[row] = rid, seq, first_token
        self._left[rid] = max_new - 1

    def decode_step(self) -> Dict[int, int]:
        logits, self._cache = tpu.decode(
            self.model, jax.device_put(self._tok, self.device), self._len, self._cache)
        tokens = np.asarray(logits.argmax(-1))
        out = {}
        for row, rid in enumerate(self._rows):
            if rid is not None:
                self._len[row] += 1
                self._tok[row] = out[rid] = int(tokens[row])
                self._left[rid] -= 1
        return out

    def __len__(self) -> int:
        return len(self._left)

    @property
    def is_empty(self) -> bool:
        return not self._left

    def rids(self) -> List[int]:
        return list(self._left)

    def finished(self) -> List[int]:
        return [rid for rid, left in self._left.items() if left == 0]

    def evict(self, rid: int) -> None:
        row = self._rows.index(rid)
        self._rows[row], self._len[row], self._tok[row] = None, 0, 0
        del self._left[rid]

    # -- compile before timing ------------------------------------------------

    def warmup(self, role: str, prompt_lens) -> None:
        """Run each shape twice. JAX compiles on first use, and again the first
        time decode is given buffers that an earlier step returned."""
        for n in 2 * sorted(set(prompt_lens)):
            if role == "prefill":
                (_, cache), = self.prefill_batch([[1] * n])
                self.pack_kv(cache, -1, n)
            else:
                self.admit(-1, self.synthetic(n, self.device), 0, 3)
                self.decode_step()
                self.decode_step()
                self.evict(-1)


def load_models(weights, chips):
    """The model on each chip, loaded once and copied (as replay.py does)."""
    first = tpu.load_model(weights, chips[0])
    return [first] + [jax.block_until_ready(jax.device_put(first, c)) for c in chips[1:]]


def main() -> None:
    from scripts.jan_workload import add_trace_arguments, apply_workload
    from scripts.run_experiment import load_max_slots
    from sim.calc import load_workload
    from sim.link import Link, SimConfig
    from system.worker import run_worker

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, required=True)
    add_trace_arguments(ap)
    ap.add_argument("--n-requests", type=int)
    ap.add_argument("--max-slots", type=int, default=None)
    ap.add_argument("--workers", nargs="+", required=True, metavar="RANK:ROLE:CHIP")
    ap.add_argument("--sim-intra", type=float, nargs=2, required=True)
    ap.add_argument("--sim-inter", type=float, nargs=2)
    ap.add_argument("--sim-lag-ms", type=float, default=40.0)
    ap.add_argument("--sim-lead-ms", type=float, default=100.0)
    args, _ = ap.parse_known_args()      # the launcher passes the driver's arguments too
    apply_workload(args)

    workers = [(int(rank), role, int(chip)) for rank, role, chip in
               (w.split(":") for w in args.workers)]
    trace = load_workload(args.trace, args.n_requests)
    capacity = max(r["prompt_len"] + r["output_len"] for r in trace)
    intra, inter = (Link(gbps, ms / 1e3) for gbps, ms in
                    (args.sim_intra, args.sim_inter or args.sim_intra))
    # Every rank here is "remote" from the GPU host's point of view.
    sim = SimConfig(intra, inter, args.sim_lag_ms / 1e3, args.sim_lead_ms / 1e3,
                    {rank: "remote" for rank, _, _ in workers})

    chips = jax.devices("tpu")
    used = sorted({chip for _, _, chip in workers})
    models = dict(zip(used, load_models(args.weights, [chips[c] for c in used])))
    threads = []
    for rank, role, chip in workers:
        engine = TpuEngine(models[chip], chips[chip], load_max_slots(args), capacity)
        engine.warmup(role, [r["prompt_len"] for r in trace])
        threads.append(threading.Thread(
            target=run_worker, args=(rank, role, chips[chip], engine.max_slots),
            kwargs={"engine": engine, "sim": sim}))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
