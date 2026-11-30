"""CPU tests for experiment 6b (copied from experiment 6's; workload-experiments.md, "Experiment 6" step 1 and
"Experiment 6b" Gates). No GPU: gloo, CPU tensors and a fake engine that implements only what the worker loops call.

    OMP_NUM_THREADS=1 nice -n 19 python experiments/06b-multiturn-shapes/test_cpu.py            # every shape
    MT_SHAPES="mtA" OMP_NUM_THREADS=1 nice -n 19 python experiments/06b-multiturn-shapes/test_cpu.py

Tests 3 and 4 run once per shape in MT_SHAPES (default: all four); 0 checks the ladder.

Ports: controller MT_CONTROL_PORT (29710), gloo MT_MASTER_PORT (29720).

0. ladder: the 6b ladder brackets and bisects simulated series, and skips rates that rounding repeats;
1. conversations: lengths and per-policy prefill counts match the spec's tables for every shape;
2. kvstore: the budget holds, LRU goes first, counters and memory sampling;
3. controller with fake workers (threads): think-time chaining, routing, KV_RETURN relay, early stop;
4. a 4-process gloo run with a fake engine of every (layout, policy), 20 conversations (plus a 10-conversation
   rung, so the ladder and analyze.py have two rates). The fake engine writes KV that encodes (conversation,
   position, layer, K/V, head) and checks every cache it is given, so KV contents must round-trip exactly
   through pack, send, extract, return and store. Forced store misses (budget 0) must fall back to full
   prefill. analyze.py then draws the four figures from these records.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MT_CONTROL_PORT", "29710")
os.environ.setdefault("MT_MASTER_PORT", "29720")
assert os.environ["MT_CONTROL_PORT"] not in ("29610", "29620")
assert os.environ["MT_MASTER_PORT"] not in ("29610", "29620")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

from transformers.cache_utils import DynamicCache  # noqa: E402

import conversations as cv  # noqa: E402
from controller_mt import MultiTurnController  # noqa: E402
from kvstore import KVStore, Sampler  # noqa: E402
from system.comms import ControlClient  # noqa: E402
from constants import CONTROLLER_HOST  # noqa: E402
import ladder  # noqa: E402
import run  # noqa: E402
from worker_mt import Link  # noqa: E402

LAYERS, HEADS, DIM, SLOTS = 2, 2, 8, 64
TIGHT = 1_000_000   # bytes; a 2048-token history is 262,144 here (128 B per token)
DT = torch.bfloat16
PORT = int(os.environ["MT_CONTROL_PORT"])
SCRATCH = Path(os.environ.get("MT_SCRATCH", HERE / ".scratch"))


# ---------------------------------------------------------------------------
# 1-2. conversations and kvstore
# ---------------------------------------------------------------------------

# The design doc's table: prompt lengths per turn, BF and PK prefill on turns 2-4, final context.
TABLE = {"mtA": ([384, 816, 1248, 1680], 65, 432, 2048), "mtB": ([1536, 1680, 1824, 1968], 65, 144, 2048),
         "mtC": ([1792, 1872, 1952, 2032], 65, 80, 2048), "orig": ([640, 960, 1280, 1600], 129, 320, 1792)}
SHAPES = os.environ.get("MT_SHAPES", " ".join(TABLE)).split()


def test_ladder():
    def sim(center, true, given=None, known=None):
        att = dict(known or {})
        while (r := ladder.walk(center, att, given)[0]) is not None:
            assert r not in att
            att[r] = 100.0 if r <= true else 40.0
        return att, ladder.walk(center, att, given)[1:]
    att, (P, F) = sim(5.0, 6.3)        # up: 5, 6, 7 bracket; bisect 6.5 then 6.2
    assert list(att) == [5.0, 6.0, 7.0, 6.5, 6.2] and (P, F) == (6.2, 6.5)
    att, (P, F) = sim(5.0, 3.1)        # down: 5, 4, 3 bracket; bisect 3.5 then 3.2
    assert list(att) == [5.0, 4.0, 3.0, 3.5, 3.2] and (P, F) == (3.0, 3.2)
    assert sim(5.0, 0.5)[1] == (None, 2.0)       # fails down to 0.4 x center: unbracketed below
    assert sim(5.0, 99.0)[1] == (10.0, None)     # passes up to 2.0 x center: unbracketed above
    att, (P, F) = sim(1.0, 1.04)       # 0.2-step rungs and bisections that round onto tested rates are skipped
    assert len(att) == len(set(att)) and P <= 1.04 < F
    att, (P, F) = sim(3.9, 4.4, given=(3.9, 5.2), known={3.9: 95.7, 5.2: 6.0})   # orig: bisection only
    assert sorted(set(att) - {3.9, 5.2}) == [4.2, 4.5] and (P, F) == (4.2, 4.5)
    assert abs(ladder.crossing({4.0: 100.0, 5.0: 80.0}, 4.0, 5.0) - 4.5) < 1e-9


def test_conversations():
    for shape, (prompts, bf, pk, final) in TABLE.items():
        cv.set_shape(shape)
        first = prompts[0]
        assert [cv.prompt_len(t) for t in range(4)] == prompts, shape
        assert cv.prompt_len(3) + cv.OUT == final <= 2048, shape
        assert [cv.prefill_len("R", t) for t in range(4)] == prompts
        assert [cv.prefill_len("BF", t) for t in range(4)] == [first, bf, bf, bf], shape
        assert [cv.prefill_len("PK", t) for t in range(4)] == [first, pk, pk, pk], shape
        assert [cv.cached_len("BF", t) for t in range(1, 4)] == [p - bf for p in prompts[1:]]
        assert [cv.cached_len("PK", t) for t in range(1, 4)] == prompts[:3]
        assert all(cv.prefill_len(p, t, hit=False) == cv.prompt_len(t) for p in cv.POLICIES for t in range(4))
        c1 = cv.cached_len("BF", 1)
        assert cv.tokens(3, 0, final)[c1:prompts[1]] == cv.tokens(3, c1, prompts[1]) and len(cv.tokens(3, 0, final)) == final
    convs = cv.conversations(0.5)
    assert len(convs) == 120 and convs == cv.conversations(0.5)
    assert all(len(c["think_s"]) == 3 for c in convs)
    assert cv.conversations(1.0)[0]["think_s"] == convs[0]["think_s"]   # think RNG independent of the rate
    thinks = [t for c in cv.conversations(10.0) for t in c["think_s"]]
    assert abs(sum(thinks) / len(thinks) - 3.0) < 0.1
    for shape, (first, user, out) in cv.SHAPES.items():   # each mt shape holds exactly one request of A/B/C
        isl, osl = first + 3 * user, 4 * out
        assert shape == "orig" or (isl, osl) == {"mtA": (576, 1472), "mtB": (1728, 320), "mtC": (1984, 64)}[shape]


def test_kvstore():
    s = KVStore(budget=100)
    assert s.put("a", 1, 40) and s.put("b", 2, 40)
    assert s.get("a") == 1                         # refreshes a: b is now least recently used
    assert s.put("c", 3, 40) and s.used == 80      # evicts b
    assert list(s.items) == ["a", "c"] and s.evictions == 1
    assert s.get("b") is None and s.misses == 1
    assert not s.put("big", 4, 101) and s.rejected == 1 and s.used == 80
    assert s.take("a") == 1 and "a" not in s.items and s.used == 40
    s.put("c", 3, 90)                              # replacing an entry counts its new size only
    assert s.used == 90 and s.evictions == 1
    s.drop("c")
    assert s.used == 0 and s.stats()["hits"] == 2
    for budget in (0, 1):
        z = KVStore(budget)
        assert not z.put("x", 0, 10) and z.get("x") is None
    # The budget covers stored + reserved (in-flight) bytes: reserving evicts LRU stored entries first.
    r = KVStore(budget=100)
    r.put("a", 1, 30), r.put("b", 2, 30), r.put("c", 3, 30)
    assert r.reserve(20) and list(r.items) == ["b", "c"] and r.evictions == 1 and r.inflight == 20
    assert r.reserve(50) and list(r.items) == ["c"] and r.inflight == 70 and r.evictions == 2
    assert not r.reserve(40) and r.inflight == 70          # cannot fit even when empty: caller waits
    assert not r.put("d", 4, 40) and r.rejected == 1      # nor can a stored entry
    assert r.reserve(40, force=True) and r.inflight == 110  # a committed receive is always reserved
    r.release(110)
    assert r.reserve(500) and r.inflight == 500             # nothing else reserved: waiting could not help
    r.release(500)
    assert r.put("e", 5, 60) and r.reserve(30) and r.used == 60
    assert r.reserve(20) and r.used == 0 and r.evictions == 4      # e goes so the buffer fits
    assert r.peak_reserved == 500 and r.stats()["inflight_left"] == 50
    sm = Sampler(period=0.1)
    assert sm.due(5.0)
    sm.add(5.0, 10, 20, 30)
    assert not sm.due(5.05) and sm.due(5.1)
    sm.add(5.1, 30, 0, 0)
    m = sm.summary()
    assert (m["active_peak"], m["active_mean"], m["stored_peak"], m["total_peak"], m["n_samples"]) == (30, 20, 20, 60, 2)


# ---------------------------------------------------------------------------
# 3. controller with fake workers
# ---------------------------------------------------------------------------

def _fake_rank(rank, role, policy, slow_ttft, seen):
    """Answers like the real loops, instantly: HANDOFF/ADMITTED, OUT token times, DONE, KV_RETURN/RET_DONE."""
    client = ControlClient(CONTROLLER_HOST, PORT, rank)
    client.send({"type": "READY", "rank": rank, "role": role})
    while True:
        for m in client.drain():
            seen.append((rank, m))
            if m["type"] == "SHUTDOWN":
                return client.close()
            now = time.time()
            if m["type"] == "REQ_META":
                hit = None if policy == "R" or m["turn"] == 0 else True
                times = dict(prefill_start_t=now, prefill_end_t=m["arrival_t"] + (5.0 if slow_ttft else 0.01),
                             prefilled=cv.prefill_len(policy, m["turn"], bool(hit)), hit=hit)
                if role == "mixed":
                    client.send(dict(type="ADMITTED", rid=m["rid"], admit_t=now, decode_rank=rank, **times))
                    m = dict(m, src_rank=rank, **times)
                else:
                    client.send(dict(m, type="HANDOFF", src_rank=rank, seq_len=m["prompt_len"], first_token=1,
                                     **times))
                    continue
            if m["type"] in ("HANDOFF", "REQ_META"):
                if role == "decode":
                    client.send({"type": "ADMITTED", "rid": m["rid"], "admit_t": now, "decode_rank": rank,
                                 "transfer_end_t": now})
                if policy == "BF" and not m["last"] and role == "decode":
                    client.send({"type": "KV_RETURN", "rid": m["rid"], "conv": m["conv"], "turn": m["turn"],
                                 "seq_len": m["seq_len"] + cv.OUT - 1, "src_rank": rank, "dst_rank": m["home"],
                                 "ret_start_t": now})
                t = m["prefill_end_t"]
                client.send({"type": "DONE", "rid": m["rid"], "decode_rank": rank, "done_t": now,
                             "token_times": [t + 0.001 * i for i in range(cv.OUT)], "tokens": [1] * cv.OUT})
            elif m["type"] == "KV_RETURN":
                client.send({"type": "RET_DONE", "rid": m["rid"], "ret_end_t": now})
        time.sleep(0.001)


def _controller_run(layout, policy, slow_ttft=False, fail_frac=None, n=12):
    p, d = run.LAYOUTS[layout]
    convs = cv.conversations(n / 0.6, duration=0.6, think_mean=0.05)
    ctl = MultiTurnController(convs, policy, p, d, layout == "coloc", {}, PORT, warmup_s=0.1, duration_s=0.6,
                              fail_frac=fail_frac)
    seen = []
    threads = [threading.Thread(target=_fake_rank, args=(r, run.role_of(layout, r), policy, slow_ttft, seen),
                                daemon=True) for r in range(4)]
    for t in threads:
        t.start()
    summary = ctl.run(drain_timeout=20)
    for t in threads:
        t.join(timeout=10)
    return ctl, summary, seen, convs


def test_controller():
    for shape in SHAPES:
        cv.set_shape(shape)
        _test_controller()


def _test_controller():
    for layout, policy in (("2p2d", "BF"), ("2p2d", "R"), ("3p1d", "PK"), ("coloc", "BF")):
        ctl, s, seen, convs = _controller_run(layout, policy)
        recs = ctl.metrics.records
        assert s["n_completed"] == s["n_turns_planned"] == 4 * len(convs) and not s["drain_timed_out"], s
        assert s["attainment_pct"] == 100 and s["conv_all_pass_pct"] == 100
        for c in convs:
            r = [recs[cv.rid(c["conv"], t)] for t in range(4)]
            assert [x.prompt_len for x in r] == [cv.prompt_len(t) for t in range(4)]
            assert r[0].arrival_t == ctl.t0 + c["arrival_s"]
            for t in range(1, 4):   # next turn = previous DONE + think time
                assert abs(r[t].arrival_t - (r[t - 1].done_t + c["think_s"][t - 1])) < 1e-9
            homes = {x.prefill_rank for x in r}
            if layout == "coloc":
                assert homes == {x.decode_rank for x in r} and len(homes) == 1
            elif policy != "R":
                assert len(homes) == 1 and r[0].home_rank in homes
            if policy == "BF" and layout != "coloc":
                assert all(x.ret_end_t >= x.ret_start_t > 0 for x in r[:3]) and r[3].ret_start_t == 0
            assert [x.prefilled for x in r] == [cv.prefill_len(policy, t) for t in range(4)]
            assert r[0].scored == (0.1 <= c["arrival_s"] <= 0.6)
        if layout == "2p2d" and policy == "R":   # P and D both round robin per turn
            order = sorted(recs.values(), key=lambda x: x.dispatch_t)
            assert [x.prefill_rank for x in order[:4]] == [0, 1, 0, 1]
            assert [x.decode_rank for x in order[:4]] == [2, 3, 2, 3]
        rets = [(rank, m) for rank, m in seen if m["type"] == "KV_RETURN"]
        assert all(rank == m["dst_rank"] == recs[m["rid"]].home_rank for rank, m in rets)
        assert bool(rets) == (policy == "BF" and layout != "coloc")
    ctl, s, _, convs = _controller_run("2p2d", "PK", slow_ttft=True, fail_frac=0.1, n=40)
    assert s["early_stopped"] and s["n_dispatched"] < 4 * len(convs) and s["n_completed"] == s["n_dispatched"]
    assert s["attainment_pct"] == 0


# ---------------------------------------------------------------------------
# 4. gloo run of the full protocol with a fake engine
# ---------------------------------------------------------------------------

def encode(tag, start, end):
    """Fake KV for positions [start, end): (layers, 2, heads, n, dim) whose dims spell out the position,
    the conversation tag (its first token), the layer, K/V and the head. Small integers are exact in bf16."""
    n = end - start
    p = torch.arange(start, end)
    t = torch.zeros(LAYERS, 2, HEADS, n, DIM)
    t[..., 0], t[..., 1] = p % 256, p // 256
    t[..., 2], t[..., 3], t[..., 4] = tag % 256, tag // 256 % 256, tag // 65536
    t[..., 5] = torch.arange(LAYERS).view(-1, 1, 1, 1)
    t[..., 6] = torch.arange(2).view(1, -1, 1, 1)
    t[..., 7] = torch.arange(HEADS).view(1, 1, -1, 1)
    return t.to(DT)


def tag_of(kv0):
    """Tag from column 0 of a (2, heads, n, dim) or (layers, 2, heads, n, dim) block."""
    v = kv0.reshape(-1, DIM)[0].float()
    return int(v[2] + 256 * v[3] + 65536 * v[4])


def check(stacked, tag, length, what):
    assert stacked.shape[-2] == length, (what, stacked.shape, length)
    assert torch.equal(stacked, encode(tag, 0, length)), what


def stack(legacy):
    return torch.stack([torch.stack([k[0], v[0]]) for k, v in legacy])


class FakeBatch:
    """The parts of system/fast.py's DecodeBatch the loops use, with the same kv[layer, :, slot, :, :length]
    storage; step() writes each row's encoded KV at its next position, as decode would."""

    def __init__(self):
        self.kv = torch.zeros(LAYERS, 2, SLOTS, HEADS, 2048, DIM, dtype=DT)
        self.requests, self.free, self.max_slots, self.checks = {}, list(reversed(range(SLOTS))), SLOTS, 0

    def __len__(self):
        return len(self.requests)

    @property
    def is_empty(self):
        return not self.requests

    @property
    def has_room(self):
        return bool(self.free)

    def admit(self, rid, legacy, first_token, max_new):
        conv, turn = divmod(rid, cv.TURNS)
        check(stack(legacy), cv.tokens(conv, 0, 1)[0], cv.prompt_len(turn), f"admit rid {rid}")
        self.checks += 1
        slot = self.free.pop()
        length = legacy[0][0].shape[2]
        for layer, (k, v) in enumerate(legacy):
            self.kv[layer, 0, slot, :, :length].copy_(k[0])
            self.kv[layer, 1, slot, :, :length].copy_(v[0])
        self.requests[rid] = [slot, length, first_token, max_new - 1]

    def step(self):
        time.sleep(0.001)
        out = {}
        for rid, row in self.requests.items():
            slot, length = row[0], row[1]
            self.kv[:, :, slot, :, length:length + 1] = encode(tag_of(self.kv[0, :, slot]), length, length + 1)
            row[1] += 1
            row[2] = (row[2] * 31 + length) % 1000
            row[3] -= 1
            out[rid] = row[2]
        return out

    def finished(self):
        return [rid for rid, r in self.requests.items() if r[3] == 0]

    def evict(self, rid):
        if rid in self.requests:
            self.free.append(self.requests.pop(rid)[0])


class FakeEngine:
    device = torch.device("cpu")

    def __init__(self):
        self.batch = FakeBatch()
        self.checks = 0

    def prefill(self, token_ids, cache=None):
        """Appends encoded KV to the cache in place, as Engine.prefill does; a cache it is given must hold
        exactly the encoded history (so a stored or returned KV that is wrong fails here)."""
        start = 0 if cache is None else cache.get_seq_length()
        if cache is None:
            cache, tag = DynamicCache(), token_ids[0]
        else:
            tag = tag_of(cache.key_cache[0][0])
            check(stack(cache.to_legacy_cache()), tag, start, "stored cache")
            self.checks += 1
        new = encode(tag, start, start + len(token_ids))
        for layer in range(LAYERS):
            cache.update(new[layer, 0][None], new[layer, 1][None], layer)
        time.sleep(0.001 + 2e-6 * len(token_ids))
        return 7, cache

    def admit(self, rid, legacy, first_token, max_new):
        self.batch.admit(rid, legacy, first_token, max_new)

    def decode_step(self):
        return self.batch.step()


class ThreadWork:
    """gloo send/recv Work objects complete only inside wait(); a thread waits so is_completed() can be polled
    like NCCL's."""

    def __init__(self, work):
        self.event = threading.Event()
        threading.Thread(target=lambda: (work.wait(), self.event.set()), daemon=True).start()

    def is_completed(self):
        return self.event.is_set()


class GlooLink(Link):
    def send(self, buf, dst, back=False):
        return [ThreadWork(w) for w in super().send(buf, dst, back)]

    def recv(self, length, src, back=False):
        works, buf = super().recv(length, src, back)
        return [ThreadWork(w) for w in works], buf


def plans(shape):
    """Every (layout, policy) at 10 and 20 conversations, then forced misses (store budget 0)."""
    base = dict(stage="cpu", shape=shape, duration_s=3.0, warmup_s=0.5, think_mean_s=0.3, fail_frac=None, budget=1 << 30)
    out = [dict(base, layout=lay, policy=p, rates=[10 / 3, 20 / 3]) for lay in run.LAYOUTS for p in cv.POLICIES]
    out += [dict(base, stage="cpu_miss", layout=lay, policy=p, rates=[20 / 3], budget=0)
            for lay, p in (("2p2d", "BF"), ("3p1d", "PK"), ("coloc", "BF"))]
    # A budget of about five histories: in-flight buffers evict stored KV, prefills wait for sends, D skips returns.
    out += [dict(base, stage="cpu_tight", layout=lay, policy=p, rates=[20 / 3], budget=TIGHT)
            for lay, p in (("2p2d", "BF"), ("1p3d", "PK"), ("coloc", "BF"))]
    return out


def _proc(rank, raw, shape):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ["MT_MASTER_PORT"])
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4)
    ret = dist.new_group([0, 1, 2, 3])
    engine, link = FakeEngine(), GlooLink(ret, LAYERS, HEADS, DIM, DT, torch.device("cpu"))
    for plan in plans(shape):
        # Colocated PK runs as local cache, like colocated BF.
        run.run_ladder(plan, rank, 4, engine, link, plan["budget"], raw, dict(engine="fake"))
    (Path(raw) / f"checks_{rank}.json").write_text(json.dumps(
        dict(prefill=engine.checks, admit=engine.batch.checks, cuda=torch.cuda.is_initialized())))
    dist.barrier()
    dist.destroy_process_group()


def read(path):
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    return lines[0], lines[1:]


def test_gloo_protocol():
    for shape in SHAPES:
        print(f"  shape {shape}")
        _test_gloo_protocol(shape)


def _test_gloo_protocol(shape):
    cv.set_shape(shape)
    SCRATCH.mkdir(exist_ok=True)
    raw = Path(tempfile.mkdtemp(prefix="raw_", dir=SCRATCH))
    t = time.time()
    mp.start_processes(_proc, args=(str(raw), shape), nprocs=4, start_method="spawn")
    print(f"  gloo runs took {time.time() - t:.0f} s")
    checks = [json.loads((raw / f"checks_{r}.json").read_text()) for r in range(4)]
    assert not any(c["cuda"] for c in checks)
    tight_evictions = skipped = 0
    for plan in plans(shape):
        for rate in plan["rates"]:
            tag, _ = run.run_config(plan, rate, {})
            h, recs = read(raw / plan["stage"] / f"{tag}.jsonl")
            s, lay, pol = h["summary"], plan["layout"], plan["policy"]
            local = pol if lay != "coloc" else ("R" if pol == "R" else "BF")
            n = h["config"]["n_conv"]
            assert s["n_completed"] == len(recs) == 4 * n and not s["drain_timed_out"], (tag, s)
            assert all(len(r["tokens"]) == cv.OUT for r in recs), tag
            miss, tight = plan["stage"] == "cpu_miss", plan["stage"] == "cpu_tight"
            for r in recs:
                hit = None if local == "R" or r["turn"] == 0 else not miss
                if r["hit"] is not None and r["hit"] != hit:
                    # BF may miss when the return is still on the wire; only allowed for BF.
                    # Under a tight budget any lookup may miss (evicted for in-flight buffers).
                    assert (tight or (local == "BF" and lay != "coloc" and not miss)) and r["hit"] is False, (tag, r)
                    hit = False
                assert r["hit"] == hit, (tag, r["rid"], r["hit"], hit)
                assert r["prefilled"] == cv.prefill_len(local, r["turn"], bool(hit)), (tag, r["rid"])
            ranks = {x["rank"]: x for x in h["ranks"]}
            assert all(x["memory"]["n_samples"] > 0 for x in ranks.values())
            if lay == "coloc":
                assert s["bytes_fwd"] == s["bytes_ret"] == 0
            else:
                assert s["bytes_fwd"] > 0 and (s["bytes_ret"] == 0 if local != "BF" else miss or tight or s["bytes_ret"] > 0)
                assert all(x["bytes_ret"] == 0 for x in ranks.values() if x["role"] == "prefill")
            if miss:
                assert s["hits"] == 0 and s["misses"] == 3 * n and s["store_hits"] == 0
            if tight:
                tight_evictions += s["store_evictions"]
                skipped += s["returns_skipped"]
                # P ranks reserve before allocating, so stored + in flight never passed the budget.
                assert all(x["store"]["peak_reserved"] <= TIGHT for x in ranks.values() if x["role"] != "decode")
            print(f"  {tag:22s} turns {len(recs):3d} hits {s['hits']:3d} misses {s['misses']:3d} "
                  f"evict {s['store_evictions']:3d} skip {s['returns_skipped']:2d} fwd {s['bytes_fwd'] / 1e6:6.2f} MB ret {s['bytes_ret'] / 1e6:6.2f} MB")
    print(f"  tight budget: {tight_evictions} evictions, {skipped} returns skipped on D")
    assert tight_evictions > 0
    print(f"  KV content checks: prefill {sum(c['prefill'] for c in checks)}, admit {sum(c['admit'] for c in checks)}")
    assert sum(c["admit"] for c in checks) == sum(4 * run.run_config(p, r, {})[1]["n_conv"]
                                                 for p in plans(shape) for r in p["rates"])
    out = raw / "figures"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), "/home/team/jan/overlays/plot"]))
    subprocess.run([sys.executable, str(HERE / "analyze.py"), "--raw", str(raw), "--stages", "cpu",
                    "--out", str(out)], check=True, env=env)
    for name in ("goodput_grid", "attainment_vs_rate", "kv_memory", "kv_traffic"):
        assert (out / shape / f"{name}.png").stat().st_size > 10_000, name
    assert (out / "goodput_vs_shape.png").stat().st_size > 10_000
    assert len((out / "mt6b.csv").read_text().splitlines()) == 1 + 24
    assert all(row.startswith(f"cpu,{shape},") for row in (out / "mt6b.csv").read_text().splitlines()[1:])
    keep = SCRATCH / f"last_cpu_run_{shape}"
    shutil.rmtree(keep, ignore_errors=True)
    raw.rename(keep)
    print(f"  records and figures in {keep}")


if __name__ == "__main__":
    assert not torch.cuda.is_initialized()
    names = sys.argv[1:] or ["test_ladder", "test_conversations", "test_kvstore", "test_controller", "test_gloo_protocol"]
    for name in names:
        t = time.time()
        globals()[name]()
        print(f"PASS {name} ({time.time() - t:.1f} s)", flush=True)
    assert not torch.cuda.is_initialized()
