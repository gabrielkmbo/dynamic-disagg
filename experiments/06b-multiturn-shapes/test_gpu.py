"""GPU gates for experiment 6b (workload-experiments.md, "Experiment 6b", Gates). Run only when the GPUs are free.

    python experiments/06b-multiturn-shapes/test_gpu.py engine      # scripts.check_engine --engine flash2
    python experiments/06b-multiturn-shapes/test_gpu.py roundtrip   # 2 GPUs, mtA: BF round trip at 2048 final context
    python experiments/06b-multiturn-shapes/test_gpu.py smoke       # 1P3D BF and PK per shape, 60 s (stage.py smoke)
    python experiments/06b-multiturn-shapes/test_gpu.py delta       # 1 GPU: delta vs full prefill timing (informative)

Run with the stage.py environment (EXP_PY, EXP_TORCHRUN, EXP_OVERLAY; PYTHONPATH = repo root + overlay).
Results go to raw/gates/*.json and, for smoke, raw/smoke/ through stage.launch.
"""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
GATES = HERE / "raw" / "gates"

import conversations as cv  # noqa: E402
import stage  # noqa: E402


def save(name, obj):
    GATES.mkdir(parents=True, exist_ok=True)
    (GATES / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(obj, indent=2))


def engine_gate():
    subprocess.run([stage.PY, "-m", "scripts.check_engine", "--engine", "flash2"], cwd=ROOT, env=stage.env(),
                   check=True)


def _setup(mode, device):
    import torch
    os.environ.update(DISAGG_ENGINE="flash2", DISAGG_CHUNK_SIZE="0", DISAGG_PREFILL_BATCH="1", DISAGG_MAX_SEQ="2048")
    from system.engine import Engine
    from system.worker import _warmup
    engine = Engine(mode, device, 64)
    _warmup(engine, mode)
    torch.cuda.synchronize()
    return engine


def _bits(t):
    import torch
    return int(t.contiguous().view(torch.int16).long().sum())


def roundtrip_rank():
    """Rank 0 is P, rank 1 is D (64 slots, so the paged flash2 layout), at shape MT_SHAPE and turn MT_TURN. The
    prompt region must come back bit for bit; the OUT - 1 decode-written columns are reported against a reference
    prefill of the same tokens. On the last turn the context reaches prompt + OUT (2048 for the mt shapes)."""
    import torch
    import torch.distributed as dist
    import constants
    import transfer
    from system.engine import Mode
    from worker_mt import Link
    rank = int(os.environ["RANK"])
    transfer.init_transfer_group(rank, 2)
    ret = dist.new_group([0, 1])
    device = torch.device(f"cuda:{rank}")
    link = Link(ret, constants.NUM_LAYERS, constants.NUM_KV_HEADS, constants.HEAD_DIM, torch.bfloat16, device)
    cv.set_shape(os.environ.get("MT_SHAPE", "mtA"))
    turn = int(os.environ.get("MT_TURN", cv.TURNS - 1))
    L0 = cv.prompt_len(turn)
    L1 = L0 + cv.OUT - 1   # what decode wrote: BF's stored length for the next turn
    if rank == 0:
        engine = _setup(Mode.PREFILL_ONLY, device)
        first, cache = engine.prefill(cv.tokens(0, 0, L0))
        assert L0 + cv.OUT <= int(os.environ["DISAGG_MAX_SEQ"]), (L0, cv.OUT)
        payload = link.pack(cache.to_legacy_cache(), L0)
        assert torch.equal(payload, transfer.pack_kv(cache, 0, L0)), "Link.pack layout differs from transfer.pack_kv"
        dist.broadcast_object_list([first], src=0)
        [h.wait() for h in link.send(payload, 1)]
        meta = [None, None, None]
        dist.broadcast_object_list(meta, src=1)
        generated, length, checksum = meta
        handles, buf = link.recv(length, 1, back=True)
        [h.wait() for h in handles]
        torch.cuda.synchronize()
        back = torch.stack([torch.stack([k[0], v[0]]) for k, v in link.unpack(buf, length)])
        sent = torch.stack([torch.stack([k[0], v[0]]) for k, v in cache.to_legacy_cache()])
        history = cv.tokens(0, 0, L0) + generated[:cv.OUT - 1]
        _, ref = engine.prefill(history)
        ref = torch.stack([torch.stack([k[0], v[0]]) for k, v in ref.to_legacy_cache()])
        dec, rdec = back[..., L0:, :].float(), ref[..., L0:, :].float()
        out = dict(shape=cv.SHAPE, turn=turn, prompt_len=L0, final_context=L0 + cv.OUT, length=length,
                   expected_length=L1, checksum_match=checksum == _bits(buf),
                   prompt_region_bitwise=bool(torch.equal(back[..., :L0, :], sent)),
                   decode_region_vs_prefill=dict(max_abs=float((dec - rdec).abs().max()),
                                                 bitwise_frac=float((dec == rdec).float().mean())))
        if turn < cv.TURNS - 1:
            # BF's next turn: the last output token plus the user message, on top of the returned KV.
            from transformers.cache_utils import DynamicCache
            new = [generated[-1]] + cv.tokens(0, L1 + 1, cv.prompt_len(turn + 1))
            tok_delta, c_delta = engine.prefill(new, cache=DynamicCache.from_legacy_cache(link.unpack(buf, length)))
            tok_full, c_full = engine.prefill(history + new)
            kd = torch.stack([k for k, _ in c_delta.to_legacy_cache()])[..., L1:, :].float()
            kf = torch.stack([k for k, _ in c_full.to_legacy_cache()])[..., L1:, :].float()
            out["delta_vs_full"] = dict(first_token_equal=tok_delta == tok_full, delta_len=len(new),
                                        key_max_abs=float((kd - kf).abs().max()))
        save(f"roundtrip_{cv.SHAPE}_turn{turn}", out)
        assert length == L1 and out["checksum_match"] and out["prompt_region_bitwise"], out
    else:
        engine = _setup(Mode.DECODE_ONLY, device)
        meta = [None]
        dist.broadcast_object_list(meta, src=0)
        handles, buf = link.recv(L0, 0)
        [h.wait() for h in handles]
        engine.admit(0, link.unpack(buf, L0), meta[0], cv.OUT)
        generated = [meta[0]]
        while not engine.batch.finished():
            generated.append(engine.decode_step()[0])
        out, length = link.extract(engine.batch, 0)
        engine.batch.evict(0)
        torch.cuda.synchronize()
        dist.broadcast_object_list([generated, length, _bits(out)], src=1)
        [h.wait() for h in link.send(out, 0, back=True)]
        torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


def roundtrip_gate():
    """mtA's last turn (2048 final context), then its first turn (also checks BF's delta prefill vs full)."""
    for turn in (cv.TURNS - 1, 0):
        e = dict(stage.env(), MT_GATE="roundtrip", MT_SHAPE="mtA", MT_TURN=str(turn), DISAGG_MAX_SEQ="2048")
        subprocess.run([stage.TORCHRUN, "--nproc_per_node=2", f"--master_port={stage.MASTER_PORT}", __file__],
                       cwd=ROOT, env=e, check=True)


def delta_gate(reps=20):
    """Delta prefill (masked SDPA path) on cached histories vs full prefill of the same total length."""
    import torch
    from transformers.cache_utils import DynamicCache
    from system.engine import Mode
    device = torch.device("cuda:0")
    engine = _setup(Mode.PREFILL_ONLY, device)
    rows = []

    def timed(cached, new):
        legacy = engine.prefill(cv.tokens(0, 0, cached))[1].to_legacy_cache() if cached else None
        times = []
        for _ in range(reps + 3):
            cache = DynamicCache.from_legacy_cache(tuple((k.clone(), v.clone()) for k, v in legacy)) if cached else None
            torch.cuda.synchronize()
            t = time.perf_counter()
            engine.prefill(cv.tokens(0, cached, cached + new), cache=cache)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        return statistics.median(times[3:])

    for shape in ("mtA", "mtB", "mtC"):
        cv.set_shape(shape)
        for turn in (1, 3):
            full = timed(0, cv.prompt_len(turn))
            for p in ("BF", "PK"):
                c = cv.cached_len(p, turn)
                d = timed(c, cv.prompt_len(turn) - c)
                rows.append(dict(shape=shape, policy=p, cached=c, new=cv.prompt_len(turn) - c, total=cv.prompt_len(turn),
                                 delta_ms=d * 1e3, full_ms=full * 1e3, ratio=d / full))
    save("delta_prefill", rows)


def smoke_gate():
    """stage.py smoke (1P3D BF and PK per shape, 60 s, rate min(1, 0.3 x center)), then check every run: the header
    carries the shape; each turn prefilled what the design table says (a miss, allowed only as a late BF return,
    prefills the whole history); every turn completed, including the last one at 2048 context; no evictions."""
    subprocess.run([stage.PY, str(HERE / "stage.py"), "smoke", "--fg"], cwd=ROOT, env=stage.env(), check=True)
    rows = []
    for path in sorted((HERE / "raw" / "smoke").glob("*.jsonl")):
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        h, recs = lines[0], lines[1:]
        c, s = h["config"], h["summary"]
        cv.set_shape(c["shape"])
        bad = [r["rid"] for r in recs if r["prefilled"] != cv.prefill_len(c["policy"], r["turn"], r["hit"] is not False)]
        last = [r for r in recs if r["turn"] == cv.TURNS - 1]
        row = dict(tag=c["tag"], shape=c["shape"], shape_tokens=c["shape_tokens"], rate=c["rate"],
                   turns=len(recs), completed=s["n_completed"] == s["n_turns_planned"] == len(recs),
                   last_turns_done=all(len(r["tokens"]) == cv.OUT for r in last), final_context=cv.prompt_len(3) + cv.OUT,
                   prefill_mismatches=len(bad), hits=s["hits"], misses=s["misses"], late_returns=s["late_returns"],
                   evictions=s["store_evictions"], attainment_pct=s["attainment_pct"],
                   budgets_gb=[r["store"]["budget"] / 1e9 for r in h["ranks"] if r["role"] != "decode"],
                   engine=c["engine"], nccl=c["nccl_max_p2p_nchannels"], model_revision=c["model_revision"][:12])
        row["ok"] = (row["completed"] and row["last_turns_done"] and not bad and row["evictions"] == 0
                     and row["misses"] <= row["late_returns"] and c["engine"] == "flash2" and row["nccl"] == "4")
        rows.append(row)
    save("smoke", rows)
    assert len(rows) == 6 and all(r["ok"] for r in rows), [r["tag"] for r in rows if not r["ok"]]


GATES_BY_NAME = dict(engine=engine_gate, roundtrip=roundtrip_gate, smoke=smoke_gate, delta=delta_gate)

if __name__ == "__main__":
    if os.environ.get("MT_GATE") == "roundtrip":
        roundtrip_rank()
    else:
        for name in (list(GATES_BY_NAME) if sys.argv[1:] == ["all"] else sys.argv[1:]):
            GATES_BY_NAME[name]()
            print(f"PASS {name}", flush=True)
