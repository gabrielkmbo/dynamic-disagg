"""GPU gates for experiment 6 (workload-experiments.md, "Experiment 6", step 2). Run only when the GPUs are free.

    python experiments/06-multiturn/test_gpu.py engine      # scripts.check_engine --engine flash2
    python experiments/06-multiturn/test_gpu.py roundtrip   # 2 GPUs: prefill -> P->D -> 191 steps -> extract -> D->P
    python experiments/06-multiturn/test_gpu.py delta       # 1 GPU: delta vs full prefill timing
    python experiments/06-multiturn/test_gpu.py stress      # BF 2P2D at 1.5x predicted goodput, 120 s, no hang
    python experiments/06-multiturn/test_gpu.py smoke       # every series, 60 s at a low rate
    python experiments/06-multiturn/test_gpu.py all

Run with the stage.py environment (EXP_PY, EXP_TORCHRUN, EXP_OVERLAY; PYTHONPATH = repo root + overlay).
Results go to raw/gates/*.json and, for stress and smoke, raw/<stage>/ through stage.launch.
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
    """Rank 0 is P, rank 1 is D (64 slots, so the paged flash2 layout). The prompt region must come back bit
    for bit; the 191 decode-written columns are reported against a reference prefill of the same tokens."""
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
    L0, L1 = cv.prompt_len(0), cv.cached_len("BF", 1)
    if rank == 0:
        engine = _setup(Mode.PREFILL_ONLY, device)
        first, cache = engine.prefill(cv.tokens(0, 0, L0))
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
        # BF's next turn: the last output token plus the user message, on top of the returned KV.
        from transformers.cache_utils import DynamicCache
        new = [generated[-1]] + cv.tokens(0, L1 + 1, cv.prompt_len(1))
        tok_delta, c_delta = engine.prefill(new, cache=DynamicCache.from_legacy_cache(link.unpack(buf, length)))
        tok_full, c_full = engine.prefill(history + new)
        kd = torch.stack([k for k, _ in c_delta.to_legacy_cache()])[..., L1:, :].float()
        kf = torch.stack([k for k, _ in c_full.to_legacy_cache()])[..., L1:, :].float()
        out = dict(length=length, expected_length=L1, checksum_match=checksum == _bits(buf),
                   prompt_region_bitwise=bool(torch.equal(back[..., :L0, :], sent)),
                   decode_region_vs_prefill=dict(max_abs=float((dec - rdec).abs().max()),
                                                 bitwise_frac=float((dec == rdec).float().mean())),
                   delta_vs_full=dict(first_token_equal=tok_delta == tok_full, delta_len=len(new),
                                      key_max_abs=float((kd - kf).abs().max())))
        save("roundtrip", out)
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
    e = dict(stage.env(), MT_GATE="roundtrip")
    subprocess.run([stage.TORCHRUN, "--nproc_per_node=2", f"--master_port={stage.MASTER_PORT}", __file__],
                   cwd=ROOT, env=e, check=True)


def delta_gate(reps=20):
    """Delta prefill (masked SDPA path) on cached histories vs full prefill of the same total length."""
    import torch
    from transformers.cache_utils import DynamicCache
    from system.engine import Mode
    device = torch.device("cuda:0")
    engine = _setup(Mode.PREFILL_ONLY, device)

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

    rows = []
    for turn in (1, 2, 3):
        full = timed(0, cv.prompt_len(turn))
        for p in ("BF", "PK"):
            c = cv.cached_len(p, turn)
            d = timed(c, cv.prompt_len(turn) - c)
            rows.append(dict(policy=p, cached=c, new=cv.prompt_len(turn) - c, total=cv.prompt_len(turn),
                             delta_ms=d * 1e3, full_ms=full * 1e3, ratio=d / full))
    save("delta_prefill", rows)
    bad = [r for r in rows if r["policy"] == "BF" and r["ratio"] > 0.5]
    assert not bad, f"129-token delta takes more than half a full prefill: stop and report before the runs: {bad}"


def _header(stage_name, layout, policy, rate):
    path = HERE / "raw" / stage_name / f"{layout}_{policy}_r{rate:g}.jsonl"
    return json.loads(path.open().readline())


def stress_gate():
    """BF on 2P2D at 1.5x its predicted goodput for 120 s: no hang, every conversation finished. Early stop
    is off so every turn is dispatched; only the NCCL return path's deadlock freedom is being tested."""
    rate = stage.sig2(1.5 * stage.predict()["2p2d_BF"]["predicted_rps"])
    code = stage.launch("stress", "2p2d", "BF", [rate], duration_s=120, fail_frac=None, ladder_stop=False)
    h = _header("stress", "2p2d", "BF", rate)
    s = h["summary"]
    save("stress", dict(rate=rate, exit=code, **{k: s[k] for k in (
        "n_turns_planned", "n_completed", "drain_timed_out", "attainment_pct", "hits", "misses", "late_returns")}))
    assert code == 0 and not s["drain_timed_out"] and s["n_completed"] == s["n_turns_planned"], s


def smoke_gate():
    """Every series for 60 s at a low rate (at most 1 conversation/s, well inside the colocated store).
    Headers carry the policy and per-rank budgets; memory samples are present; no store misses, except BF
    turns whose think time was shorter than the return transfer (counted as late returns)."""
    pred = stage.predict()
    rows = []
    for lay, p in stage.SERIES:
        rate = stage.sig2(min(1.0, 0.3 * pred[f"{lay}_{p}"]["predicted_rps"]))
        code = stage.launch("smoke", lay, p, [rate], duration_s=60, ladder_stop=False, fail_frac=None)
        h = _header("smoke", lay, p, rate)
        s, ranks = h["summary"], h["ranks"]
        stores = [r for r in ranks if r["role"] != "decode"] if p != "R" else []
        row = dict(series=f"{lay}_{p}", rate=rate, exit=code, completed=s["n_completed"] == s["n_turns_planned"],
                   policy_ok=h["config"]["policy"] == p and h["config"]["layout"] == lay,
                   budgets_gb=[r["store"]["budget"] / 1e9 for r in stores],
                   samples=[r["memory"]["n_samples"] for r in ranks], hits=s["hits"], misses=s["misses"],
                   late_returns=s["late_returns"], evictions=s["store_evictions"])
        row["ok"] = (code == 0 and row["completed"] and row["policy_ok"] and all(b > 1 for b in row["budgets_gb"])
                     and all(n > 100 for n in row["samples"]) and row["evictions"] == 0
                     and row["misses"] <= row["late_returns"])
        rows.append(row)
    save("smoke", rows)
    assert all(r["ok"] for r in rows), [r["series"] for r in rows if not r["ok"]]


GATES_BY_NAME = dict(engine=engine_gate, roundtrip=roundtrip_gate, delta=delta_gate, stress=stress_gate,
                     smoke=smoke_gate)

if __name__ == "__main__":
    if os.environ.get("MT_GATE") == "roundtrip":
        roundtrip_rank()
    else:
        for name in (list(GATES_BY_NAME) if sys.argv[1:] == ["all"] else sys.argv[1:]):
            GATES_BY_NAME[name]()
            print(f"PASS {name}", flush=True)
