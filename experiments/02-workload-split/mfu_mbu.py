"""Model FLOPs / bandwidth utilization (MFU / MBU) of each GPU pool, from the recorded runs.

No hardware counters were recorded, so this is analytic: each prefill call and decode step is charged
its model FLOPs and minimum HBM bytes (Qwen3-8B shape from roofline.py) and divided by the A100 peak
(312 TFLOP/s dense BF16, 1.555 TB/s) x GPUs x wall time.

  prefill call (ISL L):  FLOPs = 2·body·L + causal attention (L x L/2) + one token of lm_head
                         bytes = body + lm_head weights read once + L tokens of KV written
  decode token (ctx c):  FLOPs = 2·(body + lm_head) + attention over c keys
                         bytes = c tokens of KV read + 1 written
  decode step:           body + lm_head weights read once (step counts from the busy-time bins)

Token i > 0 of a record is a decode step over ISL + i keys (token 0 comes from prefill). The embedding
table is not charged (only B rows are gathered). Not counted: activations (large in prefill), GEMM
operand re-reads, KV admission copies, NCCL transfers. Decode bytes are therefore close to exact and
prefill bytes a lower bound (prefill is compute-bound, so its MBU is the less meaningful number).

Window: analyze.py's steady-state window (arrival window minus the first 10 s), cut to whole seconds
to line up with the per-second bins. A prefill call straddling an edge is charged pro rata.

Columns, for pool in prefill / decode / all:
  mfu_<pool>, mbu_<pool>            time-averaged over the pool's GPUs and the window (idle counts as 0)
  mfu_<pool>_busy, mbu_<pool>_busy  the same work divided by the pool's busy time (in-call efficiency)
  busy_<pool>                       busy time / (GPUs x window)
nPmD splits: prefill = prefill GPUs doing prefill, decode = decode GPUs doing decode, all = 4 GPUs.
Colocated: one 4-GPU pool; prefill / decode are each phase's share of it (they sum to 'all').

analyze.py adds these columns to serving.csv (every run) and goodput.csv (top_pass_*), writes
mfu_mbu.csv (long format, each cell at its highest passing rate) and plots.py draws mfu_mbu.png.
`python mfu_mbu.py` prints mfu_mbu.csv as a table.
"""

import argparse
import bisect
import csv
import math
from pathlib import Path

import roofline as R

HERE = Path(__file__).resolve().parent
M = R.M
KV = M["kv_bytes_per_token"]
W_READ = (M["body"] + M["lm_head"]) * R.BYTES   # weights touched per forward (embedding: B rows only)
TOKEN_FLOPS = 2 * (M["body"] + M["lm_head"])
ATTN_PER_KEY = R.attn_flops(1, 1)               # decode attention FLOPs per key
POOLS = ("prefill", "decode", "all")
METRICS = ("mfu", "mbu", "mfu_busy", "mbu_busy", "busy")


def col(metric, pool):
    """serving.csv column name for a metric of a pool."""
    if metric == "busy":
        return f"busy_{pool}"
    return f"{metric[:3]}_{pool}" + ("_busy" if metric.endswith("_busy") else "")


def prefill_cost(isl):
    return 2 * M["body"] * isl + R.attn_flops(isl, isl / 2) + 2 * M["lm_head"], W_READ + isl * KV


def run_columns(c, records, t0, t1):
    """MFU/MBU columns for one run over [t0, t1) (cut inward to whole seconds)."""
    w0, w1 = math.ceil(t0), math.floor(t1)
    if w1 <= w0:
        return {}
    span = w1 - w0
    acc = {u["rank"]: dict(pf=0.0, pb=0.0, ps=0.0, df=0.0, db=0.0, ds=0.0) for u in c["utilization"]}
    for u in c["utilization"]:
        a = acc[u["rank"]]
        for k, (bp, bd, _bb, steps) in u["bins"].items():
            if w0 <= int(k) < w1:
                a["ps"] += bp
                a["ds"] += bd
                a["db"] += steps * W_READ
    for r in records:
        isl = r["prompt_len"]
        a = acc.get(r.get("prefill_rank", -1))
        s, e = r.get("prefill_start_t", 0), r.get("prefill_end_t", 0)
        if a is not None and e > s > 0:
            frac = max(0.0, min(e, w1) - max(s, w0)) / (e - s)
            if frac:
                fl, by = prefill_cost(isl)
                a["pf"] += frac * fl
                a["pb"] += frac * by
        a = acc.get(r.get("decode_rank", -1))
        tt = r["token_times"]
        if a is None or len(tt) < 2:
            continue
        # decode tokens i in [i0, i1) fall in the window; token i attends over isl + i keys
        i0 = max(1, bisect.bisect_left(tt, w0))
        i1 = max(i0, bisect.bisect_left(tt, w1))
        n = i1 - i0
        keys = n * isl + (i0 + i1 - 1) * n / 2
        a["df"] += n * TOKEN_FLOPS + keys * ATTN_PER_KEY
        a["db"] += (keys + n) * KV
    everyone = sorted(acc)
    if c["colocated"]:
        pools = {"prefill": (everyone, "p"), "decode": (everyone, "d"), "all": (everyone, "pd")}
    else:
        pools = {"prefill": (c["prefill_ranks"], "p"), "decode": (c["decode_ranks"], "d"),
                 "all": (everyone, "pd")}
    out = {}
    for pool, (members, phases) in pools.items():
        fl = sum(acc[m][p + "f"] for m in members for p in phases)
        by = sum(acc[m][p + "b"] for m in members for p in phases)
        busy = sum(acc[m][p + "s"] for m in members for p in phases)
        gpu_s = len(members) * span
        out.update({col("mfu", pool): fl / (gpu_s * R.PEAK_FLOPS),
                    col("mbu", pool): by / (gpu_s * R.HBM_BW),
                    col("mfu_busy", pool): fl / (busy * R.PEAK_FLOPS) if busy else float("nan"),
                    col("mbu_busy", pool): by / (busy * R.HBM_BW) if busy else float("nan"),
                    col("busy", pool): busy / gpu_s})
    return out


def n_gpus(layout, pool):
    if layout == "coloc" or pool == "all":
        return 4
    return int(layout[0]) if pool == "prefill" else int(layout[2])


def cell_rows(table, rows):
    """Long format: one row per (cell, pool) at the cell's highest passing rate."""
    by_tag = {(r["stage"], r["tag"]): r for r in rows}
    out = []
    for t in table:
        r = by_tag.get((t.get("top_pass_stage"), t.get("top_pass_tag")))
        if r is None or col("mfu", "all") not in r:
            continue
        for pool in POOLS:
            out.append(dict(layout=t["layout"], isl=t["isl"], osl=t["osl"], rate=r["rate"], tag=r["tag"],
                            stage=r["stage"], run_seconds=r["run_seconds"],
                            attainment_pct=r["attainment_pct"], decode_mean_batch=r["decode_mean_batch"],
                            pool=pool, n_gpus=n_gpus(r["layout"], pool),
                            **{m: r[col(m, pool)] for m in METRICS}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(HERE / "mfu_mbu.csv"), help="mfu_mbu.csv written by analyze.py")
    args = ap.parse_args()
    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    print(f"{'layout':6} {'isl':>5} {'rate':>5}  {'pool':8} {'MFU':>5} {'MBU':>5}  {'busy':>5}  "
          f"{'MFU|busy':>8} {'MBU|busy':>8}")
    for r in rows:
        v = {m: 100 * float(r[m]) for m in METRICS}
        print(f"{r['layout']:6} {int(r['isl']):5d} {float(r['rate']):5g}  {r['pool']:8} {v['mfu']:4.0f}% "
              f"{v['mbu']:4.0f}%  {v['busy']:4.0f}%  {v['mfu_busy']:7.0f}% {v['mbu_busy']:7.0f}%")


if __name__ == "__main__":
    main()
