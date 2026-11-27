"""
Serving experiment driver.

    # colocated baseline: 4 independent replicas, each doing both phases
    torchrun --nproc_per_node=4 -m scripts.run_experiment \
        --colocated 0,1,2,3 --trace chat --rate 4.0

    # disaggregated: 2 prefill GPUs feeding 2 decode GPUs
    torchrun --nproc_per_node=4 -m scripts.run_experiment \
        --prefill 0,1 --decode 2,3 --trace chat --rate 4.0

By default the two runs use the same seeded Poisson arrival process.
Alternatively give each trace row an arrival_s offset in seconds and omit
--rate. Timed rows describe independent synthetic prompts by length.

Roles are derived from the flags, not hardcoded, so any split works as long as
len(prefill) + len(decode) == nproc_per_node, e.g. --prefill 0 --decode 1,2,3.

Output: results/<name>.jsonl, one line per request plus a header with the run
config and summary. The metrics are defined in the handout, Appendix B.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from constants import MAX_DECODE_SLOTS, RESULTS_DIR, TRACES
from scripts.jan_workload import add_trace_arguments, apply_workload, workload_metadata
from system.controller import Controller, recorded_arrivals


def parse_ranks(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip() != ""]


def load_trace(name: str) -> List[Dict[str, Any]]:
    path = name if os.path.exists(name) else os.path.join("traces", f"{name}.jsonl")
    if not os.path.exists(path):
        sys.exit(f"trace not found: {path}")
    out = []
    with open(path) as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if line and not line.startswith("//"):
                row = json.loads(line)
                lengths = (row.get("prompt_len"), row.get("output_len"))
                if any(type(n) is not int or n < 1 for n in lengths):
                    raise ValueError(f"{path}:{number}: expected positive integer prompt_len and output_len")
                out.append(row)
    return out


def prepare_trace(source, count, rates):
    """Preserve the original repetition policy only for untimed requests."""
    if not source:
        raise ValueError("trace is empty")
    offsets = recorded_arrivals(source)
    if offsets is not None:
        if rates:
            raise ValueError("omit --rate and --rates to replay arrival_s unchanged")
        if count is not None and count > len(source):
            raise ValueError("a timed trace cannot be repeated; supply more arrivals")
        return source[:count], offsets[:count]
    if not rates:
        raise ValueError("a trace without arrival_s needs --rate or --rates")
    n = count if count is not None else 300
    return [source[i % len(source)] for i in range(n)], None


def load_slos(args) -> Dict[str, float]:
    """The trace's SLOs from constants.TRACES, unless both are overridden.

    SLOs are multiples of one trace's own zero-load latency, so they only mean
    something for that trace. A trace outside constants.TRACES must pass both
    --ttft-slo and --tpot-slo; there is deliberately no fallback.
    """
    if args.ttft_slo is not None and args.tpot_slo is not None:
        return {"ttft_slo_s": args.ttft_slo, "tpot_slo_s": args.tpot_slo}
    name = os.path.splitext(os.path.basename(args.trace))[0]
    if name not in TRACES:
        sys.exit(f"no SLOs for trace '{name}' (known: {', '.join(TRACES)}). "
                 f"Pass both --ttft-slo and --tpot-slo.")
    return {"ttft_slo_s": TRACES[name]["ttft_slo_s"],
            "tpot_slo_s": TRACES[name]["tpot_slo_s"]}


def load_max_slots(args) -> int:
    """--max-slots if given, else the trace's cap from constants.TRACES.

    A trace outside TRACES falls back to MAX_DECODE_SLOTS.
    """
    if args.max_slots is not None:
        return args.max_slots
    name = os.path.splitext(os.path.basename(args.trace))[0]
    return TRACES.get(name, {}).get("max_decode_slots", MAX_DECODE_SLOTS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", type=str, default="",
                    help="comma-separated ranks that run prefill only")
    ap.add_argument("--decode", type=str, default="",
                    help="comma-separated ranks that run decode only")
    ap.add_argument("--colocated", type=str, default="",
                    help="comma-separated ranks that run both phases")
    add_trace_arguments(ap)
    ap.set_defaults(max_p2p_channels=None)
    ap.add_argument("--rate", type=float,
                    help="Poisson arrival rate, requests per second")
    ap.add_argument("--n-requests", type=int,
                    help="default: all recorded arrivals, or 300 Poisson requests")
    ap.add_argument("--max-slots", type=int, default=None,
                    help="decode slots per GPU (default: the trace's "
                         "max_decode_slots in constants.TRACES)")
    ap.add_argument("--ttft-slo", type=float, help="time-to-first-token bound in seconds")
    ap.add_argument("--tpot-slo", type=float, help="mean time-per-output-token bound in seconds")
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--engine", choices=['hf', 'static', 'fused', 'graph', 'gqa', 'flash2'],
                    default='flash2', help='GPU serving engine (default: flash2)')
    ap.add_argument('--chunk-size', type=int, default=0, help='colocated prefill chunk; 0 means whole prompt')
    ap.add_argument('--prefill-batch', type=int, default=1, help='maximum already-queued equal-length prefills')
    ap.add_argument('--rates', type=float, nargs='+', help='reuse workers across a rate sweep')
    sim = ap.add_argument_group('simulated KV handoff (docs/kv-sim/DESIGN.md)')
    sim.add_argument('--sim-intra', type=float, nargs=2, metavar=('GBPS', 'MS'),
                     help='simulate every handoff; bandwidth and latency of the same-host link')
    sim.add_argument('--sim-inter', type=float, nargs=2, metavar=('GBPS', 'MS'),
                     help='bandwidth and latency of the cross-host link, which transfers share '
                          '(default: same as --sim-intra)')
    sim.add_argument('--sim-remote', type=str, default='',
                     help='ranks running on the other host, started there by sim.tpu')
    sim.add_argument('--sim-lag-ms', type=float, default=40.0,
                     help='how far decode clocks run behind prefill clocks')
    sim.add_argument('--sim-lead-ms', type=float, default=100.0,
                     help='how far ahead of arrival requests are dispatched')
    args = ap.parse_args()
    apply_workload(args)
    if args.rate is not None and args.rates:
        ap.error('use only one of --rate or --rates')
    rates = args.rates or ([] if args.rate is None else [args.rate])
    if any(not math.isfinite(r) or r <= 0 for r in rates) or (
            args.n_requests is not None and args.n_requests < 1):
        ap.error('rates and request count must be positive')
    if args.chunk_size < 0 or not 1 <= args.prefill_batch <= 16:
        ap.error('chunk size must be nonnegative; prefill batch must be in [1, 16]')
    if args.chunk_size and args.prefill_batch > 1:
        ap.error('choose chunking or prefill batching for this experiment')

    if (args.ttft_slo is None) != (args.tpot_slo is None):
        ap.error("pass both --ttft-slo and --tpot-slo")
    if any(x is not None and (not math.isfinite(x) or x < 0)
           for x in (args.ttft_slo, args.tpot_slo)):
        ap.error("SLO bounds must be finite nonnegative seconds")
    try:
        source_trace = load_trace(args.trace)
        trace, offsets = prepare_trace(source_trace, args.n_requests, rates)
    except ValueError as error:
        ap.error(str(error))

    sim = None
    if args.sim_intra:
        from sim.link import Link, SimConfig
        intra, inter = (Link(gbps, ms / 1e3) for gbps, ms in
                        (args.sim_intra, args.sim_inter or args.sim_intra))
        sim = SimConfig(intra, inter, args.sim_lag_ms / 1e3, args.sim_lead_ms / 1e3,
                        {r: 'remote' for r in parse_ranks(args.sim_remote)})

    rank = int(os.environ.get("RANK", -1))
    world = int(os.environ.get("WORLD_SIZE", -1))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if rank < 0:
        sys.exit("Launch with torchrun, e.g.\n"
                 "  torchrun --nproc_per_node=4 -m scripts.run_experiment "
                 "--prefill 0,1 --decode 2,3 --trace chat --rate 4.0")

    colocated = bool(args.colocated)
    if colocated:
        if args.prefill or args.decode:
            sys.exit("--colocated is mutually exclusive with "
                     "--prefill/--decode")
        coloc_ranks = parse_ranks(args.colocated)
        prefill_ranks, decode_ranks = coloc_ranks, coloc_ranks
        role = "mixed" if rank in coloc_ranks else None
    else:
        prefill_ranks = parse_ranks(args.prefill)
        decode_ranks = parse_ranks(args.decode)
        if not prefill_ranks or not decode_ranks:
            sys.exit("disaggregated mode needs both --prefill and --decode")
        if set(prefill_ranks) & set(decode_ranks):
            sys.exit("a rank cannot be both prefill and decode")
        role = ("prefill" if rank in prefill_ranks
                else "decode" if rank in decode_ranks else None)

    if role is None:
        sys.exit(f"rank {rank} has no assigned role; check your flags "
                 f"(world_size={world})")

    # One NCCL channel (one thread block) per send/recv. A prefill worker posts
    # its send as soon as HANDOFF is out, and when every decode slot is full
    # that send waits for a receive while its kernel stays resident on the
    # prefill GPU. With NCCL's default channel count over NVLink, those
    # waiting kernels took enough SMs to make chat prefills run ~2x slower
    # (68 -> 133 ms) whenever decode was saturated. Must be set before any
    # NCCL communicator is created. Jan's presets use their measured channel
    # count, and an explicit value in the environment wins.
    os.environ.setdefault("NCCL_MAX_P2P_NCHANNELS", args.max_p2p_channels or "1")

    # Data plane. Every rank joins, whatever its role 
    import torch
    import transfer
    transfer.init_transfer_group(rank, world)

    device = torch.device(f"cuda:{local_rank}")
    os.environ['DISAGG_ENGINE'] = args.engine
    os.environ['DISAGG_CHUNK_SIZE'] = str(args.chunk_size)
    os.environ['DISAGG_PREFILL_BATCH'] = str(args.prefill_batch)
    max_seq = max(r['prompt_len'] + r['output_len'] for r in trace)
    os.environ['DISAGG_MAX_SEQ'] = str((max_seq + 255) // 256 * 256)
    slos = load_slos(args)
    # Every rank resolves this the same way, so all engines get one cap.
    args.max_slots = load_max_slots(args)

    from system.engine import Engine, Mode, make_prompt
    from system.worker import _warmup
    mode = {'prefill': Mode.PREFILL_ONLY, 'decode': Mode.DECODE_ONLY, 'mixed': Mode.MIXED}[role]
    engine = Engine(mode, device, args.max_slots)
    _warmup(engine, mode)
    if role != 'decode':
        prompt = make_prompt(trace[0]['prompt_len'], seed=0)
        if args.chunk_size:
            cache = None
            for start in range(0, len(prompt), args.chunk_size):
                end = min(len(prompt), start + args.chunk_size)
                _, cache = engine.prefill(prompt[start:end], cache, final=end == len(prompt))
            del cache
        else:
            for count in sorted({1, args.prefill_batch}):
                engine.prefill_batch([prompt] * count)
        torch.cuda.synchronize()
    if not colocated and sim is None:
        # Initialize each NCCL peer connection before timing requests.
        probe = torch.zeros(1, dtype=torch.bfloat16, device=device)
        for src in prefill_ranks:
            for dst in decode_ranks:
                if rank == src:
                    torch.distributed.send(probe, dst)
                elif rank == dst:
                    torch.distributed.recv(probe, src)
                torch.distributed.barrier()
        del probe
    root = Path(__file__).resolve().parents[1]
    sources = sorted([*root.glob('system/*.py'), *root.glob('system/*.cu'), root/'transfer.py',
                      root/'constants.py', Path(__file__).resolve()])
    source_hash = hashlib.sha256(b''.join(
        str(p.relative_to(root)).encode() + b'\0' + p.read_bytes() for p in sources)).hexdigest()
    for rate in rates or [None]:
        args.rate = rate
        trace_name = f'jan_{args.workload}' if args.workload else args.trace
        workload_tag = (f'{Path(args.trace).stem}_recorded' if offsets is not None
                        else f'{trace_name}_r{rate:g}')
        tag = (f'{args.name}_r{args.rate:g}' if args.name and args.rates else args.name) or (
            f"{'coloc' if colocated else f'{len(prefill_ranks)}p{len(decode_ranks)}d'}"
            f"_{workload_tag}"
        )
        out_path = os.path.join(RESULTS_DIR, f"{tag}.jsonl")

        if rank == 0:
            print("=" * 70)
            print(f"RUN  {tag}")
            print("=" * 70)
            print(f"  topology     : "
                  f"{'colocated x' + str(len(prefill_ranks)) if colocated else f'{len(prefill_ranks)}P + {len(decode_ranks)}D'}")
            print(f"  trace        : {args.trace}  ({len(trace)} requests)")
            if offsets is None:
                print(f"  rate         : {args.rate} req/s "
                      f"({args.rate/world:.2f} per GPU)")
            else:
                print(f"  arrivals     : recorded, {offsets[0]:g} to {offsets[-1]:g} s")
            print(f"  TTFT SLO     : {slos['ttft_slo_s']*1e3:.0f} ms")
            print(f"  TPOT SLO     : {slos['tpot_slo_s']*1e3:.0f} ms")
            print(f"  decode slots : {args.max_slots} per GPU")
            print(f"  NCCL P2P     : {os.environ['NCCL_MAX_P2P_NCHANNELS']} channel(s) per send/recv")
            print(f"  allocator    : {os.environ['PYTORCH_CUDA_ALLOC_CONF']}")
            print()

            config = {
                **workload_metadata(args.workload),
                "tag": tag,
                "source_sha256": source_hash,
                "model_revision": engine.model.config._commit_hash,
                "full_shape_warmup": all(r['prompt_len'] == trace[0]['prompt_len'] for r in trace),
                "warmup_prompt_len": trace[0]['prompt_len'],
                "colocated": colocated,
                "prefill_ranks": prefill_ranks,
                "decode_ranks": decode_ranks,
                "world_size": world,
                "trace": args.trace,
                "rate": rate if offsets is None else (
                    (len(offsets) - 1) / (offsets[-1] - offsets[0])
                    if offsets[-1] > offsets[0] else None),
                "arrivals": "recorded" if offsets is not None else "poisson",
                "trace_sha256": hashlib.sha256(
                    json.dumps(trace, sort_keys=True, separators=(',', ':')).encode()
                ).hexdigest(),
                "n_requests": len(trace),
                "trace_repeated": len(trace) > len(source_trace),
                "engine": args.engine,
                "chunk_size": args.chunk_size,
                "prefill_batch": args.prefill_batch,
                "seed": args.seed,
                "max_seq_len": int(os.environ['DISAGG_MAX_SEQ']),
                # Recorded because it changes the result and must match across the
                # arms of a comparison -- a run file that does not say which cap it
                # used cannot be checked against another one later.
                "max_slots": args.max_slots,
                "nccl_max_p2p_nchannels": os.environ.get("NCCL_MAX_P2P_NCHANNELS"),
                "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                **slos,
            }
            if sim is not None:
                config["sim"] = {**sim.to_json(), "late": {}}

            controller = Controller(
                trace=trace, rate=args.rate,
                prefill_ranks=prefill_ranks, decode_ranks=decode_ranks,
                colocated=colocated, config=config, seed=args.seed,
                dispatch_lead_s=sim.lead_s if sim else 0.0,
            )

            def _serve():
                from system.worker import run_worker
                run_worker(rank, role, device, args.max_slots, engine=engine, sim=sim)

            worker_thread = threading.Thread(target=_serve, daemon=True)
            worker_thread.start()

            summary = controller.run(
                out_path, slos["ttft_slo_s"], slos["tpot_slo_s"]
            )
            worker_thread.join(timeout=10.0)

            print()
            print("-" * 70)
            print(f"  completed        : {summary.get('n_completed', 0)}")
            print(f"  SLO attainment   : {summary.get('attainment_pct', 0):.1f}%")
            print(f"  TTFT p50 / p90   : {summary.get('ttft_p50', 0)*1e3:.0f} / "
                  f"{summary.get('ttft_p90', 0)*1e3:.0f} ms")
            print(f"  TPOT p50 / p90   : {summary.get('tpot_p50', 0)*1e3:.1f} / "
                  f"{summary.get('tpot_p90', 0)*1e3:.1f} ms")
            print(f"  throughput       : {summary.get('throughput_tok_s', 0):.0f} tok/s")
            if not colocated:
                print(f"  mean transfer    : "
                      f"{summary.get('mean_transfer_s', 0)*1e3:.1f} ms")
            print(f"  written to       : {out_path}")
        else:
            from system.worker import run_worker
            run_worker(rank, role, device, args.max_slots, engine=engine, sim=sim)

        import torch.distributed as dist
        dist.barrier()

    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
