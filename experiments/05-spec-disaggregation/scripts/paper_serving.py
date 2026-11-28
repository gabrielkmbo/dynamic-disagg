"""Measure Gimlet's two prompt shapes on the four-chip physical serving scheduler."""

import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
from types import MethodType
from zipfile import ZipFile
from experiment_paths import RUNS


class LocalPaperFabric:
    def __init__(self, node):
        self.roles = [node.workers[i] for i in range(4)]
        self.transfer = node.copy_kv
        draft_revision = None if node.layout == "pd-1p3d" else node.revisions[2]
        self.run_metadata = dict(devices=node.manifest(), draft_revision=draft_revision)

    def handoff(self, src, dst, rid, isl, capacity):
        return self.transfer(src.request(rid), dst.admission(rid), isl, capacity)


def install_block(worker, hardware, policy, depth):
    """Use the same block implementations as the four-chip K=5 control archive."""
    if policy == "sequential":
        return
    archive = RUNS / "verification/block-serving.zip"
    directory = "a100" if hardware == "a100" else "tpu"
    sys.path.insert(0, f"{archive}/scripts/{directory}")
    try:
        if hardware == "a100":
            from block_gpu import ParallelVerifier

            runner = worker.runner
            kernel = "fixed-tile" if policy == "grouped" else "row-linear"
            ParallelVerifier.capture(runner, kernel, depth)
            runner.verify = MethodType(ParallelVerifier.verify, runner)
        else:
            from block_rows import install

            def verify(owner, rid, tokens, pos):
                ctx = owner.request(rid)
                if len(tokens) == 1:
                    return type(ctx).verify(ctx, tokens, pos)
                if "verify" not in vars(ctx):
                    install(
                        ctx,
                        single_projection=policy == "singleton",
                        attention="batch" if policy == "grouped" else "unroll",
                    )
                return ctx.verify(tokens, pos)

            worker.verify = MethodType(verify, worker)
    finally:
        sys.path.pop(0)


def arrivals(value):
    """An explicit open-loop trace in seconds. Equal offsets produce a burst."""
    try:
        times = [float(s) for s in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated seconds") from error
    if any(not math.isfinite(x) or x < 0 for x in times) or times != sorted(times):
        raise argparse.ArgumentTypeError(
            "arrival offsets must be finite, nonnegative and ordered"
        )
    return times


def reference(archive, shape, hardware):
    with ZipFile(archive) as source:
        prompt = json.loads(
            source.read(f"02c-paper-shape/tpu-gimlet-{shape}-prompt.json")
        )
        backend = "gpu" if hardware == "a100" else "tpu"
        with source.open(f"14-C-paper-shapes/{backend}-{shape}.jsonl") as rows:
            (greedy,) = (r for line in rows if (r := json.loads(line))["mode"] == "ar")
    ids = prompt["prompt_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    tokens = greedy["token_ids"]
    if (
        digest != prompt["token_ids_sha256"]
        or digest != greedy["prompt_sha256"]
        or (len(ids), len(tokens)) != (prompt["isl"], prompt["osl"])
        or not greedy["matches_fresh_and_archived_ar"]
    ):
        raise ValueError(
            "paper prompt or greedy control failed its archived identity check"
        )
    return dict(
        workload=prompt["workload"],
        seed=prompt["seed"],
        prompt_ids=ids,
        token_ids=tokens,
        target_revision=greedy["target_revision"],
        prompt_sha256=digest,
    )


@contextmanager
def fabric_for(args, capacity):
    import mixed_serving as mixed

    hw = "G" if args.hardware == "a100" else "T"
    # The validated archived shape sets the maximum complete KV frame on both peers.
    mixed.MAX_CAPACITY = capacity
    mixed.MAX_BYTES = max(mixed.TARGET_KV, mixed.DRAFT_KV) * capacity
    if len(set(args.slots)) == 1:
        if args.slots != 4 * hw or args.peer or args.stdio:
            raise ValueError("homogeneous placement must use its own host")
        fabric = LocalPaperFabric(mixed.build_node(args, hw, capacity))
        yield fabric, fabric.roles
        return

    if not args.stdio and not args.peer:
        raise ValueError("a mixed placement needs its peer command or --stdio")
    with mixed.streams(args) as (src, out):
        node = mixed.build_node(args, hw, capacity)
        node.launcher = None if args.stdio else Path(args.peer[0]).name
        manifest = mixed.handshake(node, src, out)
        if args.slots[-1] != hw:
            mixed.service(node, src, out)
            yield None, None
            return
        peer = mixed.Peer(src, out, profile=True)
        try:
            fabric = mixed.MixedFabric(node, peer, manifest)
            yield fabric, fabric.roles
        finally:
            peer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", choices=["coding", "model"], required=True)
    ap.add_argument("--hardware", choices=["a100", "v6e"], required=True)
    ap.add_argument(
        "--slots", required=True, help="four physical roles, e.g. GGGG or GGTG"
    )
    ap.add_argument(
        "--layout", choices=["direct", "split-draft", "pd-1p3d"], required=True
    )
    ap.add_argument("--depths", type=int, nargs="+", required=True)
    ap.add_argument(
        "--verifier",
        choices=["sequential", "grouped", "singleton"],
        default="sequential",
    )
    ap.add_argument("--modes", choices=["ar", "sd"], nargs="+", default=["ar", "sd"])
    ap.add_argument(
        "--arrivals",
        type=arrivals,
        nargs="+",
        default=[[0.0]],
        help="one or more comma-separated lists of arrival offsets in seconds",
    )
    ap.add_argument(
        "--archive", type=Path, default=RUNS / "gimlet/paper-controls.zip"
    )
    for name in ("target", "draft"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--out", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--stdio", action="store_true")
    group.add_argument("--peer", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if len(args.slots) != 4 or not set(args.slots) <= {"G", "T"}:
        ap.error("--slots must describe exactly four GPU or TPU roles")
    if args.layout == "pd-1p3d" and (
        len(set(args.slots)) != 1
        or args.modes != ["ar"]
        or args.verifier != "sequential"
    ):
        ap.error("--layout pd-1p3d requires one hardware type and --modes ar")
    if len(set(args.depths)) != len(args.depths) or min(args.depths) < 1:
        ap.error("draft depths must be unique and positive")
    control = reference(args.archive, args.shape, args.hardware)
    capacity = len(control["prompt_ids"]) + len(control["token_ids"])
    if max(args.depths) >= len(control["token_ids"]):
        ap.error("draft depth must fit the output length")
    if args.hardware == "a100":
        import constants

        # The 8K input and 1K output need a 9,216-position KV allocation.
        constants.MAX_SEQ_LEN = max(constants.MAX_SEQ_LEN, capacity)
    from physical_serving import trace, warm

    with fabric_for(args, capacity) as (fabric, roles):
        if fabric is None:
            return
        if args.out is None:
            ap.error("--out is required on the verifier host")
        if roles[-1].runner.revision != control["target_revision"]:
            raise ValueError(
                "local verifier differs from the archived greedy checkpoint"
            )
        fabric.profile_rounds = True
        fabric.run_metadata.update(
            paper_shape=args.shape,
            prompt_sha256=control["prompt_sha256"],
            cache_capacity=capacity,
            release_clock="ms since coordinator trace origin",
        )
        with args.out.open("x", buffering=1) as out:
            for i, depth in enumerate(args.depths):
                fabric.depth = depth
                fabric.ar_only = args.modes == ["ar"]
                if not fabric.ar_only:
                    install_block(roles[-1], args.hardware, args.verifier, depth)
                warm(fabric, roles, args.layout, control["prompt_ids"], capacity)
                for mode in args.modes:
                    if mode == "ar" and i > 0:
                        continue
                    for offsets in args.arrivals:
                        fabric.run_metadata.update(
                            arrival_s=offsets,
                            draft_depth=0 if mode == "ar" else depth,
                            verifier_policy="sequential"
                            if mode == "ar"
                            else args.verifier,
                        )
                        refs = [dict(control, rid=rid) for rid in range(len(offsets))]
                        print(
                            args.shape,
                            args.slots,
                            args.layout,
                            mode,
                            depth,
                            offsets,
                            file=sys.stderr,
                            flush=True,
                        )
                        asyncio.run(
                            trace(
                                fabric,
                                roles,
                                args.layout,
                                mode,
                                args.slots,
                                refs,
                                {},
                                capacity,
                                out,
                                due_ms=[1000 * offset for offset in offsets],
                            )
                        )


if __name__ == "__main__":
    main()
