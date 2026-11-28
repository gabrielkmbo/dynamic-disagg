"""Re-export physically admitted KV on GPU/TPU and compare an independent local prefill."""

import argparse
import hashlib
import json

import numpy as np

from mixed_serving import CAPACITIES, Peer, build_node, handshake, service, streams
from score import presets
from system.engine import make_prompt


class Capture:
    def __init__(self, node):
        self.node = node
        self.workers = node.workers

    def dispatch(self, op, args, data=b""):
        if op != "capture":
            return self.node.dispatch(op, args, data)
        slot, rid, isl = args
        first, shape, raw = self.workers[slot].export_kv(rid, isl)
        words = np.frombuffer(raw, dtype="<u2")
        indices = np.linspace(0, len(words) - 1, num=8192, dtype=np.int64)
        return dict(
            first=first,
            shape=shape,
            bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            sample=words[indices].tolist(),
        ), b""


def floats(words):
    return (np.asarray(words, np.uint32) << 16).view(np.float32)


def run(args):
    hw = "G" if args.hardware == "a100" else "T"
    with streams(args) as (src, out):
        node = build_node(args, hw, max(CAPACITIES.values()))
        handshake(node, src, out)
        local = Capture(node)
        if args.stdio:
            service(local, src, out)
            return
        peer = Peer(src, out)

        def call(slot, op, *a, data=b""):
            if slot in node.workers:
                return local.dispatch(op, a, data)
            return peer.call(op, *a, data=data)

        try:
            for w, p in presets().items():
                isl, rid, cap = p["isl"], args.rid, CAPACITIES[w]
                prompt = make_prompt(isl, 1234 + rid)
                for name, s, d in (("target", 0, 3), ("draft", 1, 2)):
                    for i in (s, d):
                        call(i, "start", i, rid, prompt, cap)
                    ref, _ = call(d, "capture", d, rid, isl)
                    call(d, "evict", d, rid)
                    source, _ = call(s, "capture", s, rid, isl)
                    flags = (s, d, rid, isl, cap)
                    meta, body = call(s, "export", *flags)
                    n, _ = call(d, "import", *flags, *meta, data=body)
                    admitted, _ = call(d, "capture", d, rid, isl)
                    if source != admitted or n != admitted["bytes"]:
                        raise ValueError(
                            f"source cache changed on physical device admission {w}/{name}/{s}/{d}"
                        )
                    if source["shape"] != ref["shape"]:
                        raise ValueError("native cache differs in shape")
                    a, b = floats(source.pop("sample")), floats(ref.pop("sample"))
                    admitted.pop("sample")
                    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                        raise ValueError("nonfinite activation in sample")
                    print(
                        json.dumps(
                            dict(
                                workload=w,
                                rid=rid,
                                seed=1234 + rid,
                                model=name,
                                origin=args.slots[s],
                                destination=args.slots[d],
                                revision=meta[2],
                                source=source,
                                admitted=admitted,
                                destination_native=ref,
                                sample_values=a.size,
                                sample_equal_frac=float(np.mean(a == b)),
                                sample_relative_l2=float(
                                    np.linalg.norm(a - b) / np.linalg.norm(b)
                                ),
                                sample_max_abs=float(np.max(np.abs(a - b))),
                            ),
                            separators=(",", ":"),
                        ),
                        flush=True,
                    )
                    for i in (s, d):
                        call(i, "evict", i, rid)
                    del body
        finally:
            peer.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slots", required=True, choices=("GTGT", "TGTG"))
    ap.add_argument("--hardware", required=True, choices=("a100", "v6e"))
    ap.add_argument("--rid", type=int, default=7, choices=range(10))
    for k in ("target", "draft"):
        ap.add_argument("--" + k, required=True)
    ap.set_defaults(layout="split-draft")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--stdio", action="store_true")
    where.add_argument("--peer", nargs=argparse.REMAINDER)
    run(ap.parse_args())
