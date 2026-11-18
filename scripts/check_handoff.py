"""Export a GPU or TPU prefill cache and optionally verify a peer's greedy continuation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from constants import (
    HEAD_DIM,
    MAX_SEQ_LEN,
    MODEL_REVISION,
    NUM_KV_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
)


def read_fixture(path):
    meta = json.loads(path.read_text())
    ids, tokens = meta["input_ids"], meta["tokens"]
    if not ids or len(tokens) < 2 or len(ids) + len(tokens) > MAX_SEQ_LEN:
        raise ValueError(
            "fixture must contain a prompt and a continuation that exercises decode"
        )
    if any(type(t) is not int or not 0 <= t < VOCAB_SIZE for t in [*ids, *tokens]):
        raise ValueError("invalid fixture token ID")
    shape = [NUM_LAYERS, 2, NUM_KV_HEADS, len(ids), HEAD_DIM]
    if (
        meta["model_revision"] != MODEL_REVISION
        or meta["dtype"] != "bfloat16-le"
        or meta["shape"] != shape
        or meta["first_token"] != tokens[0]
    ):
        raise ValueError("peer checkpoint, layout or first token does not match")
    binary = path.with_suffix(".bin")
    if binary.stat().st_size != 2 * math.prod(shape):
        raise ValueError("peer payload size does not match its BF16 shape")
    raw = binary.read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("peer payload checksum mismatch")
    return ids, tokens, raw


def gpu_handoff(ids, expected, peer):
    import numpy as np
    import torch
    from system.engine import Engine, Mode
    from transfer import finish_recv_kv, pack_kv

    with torch.inference_mode():
        device = torch.device("cuda:0")
        mode = Mode.MIXED if expected is not None else Mode.PREFILL_ONLY
        engine = Engine(mode, device, max_slots=1)
        first, cache = engine.prefill(ids)
        tokens = engine.generate_reference(
            ids, len(expected) if expected is not None else 3
        )
        if first != tokens[0] or (expected is not None and tokens != expected):
            raise ValueError(
                f"local greedy reference {tokens} differs from first={first} or peer={expected}"
            )
        if peer is not None:
            if hasattr(engine.batch, "warmup"):
                engine.batch.warmup()
            bits = np.frombuffer(peer, dtype="<u2").astype(np.uint16)
            wire = torch.from_numpy(bits).view(torch.bfloat16).to(device)
            engine.admit(0, finish_recv_kv(wire, len(ids)), first, len(tokens))
            observed = [first] + [engine.decode_step()[0] for _ in tokens[1:]]
            if observed != expected:
                raise ValueError(
                    f"imported KV produced {observed}, expected {expected}"
                )
        packed = pack_kv(cache, 0, len(ids))
        raw = (
            packed.cpu().view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        )
    return tokens, raw


def tpu_handoff(weights, ids, expected, peer):
    import jax
    import ml_dtypes
    import numpy as np
    from backends.tpu import engine

    metadata = weights / ".cache/huggingface/download/config.json.metadata"
    revision = metadata.read_text().splitlines()[0] if metadata.is_file() else weights.resolve().name
    if revision != MODEL_REVISION:
        raise ValueError("TPU weights must be a local download or snapshot of the pinned revision")
    device = jax.devices("tpu")[0]
    model = engine.load_model(weights, device)
    length = np.array([len(ids)], dtype=np.int32)
    padded = np.zeros((1, engine.bucket(len(ids))), dtype=np.int32)
    padded[0, :len(ids)] = ids
    logits, cache = engine.prefill(model, *jax.device_put((padded, length), device))
    first = int(np.asarray(logits).argmax())
    wire = engine.pack(cache, 0, len(ids))
    count = len(expected) if expected else 3

    def continuation(kv_wire):
        kv = engine.admit([kv_wire], len(ids) + count, device)
        tokens = [first]
        for step in range(count - 1):
            token = jax.device_put(np.array(tokens[-1:], dtype=np.int32), device)
            out, kv = engine.decode(model, token, length + step, kv)
            tokens.append(int(np.asarray(out).argmax()))
        return tokens

    tokens = continuation(wire)
    if peer is not None:
        bits = np.frombuffer(peer, dtype="<u2").astype(np.uint16, copy=False)
        imported = jax.device_put(bits.view(ml_dtypes.bfloat16).reshape(wire.shape), device)
        if tokens != expected or continuation(imported) != expected:
            raise ValueError("TPU local or imported KV differs from peer continuation")
    raw = np.asarray(wire).view(np.uint16).astype("<u2", copy=False).tobytes()
    return tokens, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="output .json manifest and sibling .bin"
    )
    parser.add_argument(
        "--fixture", type=Path, help="peer .json manifest with sibling .bin"
    )
    parser.add_argument("--weights", type=Path, help="use TPU and this pinned checkpoint directory")
    args = parser.parse_args()
    if args.out.suffix != ".json" or (args.fixture and args.fixture.suffix != ".json"):
        parser.error("use .json manifest paths")
    if args.fixture and args.fixture.resolve() == args.out.resolve():
        parser.error("choose distinct input and output manifests")

    # Match the original handoff fixture when the GPU is the first producer.
    ids, expected, peer = (
        read_fixture(args.fixture)
        if args.fixture
        else ([785, 6864, 315, 9625, 374], None, None)
    )

    if args.weights:
        tokens, raw = tpu_handoff(args.weights, ids, expected, peer)
    else:
        tokens, raw = gpu_handoff(ids, expected, peer)
    manifest = dict(
        model_revision=MODEL_REVISION,
        input_ids=ids,
        tokens=tokens,
        first_token=tokens[0],
        shape=[NUM_LAYERS, 2, NUM_KV_HEADS, len(ids), HEAD_DIM],
        dtype="bfloat16-le",
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".bin").write_bytes(raw)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "manifest": str(args.out),
                "bytes": len(raw),
                "tokens": tokens,
                "peer_verified": peer is not None,
                "sha256": manifest["sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
