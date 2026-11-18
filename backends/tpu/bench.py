"""Full Qwen3 stage timing, GQA correctness and optional XProf capture."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import engine


def timed(fn):
    start = time.perf_counter()
    result = jax.block_until_ready(fn())
    return result, 1000 * (time.perf_counter() - start)


def run(src_model, dst_model, src, dst, batch, length, samples, profile):
    width = engine.bucket(length)
    rows = np.arange(batch)
    lengths = (length - rows % min(length, 7)).astype(np.int32)
    ids = np.random.default_rng(29).integers(1, 12000, (batch, width), dtype=np.int32)
    input_ids, input_lens = jax.device_put((ids, lengths), src)

    def prefill():
        return engine.prefill(src_model, input_ids, input_lens)

    # Drop the previous cache before each run. Two simultaneous B64 caches
    # would crowd out the model on a 32 GiB chip.
    pre_ms = []
    for i in range(samples + 1):
        (logits, cache), ms = timed(prefill)
        pre_ms.append(ms)
        if i < samples:
            del cache
    first = np.asarray(logits.argmax(-1)).astype(np.int32)
    token = jax.device_put(first, dst)
    kv, copy_ms = timed(lambda source_cache=cache: jax.device_put(source_cache, dst))
    del cache
    pad = engine.bucket(length + samples + 2) - width
    if pad:
        kv = tuple(jnp.pad(c, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0))) for c in kv)
    jax.block_until_ready(kv)
    decode_ms = []
    for i in range(samples + 1):
        (out, kv), ms = timed(
            lambda old_cache=kv: engine.decode(dst_model, token, lengths + i, old_cache)
        )
        decode_ms.append(ms)
        if i == 0:
            observed = np.asarray(out).astype(np.float32)
        token = out.argmax(-1).astype(jnp.int32)
        token.block_until_ready()

    if profile:
        with jax.profiler.trace(str(profile)):
            jax.block_until_ready(prefill())
            jax.block_until_ready(
                engine.decode(dst_model, token, lengths + samples + 1, kv)
            )
    del kv

    # Independently recompute every row including its first generated token.
    # Oracle chunking bounds memory and exercises different batch shapes.
    reference = []
    for start in range(0, batch, 4):
        lens = lengths[start : start + 4]
        extended = np.zeros((len(lens), engine.bucket(length + 1)), dtype=np.int32)
        # Change the right padding as well, so a visible padded key fails the oracle.
        extended[:, :width] = np.where(
            np.arange(width) < lens[:, None], ids[start : start + 4], 0
        )
        extended[np.arange(len(lens)), lens] = first[start : start + 4]
        out, oracle_cache = engine.prefill(
            src_model, *jax.device_put((extended, lens + 1), src)
        )
        reference.append(np.asarray(out).astype(np.float32))
        del oracle_cache
    ref = np.concatenate(reference)
    rel = float(np.linalg.norm(observed - ref) / np.linalg.norm(ref))
    row_rel = np.linalg.norm(observed - ref, axis=1) / np.linalg.norm(ref, axis=1)
    disagrees = observed.argmax(1) != ref.argmax(1)
    top_two = np.partition(ref[disagrees], -2, axis=1)[:, -2:]
    if not np.isfinite(row_rel).all() or row_rel.max() > 0.035:
        raise RuntimeError(
            f"incremental decoding differs from full prefill: max row rel L2 {row_rel.max()}"
        )
    return {
        "batch": batch,
        "max_length": length,
        "min_length": int(lengths.min()),
        "cold_prefill_ms": pre_ms[0],
        "cold_decode_ms": decode_ms[0],
        "prefill_ms": pre_ms[1:],
        "decode_ms": decode_ms[1:],
        "bucket_copy_ms": copy_ms,
        "bucket_bytes": 2 * 36 * batch * 8 * width * 128 * 2,
        "relative_logit_l2": rel,
        "max_row_relative_logit_l2": float(row_rel.max()),
        "greedy_fraction": float((~disagrees).mean()),
        "reference_top_two_margin_when_different": (
            top_two[:, 1] - top_two[:, 0]
        ).tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument(
        "--cases", default="1x127,3x193,1x722,1x1651,1x4000,64x65,17x513,64x722"
    )
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--profile", type=Path, help="XProf trace for the first shape")
    a = p.parse_args()
    metadata = engine.run_metadata(a.weights)
    src, dst = jax.devices("tpu")[:2]
    model = engine.load_model(a.weights, src)
    dm = jax.block_until_ready(jax.device_put(model, dst))
    for i, case in enumerate(a.cases.split(",")):
        b, s = map(int, case.split("x"))
        if min(b, s, a.samples) < 1:
            p.error("positive batch, length and samples required")
        result = run(
            model, dm, src, dst, b, s, a.samples, a.profile if i == 0 else None
        )
        print(json.dumps({**metadata, **result}), flush=True)


if __name__ == "__main__":
    main()
