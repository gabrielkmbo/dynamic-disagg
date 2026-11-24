"""Native Qwen3 BF16 block verification and draft profiling on TPU v6e."""

import argparse
import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backends.tpu import engine as frozen
from system.engine import make_prompt
from native_cross import propose, requests, serve

WORKLOADS = ("A", "B", "C", "gimlet-model", "gimlet-coding")


def load_weights(directory, chip):
    """Keep the target loader and target prefill identical to the frozen service."""
    directory = Path(directory)
    cfg = json.loads((directory / "config.json").read_text())
    if cfg["num_hidden_layers"] == 36 and cfg["hidden_size"] == 4096:
        return frozen.load_model(directory, chip), True
    if not (
        cfg["model_type"] == "qwen3"
        and cfg["head_dim"] == frozen.D
        and cfg["rms_norm_eps"] == frozen.EPS
        and cfg["rope_theta"] == frozen.THETA
        and cfg["tie_word_embeddings"]
    ):
        raise ValueError("unsupported Qwen3 draft architecture")
    index = directory / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else {}

    def get(name):
        with safe_open(directory / files.get(name, "model.safetensors"), framework="np") as shard:
            a = shard.get_tensor(name)
            if a.dtype != jnp.bfloat16:
                raise ValueError(f"expected BF16 tensor {name}")
            return a

    fields = {
        "input_norm": ["input_layernorm"],
        "post_norm": ["post_attention_layernorm"],
        "q_norm": ["self_attn.q_norm"],
        "k_norm": ["self_attn.k_norm"],
        "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        "o": ["self_attn.o_proj"],
        "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
        "down": ["mlp.down_proj"],
    }
    layers = {}
    for name, keys in fields.items():
        stack = []
        for i in range(cfg["num_hidden_layers"]):
            parts = [get(f"model.layers.{i}.{key}.weight") for key in keys]
            weight = np.concatenate(parts) if len(parts) > 1 else parts[0]
            stack.append(weight.T if weight.ndim == 2 else weight)
        layers[name] = jax.device_put(np.stack(stack), chip).block_until_ready()
    embed = get("model.embed_tokens.weight")
    return {
        "layers": layers,
        "embed": jax.device_put(embed, chip),
        "lm_head": jax.device_put(np.ascontiguousarray(embed.T), chip),
        "norm": jax.device_put(get("model.norm.weight"), chip),
    }, False


def project(x, w, pos):
    dim = w["q_norm"].size
    heads = w["o"].shape[0] // dim
    kv_heads = (w["qkv"].shape[1] // dim - heads) // 2
    h = (frozen.rms(x, w["input_norm"]) @ w["qkv"]).reshape(x.shape[0], heads + 2 * kv_heads, dim)
    q, k, v = jnp.split(h, [heads, heads + kv_heads], axis=1)
    return (
        frozen.rotate(frozen.rms(q, w["q_norm"]), pos),
        frozen.rotate(frozen.rms(k, w["k_norm"]), pos),
        v,
    )


def ffn(x, a, w):
    x = x + a.reshape(x.shape[0], -1) @ w["o"]
    g, u = jnp.split(frozen.rms(x, w["post_norm"]) @ w["gate_up"], 2, axis=-1)
    return x + (jax.nn.silu(g) * u) @ w["down"]


@jax.jit
def draft_prefill(model, ids):
    pos = jnp.arange(ids.size)

    def layer(x, w):
        q, k, v = project(x, w, pos)
        a = jax.nn.dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        return ffn(x, a.astype(frozen.BF16), w), (k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None])

    x, cache = lax.scan(layer, model["embed"][ids], model["layers"])
    return frozen.rms(x[-1], model["norm"]) @ model["lm_head"], cache


@partial(jax.jit, donate_argnums=(3,), static_argnames=("return_logits",))
def append(model, ids, start, cache, *, return_logits=False):
    """Score a causal block against a cached prefix; start is the rollback cursor."""
    pos = start + jnp.arange(ids.size)
    cap = cache[0].shape[-2]
    causal = jnp.arange(cap)[None, :] <= pos[:, None]

    def layer(x, operands):
        w, kc, vc = operands
        q, k, v = project(x, w, pos)
        kc = kc.at[0, :, pos, :].set(k)
        vc = vc.at[0, :, pos, :].set(v)
        a = jax.nn.dot_product_attention(
            q[None], kc.swapaxes(1, 2), vc.swapaxes(1, 2), mask=causal[None, None], implementation="xla"
        )[0]
        return ffn(x, a.astype(frozen.BF16), w), (kc, vc)

    x, kv = lax.scan(layer, model["embed"][ids], (model["layers"], *cache))
    logits = frozen.rms(x, model["norm"]) @ model["lm_head"]
    return (logits if return_logits else jnp.argmax(logits, axis=-1)), kv


@partial(jax.jit, static_argnums=(1,))
def fit_cache(cache, capacity):
    return tuple(
        jnp.pad(
            x[..., :capacity, :], ((0, 0), (0, 0), (0, 0), (0, max(0, capacity - x.shape[-2])), (0, 0))
        )
        for x in cache
    )


@partial(jax.jit, donate_argnums=(3,))
def _verify_prefix(model, inputs, start, cache):
    width = inputs.size
    predictions = jnp.zeros_like(inputs)

    def more(state):
        i, matched, _, _ = state
        return (i < width) & matched

    def step(state):
        i, _, outputs, kv = state
        token = jax.lax.dynamic_slice(inputs, (i,), (1,))
        logits, kv = frozen._decode(model, token, (start + i)[None], kv)
        result = jnp.argmax(logits[0]).astype(inputs.dtype)
        outputs = outputs.at[i].set(result)
        matched = (i + 1 == width) | (result == inputs[jnp.minimum(i + 1, width - 1)])
        return i + 1, matched, outputs, kv

    count, _, predictions, cache = jax.lax.while_loop(
        more, step, (0, True, predictions, cache)
    )
    return count, predictions, cache


def frozen_verify(model, cache, tokens, start, chip):
    """Append only the accepted prefix plus one correction/bonus, in one dispatch."""
    if not tokens or start < 0 or start + len(tokens) > cache[0].shape[-2]:
        raise ValueError("invalid speculative block for allocated KV capacity")
    inputs = jax.device_put(np.array(tokens, np.int32), chip)
    count, predictions, cache = _verify_prefix(
        model, inputs, jax.device_put(np.int32(start), chip), cache
    )
    n, predictions = jax.device_get((count, predictions))
    return predictions[: int(n)].tolist(), cache


class Runner:
    def __init__(self, directory, chip):
        self.name = Path(directory).name
        self.chip = chip
        self.pad_width = 0
        self.serial_verify = False
        self.model, self.target = load_weights(directory, chip)
        self.frozen_target = self.target
        self.revision = frozen.run_metadata(directory)["model_revision"]

    def start(self, tokens, capacity):
        ids = jax.device_put(np.array(tokens, np.int32), self.chip)
        if self.target:
            padded = jnp.pad(ids, (0, frozen.bucket(ids.size) - ids.size))
            out, cache = frozen.prefill(
                self.model, padded[None], jax.device_put(np.array([ids.size], np.int32), self.chip)
            )
        else:
            out, cache = draft_prefill(self.model, ids)
        self.cache = jax.block_until_ready(fit_cache(cache, capacity))
        return int(np.asarray(out).reshape(-1).argmax())

    def admit(self, data, shape, capacity):
        # Preserve all BF16 bits on the incoming wire and on device admission.
        layers, pair, heads, seq, dim = shape
        blocks, _, projected = self.model["layers"]["qkv"].shape
        query_width = self.model["layers"]["o"].shape[1]
        expected_heads = (projected - query_width) // (2 * frozen.D)
        if (layers, pair, heads, dim) != (
            blocks,
            2,
            expected_heads,
            frozen.D,
        ) or not 0 < seq <= capacity:
            raise ValueError("incompatible draft KV layout")
        host = np.frombuffer(data, dtype="<u2").view(jnp.bfloat16).reshape(shape)
        wire = jax.device_put(host, self.chip)
        self.cache = jax.block_until_ready(fit_cache((wire[:, 0, None], wire[:, 1, None]), capacity))

    def propose(self, *args):
        return propose(self, *args)

    def verify(self, tokens, start):
        if self.frozen_target:
            predictions, self.cache = frozen_verify(self.model, self.cache, tokens, start, self.chip)
            return predictions
        if not self.serial_verify:
            return self.block(tokens, start)
        # No later candidate can be accepted after its predecessor disagrees.
        predictions = []
        for i, token in enumerate(tokens):
            prediction = self.block([token], start + i)[0]
            predictions.append(prediction)
            if i + 1 < len(tokens) and prediction != tokens[i + 1]:
                break
        return predictions

    def block(self, tokens, start):
        if self.frozen_target:
            # Teacher forcing scores every input. Verification can stop on a rejection.
            predictions = []
            for i, token in enumerate(tokens):
                ids = jax.device_put(np.array([token], np.int32), self.chip)
                logits, self.cache = frozen.decode(self.model, ids, [start + i], self.cache)
                predictions.append(int(np.asarray(logits.argmax(-1)).item()))
            return predictions
        # Give AR and verification the same compiled matmul shape when requested.
        # Padded future tokens are causally invisible and are overwritten at rollback.
        padded = list(tokens) + [0] * max(0, self.pad_width - len(tokens))
        ids = jax.device_put(np.array(padded, np.int32), self.chip)
        pos = jax.device_put(np.int32(start), self.chip)
        predictions, self.cache = append(self.model, ids, pos, self.cache)
        return np.asarray(jax.block_until_ready(predictions))[: len(tokens)].tolist()


@partial(jax.jit, static_argnums=(2, 3))
def ngram(history, length, n, width):
    """Most recent earlier occurrence of the final n tokens with a following token."""
    positions = jnp.arange(history.size)
    key = lax.dynamic_slice(history, (length - n,), (n,))
    matches = positions + n < length
    for j in range(n):
        matches = matches & (jnp.take(history, positions + j, mode="clip") == key[j])
    match = jnp.max(jnp.where(matches, positions, -1))
    available = jnp.where(match >= 0, jnp.minimum(width, length - (match + n)), 0)
    return jnp.take(history, match + n + jnp.arange(width), mode="clip"), available


def elapsed(fn):
    before = time.perf_counter_ns()
    value = fn()
    return value, (time.perf_counter_ns() - before) / 1e6


def profile(args, runner, emit):
    for w in args.workloads:
        isl, osl = args.shapes[w]
        prompt = args.prompt_fn(w, isl, 1234)
        cap = frozen.bucket(isl + osl + max(args.widths) + 1)
        for _ in range(2):
            first = runner.start(prompt, cap)
        costs = [elapsed(lambda: runner.start(prompt, cap))[1] for _ in range(args.samples)]
        common = dict(
            workload=w,
            isl=isl,
            osl=osl,
            model=runner.name,
            model_revision=runner.revision,
            device="v6e",
            batch=1,
            cache_capacity=cap,
        )
        emit(
            dict(
                kind="profile",
                role="prefill",
                width=isl,
                ms=statistics.median(costs),
                samples_ms=costs,
                **common,
            )
        )
        for width in sorted(set([1] + [k + 1 for k in args.widths])):
            # Keep the prefix fixed. Every call overwrites its own speculative suffix.
            values = [first] + prompt[-(width - 1) :] if width > 1 else [first]
            for _ in range(2):
                predictions = runner.block(values, isl)
            costs = [elapsed(lambda: runner.block(values, isl))[1] for _ in range(args.samples)]
            sequential = [runner.block([t], isl + j)[0] for j, t in enumerate(values)]
            emit(
                dict(
                    kind="profile",
                    role="append",
                    width=width,
                    ms=statistics.median(costs),
                    samples_ms=costs,
                    matches_single_token=sum(x == y for x, y in zip(predictions, sequential)),
                    positions_checked=width,
                    **common,
                )
            )

        if runner.target:
            generated = [first]
            for j in range(min(osl - 1, 63)):
                generated.append(runner.block(generated[-1:], isl + j)[0])
            hist = np.zeros(frozen.bucket(isl + len(generated)), np.int32)
            hist[: isl + len(generated)] = prompt + generated
            history = jax.device_put(hist, runner.chip)
            for width in (4, 8):

                def lookup(length):
                    return jax.block_until_ready(
                        ngram(history, jax.device_put(np.int32(length), runner.chip), 3, width)
                    )

                lookup(isl)
                costs, emitted = [], []
                for j in range(len(generated)):
                    (_, count), ms = elapsed(lambda: lookup(isl + j + 1))
                    costs.append(ms)
                    emitted.append(int(count))
                emit(
                    dict(
                        kind="profile",
                        role="ngram",
                        width=width,
                        ngram_order=3,
                        ms=statistics.median(costs),
                        samples_ms=costs,
                        n_hits=sum(v > 0 for v in emitted),
                        emitted=emitted,
                        **common,
                    )
                )


def oracle(args, runner, emit):
    """Compare every width-one decision with the frozen service's native decode."""
    if not runner.target:
        raise ValueError("the frozen oracle requires Qwen3-8B")
    for w in args.workloads:
        isl, osl = args.shapes[w]
        for rid in args.rids:
            tokens = args.prompt_fn(w, isl, 1234 + rid)
            length = min(args.output_limit or osl, osl)
            cap = frozen.bucket(isl + osl + max(args.widths) + 1)
            first = runner.start(tokens, cap)
            predictions = [first]
            for i in range(length - 1):
                predictions += runner.block(predictions[-1:], isl + i)
            greedy = [runner.start(tokens, cap)]
            differences = []
            # Teacher force the same exact prefix to localize BF16 kernel differences.
            for i in range(length - 1):
                ids = jax.device_put(np.array(predictions[i : i + 1], np.int32), runner.chip)
                logits, runner.cache = frozen.decode(runner.model, ids, [isl + i], runner.cache)
                greedy.append(int(np.asarray(logits).argmax()))
                if greedy[-1] != predictions[i + 1]:
                    differences.append(i + 1)
            emit(
                dict(
                    kind="oracle",
                    workload=w,
                    rid=rid,
                    isl=isl,
                    checked=length,
                    target_revision=runner.revision,
                    diff_positions=differences,
                )
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["profile", "request", "serve", "oracle"], default="profile")
    ap.add_argument("--verify-layout", choices=["frozen", "natural", "padded", "serial"], default="frozen",
                    help="Use the frozen target by default. Other layouts reproduce earlier comparisons.")
    ap.add_argument("--draft", type=Path)
    ap.add_argument("--rids", nargs="+", type=int, default=[0])
    ap.add_argument("--output-limit", type=int)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=["A", "B", "C"])
    ap.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4, 5, 8, 10, 20, 40])
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.mode != "serve" and args.out is None:
        ap.error("--out is required when writing measurements")
    if args.mode == "request" and args.draft is None:
        ap.error("--draft is required for speculative requests")
    if min(args.widths) < 0 or args.samples < 1:
        ap.error("widths must be nonnegative and sample count positive")
    if args.mode != "serve":
        from native_sd import shapes

        args.shapes = {w: shapes(w) for w in args.workloads}
    if any(w.startswith("gimlet-") for w in args.workloads):
        from native_sd import make_input
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        args.prompt_fn = lambda w, n, seed: make_input(w, n, seed, tokenizer)
    else:
        args.prompt_fn = lambda w, n, seed: make_prompt(n, seed)
    runner = Runner(args.model, jax.devices("tpu")[0])
    runner.frozen_target = runner.target and args.verify_layout == "frozen"
    if args.verify_layout == "padded":
        runner.pad_width = max(args.widths) + 1
    runner.serial_verify = args.verify_layout == "serial"
    if args.mode == "serve":
        runner.name = "v6e"
        serve(runner)
        return
    with args.out.open("x") as output:

        def emit(row):
            output.write(json.dumps(dict(verify_layout=args.verify_layout, **row)) + "\n")
            output.flush()

        if args.mode == "profile":
            profile(args, runner, emit)
        elif args.mode == "oracle":
            oracle(args, runner, emit)
        else:
            draft = Runner(args.draft, runner.chip)
            runner.name = draft.name = "v6e"
            requests(args, runner, draft, args.shapes, args.prompt_fn, frozen.bucket, emit)


if __name__ == "__main__":
    main()
