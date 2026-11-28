"""Verify a speculative token block with causal one-query attention and shared weight reads."""

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from backends.tpu import engine as f


STAGES = "QOUDH"  # packed Q/K/V, attention output, gate/up, down, vocabulary head


def row(fn, *inputs):
    return lax.map(lambda items: fn(*(v[None] for v in items))[0], inputs)


def linear(x, weight, style):
    if style == "grouped":
        return x @ weight
    if style == "transposed":
        return (weight.T @ x.T).T
    if style == "batched":
        # An independent 1-by-K dot for each row. The weight broadcast is virtual.
        w = jnp.broadcast_to(weight, (x.shape[0], *weight.shape))
        return lax.dot_general(x[:, None], w, (((2,), (1,)), ((0,), (0,))))[:, 0]
    if style == "unrolled":
        return jnp.concatenate([x[i : i + 1] @ weight for i in range(x.shape[0])])
    if style == "singleton":
        return row(lambda a: a @ weight, x)
    raise ValueError(style)


def block(model, ids, start, cache, *, stages, style, inspect=False):
    """All input rows are teacher-forced simultaneously. The cursor controls rollback."""
    positions = start + jnp.arange(ids.size)

    def project(name, x, w):
        return linear(x, w, style if name in stages else "singleton")

    def layer(x, operands):
        w, kc, vc = operands
        if "Q" in stages:
            # Preserve frozen batch-one normalization and RoPE independently of dot shape.
            packed = project("Q", row(lambda a: f.rms(a, w["input_norm"]), x), w["qkv"])

            def unpack(arg):
                vector, pos = arg
                h = vector.reshape(1, f.HEADS + 2 * f.KV_HEADS, f.D)
                q, k, v = jnp.split(h, (f.HEADS, f.HEADS + f.KV_HEADS), axis=1)
                return (
                    f.rotate(f.rms(q, w["q_norm"]), pos[None])[0],
                    f.rotate(f.rms(k, w["k_norm"]), pos[None])[0],
                    v[0],
                )

            q, k, v = lax.map(unpack, (packed, positions))
        else:

            def qkv(arg):
                a, p = arg
                return tuple(t[0] for t in f.qkv(a[None], w, p[None]))

            q, k, v = lax.map(qkv, (x, positions))
        kc = lax.dynamic_update_slice_in_dim(kc, k.swapaxes(0, 1)[None], start, axis=2)
        vc = lax.dynamic_update_slice_in_dim(vc, v.swapaxes(0, 1)[None], start, axis=2)
        keys, values = kc.swapaxes(1, 2), vc.swapaxes(1, 2)

        def attend(i):
            return jax.nn.dot_product_attention(
                q[i][None, None],
                keys,
                values,
                key_value_seq_lengths=(positions[i] + 1)[None],
                implementation="xla",
            )[0, 0]

        attention = jnp.stack([attend(i) for i in range(ids.size)]).astype(f.BF16)
        if any(stage in stages for stage in "OUD"):
            attention2d = attention.reshape(x.shape)
            after = x + project("O", attention2d, w["o"])
            gate_up = project(
                "U", row(lambda a: f.rms(a, w["post_norm"]), after), w["gate_up"]
            )
            gate, up = jnp.split(gate_up, 2, axis=-1)
            activation = row(lambda a, b: jax.nn.silu(a) * b, gate, up)
            new_x = after + project("D", activation, w["down"])
        else:
            new_x = row(lambda a, b: f.feedforward(a, b, w), x, attention)
        outputs = (kc, vc, x, attention) if inspect else (kc, vc)
        return new_x, outputs

    final, outputs = lax.scan(layer, model["embed"][ids], (model["layers"], *cache))
    if "H" not in stages and not inspect:
        pred = lax.map(
            lambda a: jnp.argmax(
                f.rms(a[None], model["norm"]) @ model["lm_head"], axis=-1
            )[0],
            final,
        )
        return pred, outputs
    if "H" in stages:
        head = project(
            "H", row(lambda x: f.rms(x, model["norm"]), final), model["lm_head"]
        )
    else:
        head = row(lambda x: f.rms(x, model["norm"]) @ model["lm_head"], final)
    pred = jnp.argmax(head, axis=-1)
    if inspect:
        return pred, outputs[:2], (outputs[2], outputs[3], final, head)
    return pred, outputs


compute = jax.jit(block, static_argnames=("stages", "style", "inspect"))
serving = jax.jit(
    block, donate_argnums=(3,), static_argnames=("stages", "style", "inspect")
)


def install(target, stages, style):
    def verify(tokens, pos):
        ids = jax.device_put(np.asarray(tokens, np.int32), target.chip)
        start = jax.device_put(np.int32(pos), target.chip)
        predictions, target.cache = serving(
            target.model, ids, start, target.cache, stages=stages, style=style
        )
        pred = np.asarray(predictions).tolist()
        matched = next(
            (i for i, token in enumerate(tokens[1:]) if token != pred[i]),
            len(tokens) - 1,
        )
        return pred[: matched + 1]

    target.verify = verify
