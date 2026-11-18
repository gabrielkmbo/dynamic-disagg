"""Qwen3 BF16 P/D engine for a single v6e replica (JAX 0.7.1)."""

import hashlib
import json
import math
import re
from functools import partial
from importlib.metadata import version
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.pallas.ops.tpu import splash_attention
from safetensors import safe_open

BF16 = jnp.bfloat16
HEADS, KV_HEADS, D = 32, 8, 128
TILE = 128
EPS = 1e-6
THETA = 1_000_000


def run_metadata(directory):
    """Identify the code, runtime and local Hugging Face checkpoint for a run."""
    directory = Path(directory).resolve()
    metadata = directory / ".cache/huggingface/download/config.json.metadata"
    revision = None
    if metadata.is_file():
        with metadata.open() as f:
            revision = f.readline().strip()
    elif directory.parent.name == "snapshots":
        revision = directory.name
    return {
        "model_revision": revision
        if re.fullmatch("[0-9a-f]{40}", revision or "")
        else None,
        "checkpoint_path": str(directory),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime_versions": {
            p: version(p) for p in ("jax", "jaxlib", "libtpu", "safetensors")
        },
    }


def bucket(length):
    return math.ceil(length / TILE) * TILE


def rms(x, scale):
    y = x.astype(jnp.float32)
    return (y * lax.rsqrt(jnp.mean(y * y, axis=-1, keepdims=True) + EPS)).astype(
        x.dtype
    ) * scale


def rotate(x, positions):
    omega = THETA ** (-jnp.arange(0, D, 2, dtype=jnp.float32) / D)
    angles = positions[..., None, None] * omega
    cos, sin = jnp.cos(angles).astype(x.dtype), jnp.sin(angles).astype(x.dtype)
    a, b = jnp.split(x, 2, -1)
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), -1)


def qkv(x, w, positions):
    packed = rms(x, w["input_norm"]) @ w["qkv"]
    h = packed.reshape(*x.shape[:-1], HEADS + 2 * KV_HEADS, D)
    q, k, v = jnp.split(h, [HEADS, HEADS + KV_HEADS], -2)
    return (
        rotate(rms(q, w["q_norm"]), positions),
        rotate(rms(k, w["k_norm"]), positions),
        v,
    )


def feedforward(x, attention, w):
    x = x + attention.reshape(x.shape) @ w["o"]
    gate, up = jnp.split(rms(x, w["post_norm"]) @ w["gate_up"], 2, -1)
    return x + (jax.nn.silu(gate) * up) @ w["down"]


def splash(width, group=1):
    mask = splash_attention.CausalMask((width * group, width))
    if group > 1:
        # Queries sharing a KV head have the same causal time coordinate.
        mask.q_sequence = np.repeat(np.arange(width, dtype=np.int32), group)
    return splash_attention.make_splash_mha(
        splash_attention.MultiHeadMask([mask] * (HEADS // group)),
        head_shards=1,
        q_seq_shards=1,
        block_sizes=splash_attention.BlockSizes(
            block_q=math.gcd(width * group, 512),
            block_kv=math.gcd(width, 512),
            block_kv_compute=TILE,
        ),
    )


@jax.jit
def prefill(model, token_ids, lengths):
    """Causal [B,T] token IDs with valid prefixes given by true lengths [B]."""
    if (
        token_ids.ndim != 2
        or lengths.shape != token_ids.shape[:1]
        or not token_ids.shape[1]
    ):
        raise ValueError("expected a nonempty token matrix and one length per row")
    seq = bucket(token_ids.shape[1])
    token_ids = jnp.pad(token_ids, ((0, 0), (0, seq - token_ids.shape[1])))
    positions = jnp.arange(seq)[None, :]

    def layer(x, w):
        q, k, v = qkv(x, w, positions)
        # Pack GQA heads into the query axis when the sequence alone cannot fill
        # a 512-row tile. This keeps contiguous KV heads and avoids KV replication.
        group = 1 if seq % 512 == 0 else HEADS // KV_HEADS
        b = x.shape[0]
        if group > 1:
            q = q.reshape(b, seq, KV_HEADS, group, D).transpose(0, 2, 1, 3, 4)
            q = q.reshape(b, KV_HEADS, seq * group, D)
        else:
            q = q.swapaxes(1, 2)
        k, v = k.swapaxes(1, 2), v.swapaxes(1, 2)
        # SplashAttention expects pre-scaled queries; causal masking makes
        # right padding invisible to all real tokens.
        a = jax.vmap(splash(seq, group))(q * (D**-0.5), k, v)
        if group > 1:
            a = a.reshape(b, KV_HEADS, seq, group, D).transpose(0, 2, 1, 3, 4)
        else:
            a = a.swapaxes(1, 2)
        return feedforward(x, a, w), (k, v)

    x, cache = lax.scan(layer, model["embed"][token_ids], model["layers"])
    last = x[jnp.arange(x.shape[0]), lengths - 1]
    return rms(last, model["norm"]) @ model["lm_head"], cache


@partial(jax.jit, donate_argnums=(3,))
def _decode(model, token_ids, lengths, cache):
    """Append one token per row. Layout per K and V [L,B,Hkv,capacity,D]."""
    b = token_ids.shape[0]

    def layer(x, args):
        w, kc, vc = args
        q, k, v = qkv(x, w, lengths)
        rows = jnp.arange(b)
        kc = kc.at[rows, :, lengths, :].set(k)
        vc = vc.at[rows, :, lengths, :].set(v)
        # A decode query has only one row, so dense GQA's score workspace is
        # linear in context. Fixed slots require no page table or DMA gather.
        a = jax.nn.dot_product_attention(
            q[:, None],
            kc.swapaxes(1, 2),
            vc.swapaxes(1, 2),
            key_value_seq_lengths=lengths + 1,
            implementation="xla",
        )[:, 0]
        return feedforward(x, a.astype(BF16), w), (kc, vc)

    x, new_cache = lax.scan(layer, model["embed"][token_ids], (model["layers"], *cache))
    return rms(x, model["norm"]) @ model["lm_head"], new_cache


def decode(model, token_ids, lengths, cache):
    """Consumes the old cache buffers. Use only the returned cache afterward."""
    lengths = np.asarray(lengths, dtype=np.int32)
    capacity = cache[0].shape[-2]
    if (
        lengths.shape != token_ids.shape
        or np.any(lengths < 0)
        or np.any(lengths >= capacity)
    ):
        raise ValueError("one free KV position required for each input token")
    return _decode(
        model, token_ids, jnp.asarray(lengths, device=token_ids.device), cache
    )


def pack(cache, row, seq):
    """Assignment 2 wire tensor: BF16 [layer,2,kv_head,valid_seq,head_dim]."""
    if not 0 <= row < cache[0].shape[1] or not 0 < seq <= cache[0].shape[-2]:
        raise ValueError("row or valid length is outside this cache")
    return jnp.stack([c[:, row, :, :seq] for c in cache], axis=1)


def admit(wires, capacity, device):
    """Build a uniform-capacity decode batch from variable-length wire tensors."""
    size = bucket(capacity)
    if not wires or any(
        w.ndim != 5
        or w.shape[:3] != (36, 2, KV_HEADS)
        or w.shape[-1] != D
        or not 0 < w.shape[-2] < capacity
        or w.dtype != BF16
        for w in wires
    ):
        raise ValueError("invalid packed BF16 cache or insufficient decode capacity")
    with jax.default_device(device):
        padded = [
            jnp.pad(
                jax.device_put(w, device),
                ((0, 0), (0, 0), (0, 0), (0, size - w.shape[-2]), (0, 0)),
            )
            for w in wires
        ]
        batched = jnp.stack(padded, axis=1)
        return (batched[:, :, 0], batched[:, :, 1])


def load_model(directory, device):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if (
        config["model_type"],
        config["num_attention_heads"],
        config["num_key_value_heads"],
        config["head_dim"],
        config["rope_theta"],
        config["rms_norm_eps"],
        config["num_hidden_layers"],
    ) != ("qwen3", HEADS, KV_HEADS, D, THETA, EPS, 36):
        raise ValueError("expected the Qwen3-8B model configuration")
    mapping = {
        "input_norm": ["input_layernorm"],
        "post_norm": ["post_attention_layernorm"],
        "q_norm": ["self_attn.q_norm"],
        "k_norm": ["self_attn.k_norm"],
        "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        "o": ["self_attn.o_proj"],
        "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
        "down": ["mlp.down_proj"],
    }
    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def get(name):
        with safe_open(directory / index[name], framework="np") as shard:
            tensor = shard.get_tensor(name)
        if tensor.dtype != BF16:
            raise ValueError(f"expected BF16 weights for {name}")
        return tensor

    weights = {}
    for name, fields in mapping.items():
        layers = []
        for layer in range(config["num_hidden_layers"]):
            pieces = [get(f"model.layers.{layer}.{field}.weight") for field in fields]
            flat = pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=0)
            layers.append(flat.T if flat.ndim == 2 else flat)
        weights[name] = jax.device_put(np.stack(layers), device).block_until_ready()
    return {
        "layers": weights,
        "embed": jax.device_put(get("model.embed_tokens.weight"), device),
        "norm": jax.device_put(get("model.norm.weight"), device),
        "lm_head": jax.device_put(
            np.ascontiguousarray(get("lm_head.weight").T), device
        ),
    }
