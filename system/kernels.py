"""Ampere kernels for Qwen3 prefill and decode."""

from functools import cache
from pathlib import Path

import torch
import triton as tr
import triton.language as tl


@cache
def native_prefill():
    """Load once during worker warmup, before timed prefill calls."""
    from torch.utils.cpp_extension import load

    load(name="cs349e_prefill_qkv", sources=[str(Path(__file__).with_name("prefill_qkv.cu"))],
         extra_cuda_cflags=["-O3"], is_python_module=False)
    return torch.ops.cs349e_prefill.qkv.default


@tr.jit
def _norm(X, W, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + c, c < N, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) / N + EPS)
    # Match HF's BF16 rounding before multiplication by the norm weight.
    z = (x * scale).to(Y.dtype.element_ty).to(tl.float32)
    w = tl.load(W + c, c < N, 0).to(tl.float32)
    tl.store(Y + row * N + c, z * w, c < N)


def norm(x, weight, eps=1e-6):
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.shape[-1]
    _norm[(x.numel() // n,)](x, weight, y, n, eps, tr.next_power_of_2(n))
    return y


@tr.jit
def _silu(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    c = block * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X + row * N * 2 + c, c < N, 0).to(tl.float32)
    b = tl.load(X + row * N * 2 + N + c, c < N, 0).to(tl.float32)
    a = (a * tl.sigmoid(a)).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * N + c, a * b, c < N)


def silu_mul(x):
    n = x.shape[-1] // 2
    y = torch.empty((*x.shape[:-1], n), dtype=x.dtype, device=x.device)
    _silu[(x.numel() // (2 * n), tr.cdiv(n, 512))](x, y, n, 512)
    return y


@tr.jit
def _rope_store(
    Q,
    K,
    V,
    COS,
    SIN,
    POS,
    SLOTS,
    QC,
    KC,
    VC,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    D: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
):
    b, h = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    other = (d + D // 2) % D
    sign = tl.where(d < D // 2, -1.0, 1.0)
    pos = tl.load(POS + b)
    slot = tl.load(SLOTS + b)
    c = tl.load(COS + pos * D + d).to(tl.float32)
    s = tl.load(SIN + pos * D + d).to(tl.float32)
    q = tl.load(Q + (b * HQ + h) * D + d).to(tl.float32)
    qr = tl.load(Q + (b * HQ + h) * D + other).to(tl.float32) * sign
    a = (q * c).to(Q.dtype.element_ty).to(tl.float32)
    z = (qr * s).to(Q.dtype.element_ty).to(tl.float32)
    tl.store(QC + (b * HQ + h) * D + d, a + z)
    if h < HK:
        k = tl.load(K + (b * HK + h) * D + d).to(tl.float32)
        kr = tl.load(K + (b * HK + h) * D + other).to(tl.float32) * sign
        ka = (k * c).to(K.dtype.element_ty).to(tl.float32)
        kz = (kr * s).to(K.dtype.element_ty).to(tl.float32)
        v = tl.load(V + (b * HK + h) * D + d)
        dest = slot * SLOT_STRIDE + h * HEAD_STRIDE + pos * TOKEN_STRIDE + d
        tl.store(KC + dest, ka + kz, slot >= 0)
        tl.store(VC + dest, v, slot >= 0)


def rope_store(q, k, v, cos, sin, positions, slots, kc, vc):
    out = torch.empty_like(q)
    _rope_store[(q.shape[0], q.shape[1])](
        q,
        k,
        v,
        cos,
        sin,
        positions,
        slots,
        out,
        kc,
        vc,
        *kc.stride()[:3],
        q.shape[2],
        q.shape[1],
        k.shape[1],
        enable_fp_fusion=False,
    )
    return out


@tr.jit
def _attention(
    Q,
    K,
    V,
    POS,
    SLOTS,
    PART,
    LSE,
    S: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
):
    bh, split = tl.program_id(0), tl.program_id(1)
    b, h = bh // HQ, bh % HQ
    slot = tl.load(SLOTS + b)
    length = tl.load(POS + b) + 1
    t = split * TILE + tl.arange(0, TILE)
    d = tl.arange(0, D)
    q = tl.load(Q + bh * D + d).to(tl.float32)
    base = (tl.maximum(slot, 0) * HK + h // (HQ // HK)) * S * D
    valid = (t < length) & (t < S) & (slot >= 0)
    k = tl.load(K + base + t[:, None] * D + d[None, :], valid[:, None], 0).to(
        tl.float32
    )
    score = tl.sum(k * q[None, :], 1) * (D**-0.5)
    score = tl.where(valid, score, -float("inf"))
    m = tl.max(score, 0)
    m_safe = tl.where(m == -float("inf"), 0.0, m)
    p = tl.exp(score - m_safe)
    denom = tl.sum(p, 0)
    v = tl.load(V + base + t[:, None] * D + d[None, :], valid[:, None], 0).to(
        tl.float32
    )
    acc = tl.sum(v * p[:, None], 0) / tl.maximum(denom, 1e-20)
    tl.store(PART + (bh * SPLITS + split) * D + d, acc)
    tl.store(
        LSE + bh * SPLITS + split,
        tl.where(denom > 0, m_safe + tl.log(denom), -float("inf")),
    )


@tr.jit
def _merge(PART, LSE, OUT, D: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    lse = tl.load(LSE + bh * SPLITS + s, s < SPLITS, -float("inf"))
    m = tl.max(lse, 0)
    m = tl.where(m == -float("inf"), 0.0, m)
    w = tl.exp(lse - m)
    v = tl.load(
        PART + (bh * SPLITS + s[:, None]) * D + d[None, :], s[:, None] < SPLITS, 0
    )
    out = tl.sum(w[:, None] * v, 0) / tl.maximum(tl.sum(w, 0), 1e-20)
    tl.store(OUT + bh * D + d, out)


def attention(q, kc, vc, positions, slots, tile=256, warps=8):
    b, h, d = q.shape
    splits = tr.cdiv(kc.shape[2], tile)
    part = torch.empty((b * h, splits, d), dtype=torch.float32, device=q.device)
    lse = torch.empty((b * h, splits), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    _attention[(b * h, splits)](
        q,
        kc,
        vc,
        positions,
        slots,
        part,
        lse,
        kc.shape[2],
        h,
        kc.shape[1],
        d,
        splits,
        tile,
        num_warps=warps,
    )
    _merge[(b * h,)](part, lse, out, d, splits, tr.next_power_of_2(splits))
    return out


@tr.jit
def _attention_grouped(
    Q,
    K,
    V,
    POS,
    SLOTS,
    PART,
    LSE,
    S: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
):
    bh, split = tl.program_id(0), tl.program_id(1)
    b, h = bh // HK, bh % HK
    slot = tl.load(SLOTS + b)
    length = tl.load(POS + b) + 1
    r = tl.arange(0, 16)
    d = tl.arange(0, D)
    t = split * TILE + tl.arange(0, TILE)
    heads = h * (HQ // HK) + r
    q = tl.load(
        Q + (b * HQ + heads[:, None]) * D + d[None, :], r[:, None] < (HQ // HK), 0
    )
    base = tl.maximum(slot, 0) * SLOT_STRIDE + h * HEAD_STRIDE
    valid = (t < length) & (t < S) & (slot >= 0)
    k = tl.load(K + base + t[None, :] * TOKEN_STRIDE + d[:, None], valid[None, :], 0)
    score = tl.dot(q, k) * (D**-0.5)
    score = tl.where(valid[None, :], score, -float("inf"))
    m = tl.max(score, 1)
    m_safe = tl.where(m == -float("inf"), 0.0, m)
    p = tl.exp(score - m_safe[:, None])
    denom = tl.sum(p, 1)
    v = tl.load(V + base + t[:, None] * TOKEN_STRIDE + d[None, :], valid[:, None], 0)
    acc = tl.dot(p.to(v.dtype), v) / tl.maximum(denom[:, None], 1e-20)
    dest = ((b * HQ + heads[:, None]) * SPLITS + split) * D + d[None, :]
    tl.store(PART + dest, acc, r[:, None] < (HQ // HK))
    tl.store(
        LSE + (b * HQ + heads) * SPLITS + split,
        tl.where(denom > 0, m_safe + tl.log(denom), -float("inf")),
        r < (HQ // HK),
    )


@tr.jit
def _attention_pipelined(
    Q,
    K,
    V,
    POS,
    SLOTS,
    PART,
    LSE,
    S: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
):
    bh, split = tl.program_id(0), tl.program_id(1)
    b, h = bh // HK, bh % HK
    slot = tl.load(SLOTS + b)
    length = tl.load(POS + b) + 1
    r = tl.arange(0, 16)
    d = tl.arange(0, D)
    heads = h * (HQ // HK) + r
    q = tl.load(
        Q + (b * HQ + heads[:, None]) * D + d[None, :], r[:, None] < (HQ // HK), 0
    )
    base = tl.maximum(slot, 0) * SLOT_STRIDE + h * HEAD_STRIDE
    maximum = tl.full((16,), -float("inf"), tl.float32)
    denominator = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)
    # A slot can reserve thousands of tokens while its current context is short.
    remaining = tl.where(slot >= 0, length - split * TILE, 0)
    blocks = tl.cdiv(tl.maximum(0, tl.minimum(remaining, TILE)), 64)
    for block in range(blocks):
        t = split * TILE + block * 64 + tl.arange(0, 64)
        valid = (t < length) & (t < S) & (slot >= 0)
        k = tl.load(K + base + t[None, :] * TOKEN_STRIDE + d[:, None], valid[None, :], 0)
        score = tl.dot(q, k) * (D**-0.5)
        score = tl.where(valid[None, :], score, -float("inf"))
        updated = tl.maximum(maximum, tl.max(score, 1))
        safe = tl.where(updated == -float("inf"), 0.0, updated)
        alpha = tl.exp(maximum - safe)
        p = tl.exp(score - safe[:, None])
        denominator = denominator * alpha + tl.sum(p, 1)
        v = tl.load(V + base + t[:, None] * TOKEN_STRIDE + d[None, :], valid[:, None], 0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        maximum = updated
    acc = acc / tl.maximum(denominator[:, None], 1e-20)
    dest = ((b * HQ + heads[:, None]) * SPLITS + split) * D + d[None, :]
    tl.store(PART + dest, acc, r[:, None] < (HQ // HK))
    tl.store(
        LSE + (b * HQ + heads) * SPLITS + split,
        tl.where(denominator > 0, maximum + tl.log(denominator), -float("inf")),
        r < (HQ // HK),
    )


def grouped_attention(q, kc, vc, positions, slots, chunk=None, pipeline=None, warps=4):
    """Reuse each KV tile across Qwen's four query heads with tensor cores."""
    b, h, d = q.shape
    if chunk is None:
        # Aim for about two waves of work across the A100's 108 SMs.
        chunks = tr.cdiv(256, b * kc.shape[1])
        chunk = max(64, min(2048, tr.next_power_of_2(tr.cdiv(kc.shape[2], chunks))))
    if pipeline is None:
        pipeline = chunk > 128
    splits = tr.cdiv(kc.shape[2], chunk)
    out = torch.empty_like(q)
    part = (
        out.reshape(b * h, 1, d)
        if splits == 1
        else torch.empty((b * h, splits, d), dtype=torch.float32, device=q.device)
    )
    lse = torch.empty((b * h, splits), dtype=torch.float32, device=q.device)
    kernel = _attention_pipelined if pipeline else _attention_grouped
    kernel[(b * kc.shape[1], splits)](
        q,
        kc,
        vc,
        positions,
        slots,
        part,
        lse,
        kc.shape[2],
        *kc.stride()[:3],
        h,
        kc.shape[1],
        d,
        splits,
        chunk,
        num_warps=warps,
        num_stages=2,
    )
    if splits > 1:
        _merge[(b * h,)](part, lse, out, d, splits, tr.next_power_of_2(splits))
    return out
