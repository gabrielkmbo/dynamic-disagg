"""GPU correctness checks: kernels, full-model logits, and slot lifecycle."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from system import kernels
from system.engine import Engine, Mode, make_prompt


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--engine", choices=["static", "fused", "graph", "gqa", "flash2"], default="flash2"
    )
    ap.add_argument("--out-dir", type=Path, default=Path("results"),
                    help="directory for the correctness report")
    args = ap.parse_args()
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    for width in [128, 4096]:
        x = torch.randn(19, width, device=device, dtype=torch.bfloat16)
        w = torch.randn(width, device=device, dtype=torch.bfloat16)
        ref = (
            x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        ).bfloat16() * w
        torch.testing.assert_close(kernels.norm(x, w), ref, atol=0.016, rtol=0.008)
    x = torch.randn(3, 24576, device=device, dtype=torch.bfloat16)
    torch.testing.assert_close(
        kernels.silu_mul(x), F.silu(x[:, :12288]) * x[:, 12288:], atol=0.016, rtol=0.008
    )
    q = torch.randn(3, 32, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(3, 8, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cos = torch.randn(1024, 128, device=device, dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    pos = torch.tensor([0, 900, 3], device=device)
    slots = torch.tensor([-1, 3, 1], device=device)
    if args.engine == "flash2":
        packed = torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1)
        weights = q[0, 0], k[1, 0]
        fused_q, fused_k, fused_v = kernels.native_prefill()(
            packed, *weights, cos, sin, pos, q.size(1), k.size(1), 1e-6
        )
        for x, weight, observed in zip((q, k), weights, (fused_q, fused_k)):
            normed = kernels.norm(x, weight)
            rotated = torch.cat([-normed[..., 64:], normed[..., :64]], -1)
            expected = normed * cos[pos, None] + rotated * sin[pos, None]
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        torch.testing.assert_close(fused_v, v, rtol=0, atol=0)
    kc = torch.zeros(4, 8, 1024, 128, device=device, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    actual = kernels.rope_store(q, k, v, cos, sin, pos, slots, kc, vc)
    qr = torch.cat([-q[..., 64:], q[..., :64]], -1)
    kr = torch.cat([-k[..., 64:], k[..., :64]], -1)
    torch.testing.assert_close(
        actual, q * cos[pos, None] + qr * sin[pos, None], atol=0, rtol=0
    )
    expected_k, expected_v = torch.zeros_like(kc), torch.zeros_like(vc)
    for row, slot in [(1, 3), (2, 1)]:
        expected_k[slot, :, pos[row]] = k[row] * cos[pos[row]] + kr[row] * sin[pos[row]]
        expected_v[slot, :, pos[row]] = v[row]
    torch.testing.assert_close(kc, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(vc, expected_v, atol=0, rtol=0)
    # Ragged lengths, nonconsecutive physical slots, and a padded graph row.
    for length, s in [(17, 256), (722, 768), (1651, 1792), (4000, 4096), (137, 7680)]:
        k = torch.randn(4, 8, s, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        q = torch.randn(3, 32, 128, device=device, dtype=torch.bfloat16)
        pos = torch.tensor([length - 1, length // 2, 0], device=device)
        slots = torch.tensor([3, 1, -1], device=device)
        attention = (
            kernels.grouped_attention if args.engine == "gqa" else kernels.attention
        )
        if args.engine == "flash2":
            from system.fast import paged_decode
            from vllm.vllm_flash_attn import flash_attn_varlen_func
            num_pages = s // 256
            table = torch.arange(4 * num_pages, device=device, dtype=torch.int32).view(4, num_pages)
            meta = (table[slots.clamp_min(0)], (pos + 1).int(),
                    torch.arange(len(slots) + 1, device=device, dtype=torch.int32), 256)
            kc, vc = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (k, v))
            actual = paged_decode(flash_attn_varlen_func, q, kc, vc, meta)
            grouped = kernels.grouped_attention(q, kc, vc, pos, slots)
            torch.testing.assert_close(grouped[:2], actual[:2], atol=0.004, rtol=0.02)
            assert grouped[2].count_nonzero() == 0
        else:
            actual = attention(q, k, v, pos, slots)
        for b, slot in enumerate([3, 1]):
            n = int(pos[b]) + 1
            expected = F.scaled_dot_product_attention(
                q[b][None, :, None].float(),
                k[slot, :, :n][None].float(),
                v[slot, :, :n][None].float(),
                enable_gqa=True,
            )
            torch.testing.assert_close(
                actual[b].float(), expected[0, :, 0], atol=0.004, rtol=0.02
            )
        if args.engine != "flash2":
            assert actual[2].count_nonzero() == 0
    print("ragged attention and padded rows: PASS", flush=True)
    os.environ["DISAGG_ENGINE"] = args.engine
    os.environ["DISAGG_MAX_SEQ"] = "4096"
    engine = Engine(Mode.MIXED, device, max_slots=4)
    if args.engine in ("graph", "gqa", "flash2"):
        engine.batch.warmup()
    stats = []
    for length in [33, 722, 1651, 4000]:
        prompt = make_prompt(length, 17)
        ids = torch.tensor([prompt], device=device)
        ref = DynamicCache()
        expected = engine.model(
            input_ids=ids, past_key_values=ref, use_cache=True, logits_to_keep=1
        ).logits[0, -1]
        cache = DynamicCache()
        actual = engine.runner.forward(
            ids[0], torch.arange(length, device=device), cache
        )[0]
        # BF16 GEMM/attention reduction order can change; report top-1 agreement separately.
        diff = actual.float() - expected.float()
        relative = diff.norm() / expected.float().norm()
        assert relative < 0.05, (length, float(relative))
        first = int(expected.argmax())
        engine.admit(1, ref.to_legacy_cache(), first, 9)
        top1 = 0
        decode_errors = []
        divergences = []
        for step in range(8):
            token = torch.tensor([[first]], device=device)
            ref_out = engine.model(
                input_ids=token, past_key_values=ref, use_cache=True
            ).logits[0, -1]
            row = engine.batch.requests[1]
            out = engine.batch.forward(
                torch.tensor([first], device=device),
                torch.tensor([length + step], device=device),
                torch.tensor([row[0]], device=device),
            )[0]
            err = float((out.float() - ref_out.float()).norm() / ref_out.float().norm())
            kl = float(
                torch.sum(
                    ref_out.float().softmax(-1)
                    * (ref_out.float().log_softmax(-1) - out.float().log_softmax(-1))
                )
            )
            # Isolated FP32 checks establish the error scale of the BF16 baseline.
            # Also check distributions, since a small logit norm alone is insufficient.
            assert err < 0.05 and kl < 0.01, (length, step, err, kl)
            decode_errors.append(err)
            divergences.append(kl)
            top1 += int(out.argmax() == ref_out.argmax())
            first = int(ref_out.argmax())
        engine.batch.evict(1)
        stats.append(
            dict(
                length=length,
                prefill_relative_l2=float(relative),
                prefill_top1=bool(actual.argmax() == expected.argmax()),
                decode_top1=f"{top1}/8",
                decode_relative_l2_max=max(decode_errors),
                decode_kl_max=max(divergences),
            )
        )
        if args.engine != "static":
            chunk_cache = None
            for start in range(0, length, 512):
                final = start + 512 >= length
                chunk_first, chunk_cache = engine.prefill(
                    prompt[start : start + 512], chunk_cache, final
                )
            # Compare the last token and all KV layers: catches causal alignment bugs.
            full_first, full_cache = engine.prefill(prompt)
            cache_error = max(
                float((a.float() - b.float()).norm() / a.float().norm())
                for pair_a, pair_b in zip(
                    full_cache.to_legacy_cache(), chunk_cache.to_legacy_cache()
                )
                for a, b in zip(pair_a, pair_b)
            )
            assert cache_error < 0.05, (length, cache_error)
            assert chunk_first == full_first, (length, chunk_first, full_first)
            stats[-1]["chunked_cache_relative_l2_max"] = cache_error
            prompts = [prompt, make_prompt(length, 101)]
            batched = engine.prefill_batch(prompts)
            batch_errors = []
            for row, other_prompt in enumerate(prompts):
                token, independent = engine.prefill(other_prompt)
                assert token == batched[row][0], (length, row, token, batched[row][0])
                err = max(
                    float((a.float() - b.float()).norm() / a.float().norm())
                    for pair_a, pair_b in zip(
                        independent.to_legacy_cache(), batched[row][1].to_legacy_cache()
                    )
                    for a, b in zip(pair_a, pair_b)
                )
                assert err < 0.05, (length, row, err)
                batch_errors.append(err)
            stats[-1]["batched_cache_relative_l2_max"] = max(batch_errors)
    # Compare graph replay with eager under admission, eviction and slot reuse.
    caches = []
    for rid, length in enumerate([17, 31, 65]):
        first, cache = engine.prefill(make_prompt(length, rid + 101))
        caches.append((first, cache.to_legacy_cache()))
        engine.admit(rid, caches[-1][1], first, 5)
    rows = list(engine.batch.requests.values())
    meta = torch.tensor(
        [[r[2] for r in rows], [r[1] for r in rows], [r[0] for r in rows]],
        device=device,
    )
    expected = engine.batch.forward(*meta).argmax(-1).tolist()
    actual = list(engine.decode_step().values())
    assert actual == expected, (actual, expected)
    engine.batch.evict(1)
    engine.admit(7, caches[1][1], caches[1][0], 3)
    for _ in range(4):
        engine.decode_step()
        for rid in engine.batch.finished():
            engine.batch.evict(rid)
    assert engine.batch.is_empty and len(set(engine.batch.free)) == 4
    if args.engine == "flash2":
        from system.fast import DecodeBatch

        # Fill a paged pool, then evict to three separated slots. Both graphs must
        # continue the same sequences through their shared KV allocation.
        for rid, (first, cache) in enumerate(caches):
            engine.admit(rid, cache, first, 4)
        expected = [engine.decode_step() for _ in range(2)]
        count = engine.batch.max_grouped_rows + 1
        pool = DecodeBatch(engine.runner, device, count, 256, args.engine)
        pool.warmup()
        for rid in range(count):
            first, cache = caches[rid % len(caches)]
            pool.admit(rid, cache, first, 4)
        for rid, token in pool.step().items():
            assert token == expected[0][rid % len(caches)]
        keep = {1, count // 2, count - 1}
        for rid in set(pool.rids()) - keep:
            pool.evict(rid)
        assert pool.step() == {rid: expected[1][rid % len(caches)] for rid in keep}
    report = dict(engine=args.engine, checks="PASS", model=stats)
    print(json.dumps(report, indent=2), flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"correctness_{args.engine}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
