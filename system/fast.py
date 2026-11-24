"""Qwen3 prefill/decode with stable KV slots, fused kernels, and CUDA graphs."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right

from constants import MAX_SEQ_LEN
from system import kernels


def paged_decode(flash_forward, q, k, v, page_metadata):
    """FlashAttention-2 over fixed per-slot pages; all views are zero-copy."""
    blocks, lengths, cu_q, page_size = page_metadata
    _, kv_heads, capacity, head_dim = k.shape
    pages = (t.transpose(1, 2).view(-1, page_size, kv_heads, head_dim) for t in (k, v))
    return flash_forward(
        q, *pages, max_seqlen_q=1, cu_seqlens_q=cu_q, max_seqlen_k=capacity,
        seqused_k=lengths, block_table=blocks, causal=False, fa_version=2,
    )


class Model:
    """One shared forward path for optimized prefill and decode."""

    def __init__(self, model, max_seq_len, variant):
        self.model, self.variant = model, variant
        cfg = model.config
        assert cfg.model_type == "qwen3" and not cfg.use_sliding_window
        self.hq, self.hk, self.d = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        positions = torch.arange(max_seq_len, device=model.device)[None]
        cos, sin = model.model.rotary_emb(
            torch.empty(1, dtype=torch.bfloat16, device=model.device), positions
        )
        self.cos, self.sin = cos[0].contiguous(), sin[0].contiguous()
        if variant != "static":
            # Rebind HF weights to views of the packed storage: no second model copy.
            for layer in model.model.layers:
                a, m = layer.self_attn, layer.mlp
                a.qkv_weight = torch.cat(
                    [a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]
                ).detach()
                for proj, weight in zip(
                    [a.q_proj, a.k_proj, a.v_proj],
                    a.qkv_weight.split(
                        [self.hq * self.d, self.hk * self.d, self.hk * self.d]
                    ),
                ):
                    proj.weight = torch.nn.Parameter(weight, requires_grad=False)
                m.gate_up_weight = torch.cat(
                    [m.gate_proj.weight, m.up_proj.weight]
                ).detach()
                m.gate_proj.weight = torch.nn.Parameter(
                    m.gate_up_weight[: cfg.intermediate_size], requires_grad=False
                )
                m.up_proj.weight = torch.nn.Parameter(
                    m.gate_up_weight[cfg.intermediate_size :], requires_grad=False
                )

    def _project_qkv(self, x, a, positions, prefill):
        if self.variant == "static":
            q, k, v = a.q_proj(x), a.k_proj(x), a.v_proj(x)
        else:
            packed = F.linear(x, a.qkv_weight)
            if prefill and self.variant == "flash2" and self.d == 128:
                return kernels.native_prefill()(packed, a.q_norm.weight, a.k_norm.weight,
                                                self.cos, self.sin, positions, self.hq, self.hk, 1e-6)
            q, k, v = packed.split([self.hq * self.d, self.hk * self.d, self.hk * self.d], dim=-1)
        q, k, v = (q.reshape(-1, self.hq, self.d), k.reshape(-1, self.hk, self.d),
                   v.reshape(-1, self.hk, self.d).contiguous())
        if self.variant == "static":
            q, k = a.q_norm(q), a.k_norm(k)
        else:
            q, k = kernels.norm(q, a.q_norm.weight), kernels.norm(k, a.k_norm.weight)
        if prefill:
            c, s = self.cos[positions, None], self.sin[positions, None]
            q = q * c + torch.cat([-q[..., self.d // 2 :], q[..., : self.d // 2]], -1) * s
            k = k * c + torch.cat([-k[..., self.d // 2 :], k[..., : self.d // 2]], -1) * s
        return q, k, v

    def forward(self, tokens, positions, cache, slots=None, final=True, page_metadata=None):
        backend = (sdpa_kernel(SDPBackend.FLASH_ATTENTION)
                   if slots is None and self.variant == "flash2" else nullcontext())
        with backend:
            return self._forward(tokens, positions, cache, slots, final, page_metadata)

    def _forward(self, tokens, positions, cache, slots, final, page_metadata):
        batch = tokens.shape[0] if tokens.ndim == 2 else 1
        length = tokens.numel() // batch
        x = self.model.model.embed_tokens(tokens.reshape(-1))
        fused = self.variant != "static"
        for i, layer in enumerate(self.model.model.layers):
            residual = x
            a = layer.self_attn
            x = (
                kernels.norm(x, layer.input_layernorm.weight)
                if fused
                else layer.input_layernorm(x)
            )
            q, k, v = self._project_qkv(x, a, positions, slots is None)
            if slots is None:
                q, k, v = (
                    t.reshape(batch, length, -1, self.d).transpose(1, 2)
                    for t in (q, k, v)
                )
                k, v = cache.update(k, v, i)
                if i == len(self.model.model.layers) - 1:
                    # All prompt KV is needed, but only the last query feeds logits.
                    if not final:
                        return None
                    q = q[:, :, -1:]
                    residual = residual.reshape(batch, length, -1)[:, -1]
                q_len, kv_len = q.shape[2], k.shape[2]
                # A final single query sees the entire prefix. Only chunked prompts
                # need the lower-right causal mask when query and KV lengths differ.
                if self.variant == "flash2" and q_len in (1, kv_len):
                    x = F.scaled_dot_product_attention(q, k, v, is_causal=q_len == kv_len,
                                                       enable_gqa=True)
                else:
                    x = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(q_len, kv_len),
                                                       enable_gqa=True)
                x = x.transpose(1, 2).reshape(-1, self.hq * self.d)
            else:
                q = kernels.rope_store(
                    q,
                    k,
                    v,
                    self.cos,
                    self.sin,
                    positions,
                    slots,
                    cache[i, 0],
                    cache[i, 1],
                )
                if page_metadata is not None:
                    from vllm.vllm_flash_attn import flash_attn_varlen_func
                    x = paged_decode(flash_attn_varlen_func, q, *cache[i].unbind(0),
                                     page_metadata).reshape(-1, self.hq * self.d)
                else:
                    attention = (
                        kernels.grouped_attention
                        if self.variant in ("gqa", "flash2")
                        else kernels.attention
                    )
                    x = attention(q, cache[i, 0], cache[i, 1], positions, slots).reshape(
                        -1, self.hq * self.d
                    )
            x = a.o_proj(x) + residual
            residual = x
            x = (
                kernels.norm(x, layer.post_attention_layernorm.weight)
                if fused
                else layer.post_attention_layernorm(x)
            )
            if fused:
                x = layer.mlp.down_proj(
                    kernels.silu_mul(F.linear(x, layer.mlp.gate_up_weight))
                )
            else:
                x = layer.mlp(x)
            x = x + residual
        if slots is None:
            if not final:
                return None
            x = x.reshape(batch, -1, x.shape[-1])[:, -1]
        x = (
            kernels.norm(x, self.model.model.norm.weight)
            if fused
            else self.model.model.norm(x)
        )
        return self.model.lm_head(x)


class DecodeBatch:
    def __init__(self, runner, device, max_slots, max_seq_len, variant):
        self.runner, self.device = runner, device
        self.max_slots = max_slots
        self.max_seq_len = max_seq_len
        self.variant = variant
        cfg = runner.model.config
        assert cfg.model_type == "qwen3" and not cfg.use_sliding_window
        self.hq, self.hk, self.d = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        # One group per row and KV head. The A100 crossover favored grouped
        # attention through four waves of groups. Dispatch is fixed at capture.
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        self.max_grouped_rows = 4 * sm_count // self.hk
        if variant == "flash2" and max_slots > self.max_grouped_rows:
            self.page_size = 256
            pages = (max_seq_len + self.page_size - 1) // self.page_size
            storage = torch.empty(
                cfg.num_hidden_layers, 2, max_slots, pages * self.page_size,
                self.hk, self.d, device=device, dtype=torch.bfloat16,
            )
            self.kv = storage.transpose(3, 4)
            self.page_table = torch.arange(max_slots * pages, device=device,
                                           dtype=torch.int32).view(max_slots, pages)
            self.cu_q = torch.arange(max_slots + 1, device=device, dtype=torch.int32)
        else:
            self.kv = torch.empty(
                (cfg.num_hidden_layers, 2, max_slots, self.hk, max_seq_len, self.d),
                dtype=torch.bfloat16,
                device=device,
            )
        # rid -> [physical slot, true length, last token, remaining outputs]
        self.requests = {}
        self.free = list(reversed(range(max_slots)))
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.buckets = sorted(
            set(
                [x for x in [1, 2, 4, 8, 16, 24, 32, 48, 64, 96] if x <= max_slots]
                + [max_slots]
            )
        )

    def __len__(self):
        return len(self.requests)

    @property
    def is_empty(self):
        return not self.requests

    @property
    def has_room(self):
        return bool(self.free)

    def rids(self):
        return list(self.requests)

    def admit(self, rid, legacy, first_token, max_new):
        length = legacy[0][0].shape[2]
        if rid in self.requests or not self.free:
            raise RuntimeError("duplicate request or full decode batch")
        if max_new < 2 or length + max_new > min(MAX_SEQ_LEN, self.max_seq_len):
            raise ValueError("request exceeds configured KV capacity")
        if len(legacy) != self.kv.shape[0]:
            raise ValueError("incorrect number of KV layers")
        slot = self.free.pop()
        for layer, (k, v) in enumerate(legacy):
            self.kv[layer, 0, slot, :, :length].copy_(k[0])
            self.kv[layer, 1, slot, :, :length].copy_(v[0])
        self.requests[rid] = [slot, length, first_token, max_new - 1]

    def finished(self):
        return [rid for rid, r in self.requests.items() if r[3] == 0]

    def evict(self, rid):
        if rid in self.requests:
            self.free.append(self.requests.pop(rid)[0])

    def forward(self, tokens, positions, slots):
        metadata = None
        if self.variant == "flash2" and tokens.numel() > self.max_grouped_rows:
            # Graph padding rows read slot zero and never write its KV.
            metadata = (self.page_table[slots.clamp_min(0)], (positions + 1).int(),
                        self.cu_q[:tokens.numel()+1], self.page_size)
        return self.runner.forward(tokens, positions, self.kv, slots, page_metadata=metadata)

    @torch.inference_mode()
    def warmup(self):
        # Capture before READY; never charge compilation/capture to a request.
        if self.variant not in ("graph", "gqa", "flash2"):
            return
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for b in reversed(self.buckets):
                tokens = torch.zeros(b, dtype=torch.long, device=self.device)
                positions = torch.zeros_like(tokens)
                slots = torch.full_like(tokens, -1)
                for _ in range(2):
                    self.forward(tokens, positions, slots).argmax(-1)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                    output = self.forward(tokens, positions, slots).argmax(-1)
                self.graphs[b] = (graph, tokens, positions, slots, output)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def step(self):
        if not self.requests:
            return {}
        rows = list(self.requests.values())
        b = len(rows)
        bucket = (
            next(x for x in self.buckets if x >= b)
            if self.variant in ("graph", "gqa", "flash2")
            else b
        )
        meta = torch.tensor(
            [
                [r[2] for r in rows] + [0] * (bucket - b),
                [r[1] for r in rows] + [0] * (bucket - b),
                [r[0] for r in rows] + [-1] * (bucket - b),
            ],
            dtype=torch.long,
            device=self.device,
        )
        if self.variant in ("graph", "gqa", "flash2"):
            graph, tokens, positions, slots, output = self.graphs[bucket]
            tokens.copy_(meta[0])
            positions.copy_(meta[1])
            slots.copy_(meta[2])
            graph.replay()
        else:
            output = self.forward(*meta).argmax(-1)
        # One GPU->CPU synchronization for the batch, not one per request.
        values = output[:b].tolist()
        result = {}
        for (rid, row), tok in zip(self.requests.items(), values):
            row[1] += 1
            row[2] = tok
            row[3] -= 1
            result[rid] = tok
        return result
