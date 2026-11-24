"""Model loading, prefill/admission API, and the assignment 2 HF reference.

Engine selects the reference implementation or the optimized Qwen3 runner in
system.fast. Both use the same BF16 weights and transfer cache format. Workers
schedule prefill and decode; chunking interleaves separate forward passes.
"""

from __future__ import annotations

import time
import os
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

from constants import (
    HEAD_DIM,
    MAX_DECODE_SLOTS,
    MAX_SEQ_LEN,
    MODEL_NAME,
    MODEL_REVISION,
    NUM_KV_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
)

LegacyCache = Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
DTYPE = torch.bfloat16


class Mode(str, Enum):
    PREFILL_ONLY = "prefill"
    DECODE_ONLY = "decode"
    MIXED = "mixed"


# =============================================================================
# Batched decoding
# =============================================================================

class DecodeBatch:
    """A pool of slots that requests join and leave between decode steps.

    WHY THIS EXISTS
    ---------------
    Decode is memory-bandwidth-bound: every step streams all 16 GB of model
    weights from HBM in order to do a trivial amount of arithmetic. That is
    precisely why a single dedicated decode GPU can absorb the output of
    several prefill GPUs -- and why a serving system without batched decode
    would make disaggregation look pointless.

    HOW IT WORKS
    ------------
    We keep one padded KV tensor pair per layer, shaped

        (n_active, NUM_KV_HEADS, S, HEAD_DIM)

    where S is a common padded sequence dimension. Slots are at different true
    lengths, so validity is tracked by a per-slot boolean mask over S, and RoPE
    positions come from a per-slot length counter rather than from the tensor
    index. Right-padding plus an explicit mask means we never have to shift
    anyone's data: a newly admitted 400-token request simply has its mask set
    for columns [0, 400) and cleared for the rest, and the tokens it generates
    land at the far end of S alongside everyone else's.

    RECLAIMING S
    ------------
    S grows by one every step, for the whole batch, because the underlying
    cache mechanism appends one new column per step regardless of which rows
    are actually still short. A row admitted late into an already-long-running
    batch ends up with its real content scattered as an early block plus
    whatever's been appended since it joined, with permanently-wasted padding
    columns in between -- and every row pays attention/cache-update cost
    proportional to the *padded* width S, not its own true length.

    The naive fix is to reclaim S only when the batch fully drains to empty.
    However, "drains often enough" assumes the decode GPU
    is sometimes idle, which is false for a well-utilized server: staying
    continuously busy is the goal, not an edge case, so with only a full-drain
    reset S grows without bound for as long as the GPU has anything to do.

    Instead, _compact() periodically repacks the batch: for each row, gather
    only its mask=True (valid) columns into a smaller, tightly-packed
    tensor. This is exact, not approximate -- decode attention over a single
    new query is a masked weighted sum over past keys/values, which is
    invariant to the order those keys/values are stored in. Reordering (or
    dropping already-masked-out padding) changes nothing about the result, as
    long as each row's own valid columns stay in their original relative
    order and each K stays paired with its matching V. See _compact()'s
    docstring for the trigger policy.
    """

    def __init__(self, model, device: torch.device, max_slots: int = MAX_DECODE_SLOTS):
        self.model = model
        self.device = device
        self.max_slots = max_slots

        self._k: List[torch.Tensor] = []      # per layer, (B, H, S, D)
        self._v: List[torch.Tensor] = []
        self._mask: Optional[torch.Tensor] = None    # (B, S) bool
        self._lengths: Optional[torch.Tensor] = None  # (B,) long, true lengths
        self._last_tok: Optional[torch.Tensor] = None  # (B,) long
        self._rids: List[int] = []
        self._remaining: List[int] = []       # tokens still to generate per slot
        self._S = 0

    # -- introspection ------------------------------------------------------

    def __len__(self) -> int:
        return len(self._rids)

    @property
    def is_empty(self) -> bool:
        return not self._rids

    @property
    def has_room(self) -> bool:
        return len(self._rids) < self.max_slots

    def rids(self) -> List[int]:
        return list(self._rids)

    # -- admission ----------------------------------------------------------

    def admit(self, rid: int, legacy: LegacyCache, first_token: int,
              max_new: int) -> None:
        """Insert an externally-produced KV cache as a new slot.

        `legacy` is the tuple-of-pairs described in the handout, Appendix A.3. On a
        DECODE_ONLY worker it arrives from your finish_recv_kv(); in MIXED mode it
        comes straight from this process's own prefill().

        `max_new` is the request's total output length, counting `first_token`
        (which prefill already produced), so the slot runs max_new - 1 steps.
        """
        if not self.has_room:
            raise RuntimeError("decode batch is full")
        if max_new < 2:
            raise ValueError(
                f"max_new={max_new}: a request needs at least one decode step"
            )
        if len(legacy) != NUM_LAYERS:
            raise ValueError(
                f"expected {NUM_LAYERS} layers, got {len(legacy)}"
            )

        L = legacy[0][0].shape[2]
        if L + max_new > MAX_SEQ_LEN:
            raise RuntimeError("request would exceed MAX_SEQ_LEN")

        if self.is_empty:
            self._reset_to(legacy, L)
        else:
            self._grow_S(max(self._S, L))
            self._append(legacy, L)

        self._rids.append(rid)
        self._remaining.append(max_new - 1)      # first_token already counts
        tok = torch.tensor([first_token], dtype=torch.long, device=self.device)
        self._last_tok = (
            tok if self._last_tok is None
            else torch.cat([self._last_tok, tok], dim=0)
        )

    def _reset_to(self, legacy: LegacyCache, L: int) -> None:
        self._S = L
        self._k = [pair[0].to(self.device, DTYPE).contiguous() for pair in legacy]
        self._v = [pair[1].to(self.device, DTYPE).contiguous() for pair in legacy]
        self._mask = torch.ones((1, L), dtype=torch.bool, device=self.device)
        self._lengths = torch.tensor([L], dtype=torch.long, device=self.device)
        self._last_tok = None

    def _grow_S(self, new_S: int) -> None:
        """Right-pad every existing slot out to new_S. Mask hides the padding."""
        if new_S <= self._S:
            return
        pad = new_S - self._S
        B = self._k[0].shape[0]
        for i in range(NUM_LAYERS):
            zk = torch.zeros(
                (B, NUM_KV_HEADS, pad, HEAD_DIM), dtype=DTYPE, device=self.device
            )
            self._k[i] = torch.cat([self._k[i], zk], dim=2)
            self._v[i] = torch.cat([self._v[i], torch.zeros_like(zk)], dim=2)
        self._mask = torch.cat(
            [self._mask,
             torch.zeros((B, pad), dtype=torch.bool, device=self.device)],
            dim=1,
        )
        self._S = new_S

    def _append(self, legacy: LegacyCache, L: int) -> None:
        """Add one row to the batch, its data occupying columns [0, L)."""
        for i in range(NUM_LAYERS):
            k_row = torch.zeros(
                (1, NUM_KV_HEADS, self._S, HEAD_DIM), dtype=DTYPE, device=self.device
            )
            v_row = torch.zeros_like(k_row)
            k_row[:, :, :L, :] = legacy[i][0].to(self.device, DTYPE)
            v_row[:, :, :L, :] = legacy[i][1].to(self.device, DTYPE)
            self._k[i] = torch.cat([self._k[i], k_row], dim=0)
            self._v[i] = torch.cat([self._v[i], v_row], dim=0)

        row_mask = torch.zeros((1, self._S), dtype=torch.bool, device=self.device)
        row_mask[0, :L] = True
        self._mask = torch.cat([self._mask, row_mask], dim=0)
        self._lengths = torch.cat(
            [self._lengths,
             torch.tensor([L], dtype=torch.long, device=self.device)],
            dim=0,
        )

    # -- stepping -----------------------------------------------------------

    @torch.inference_mode()
    def step(self) -> Dict[int, int]:
        """Advance every slot by one token. Returns {rid: new_token_id}.
        """
        if self.is_empty:
            return {}

        B = len(self._rids)
        cache = DynamicCache.from_legacy_cache(
            tuple((self._k[i], self._v[i]) for i in range(NUM_LAYERS))
        )
        # Share the mutable layer lists so each cache update releases that
        # layer's old tensors. Separate lists would retain the entire old KV
        # cache alongside the new one until the forward pass returned.
        self._k = cache.key_cache
        self._v = cache.value_cache
        attn_mask = torch.cat(
            [self._mask, torch.ones((B, 1), dtype=torch.bool, device=self.device)],
            dim=1,
        ).long()

        out = self.model(
            input_ids=self._last_tok.unsqueeze(1),
            attention_mask=attn_mask,
            position_ids=self._lengths.unsqueeze(1),
            past_key_values=cache,
            use_cache=True,
        )

        self._S += 1
        self._mask = torch.cat(
            [self._mask, torch.ones((B, 1), dtype=torch.bool, device=self.device)],
            dim=1,
        )
        self._lengths = self._lengths + 1

        next_tok = out.logits[:, -1, :].argmax(dim=-1)
        self._last_tok = next_tok

        result: Dict[int, int] = {}
        for slot, rid in enumerate(self._rids):
            result[rid] = int(next_tok[slot].item())
            self._remaining[slot] -= 1
        return result

    def finished(self) -> List[int]:
        return [rid for rid, rem in zip(self._rids, self._remaining) if rem <= 0]

    def evict(self, rid: int) -> None:
        if rid not in self._rids:
            return
        slot = self._rids.index(rid)
        keep = [i for i in range(len(self._rids)) if i != slot]

        self._rids.pop(slot)
        self._remaining.pop(slot)

        if not self._rids:
            self._k, self._v = [], []
            self._mask = None
            self._lengths = None
            self._last_tok = None
            self._S = 0          # storage reclaimed: batch is fully empty
            return

        idx = torch.tensor(keep, dtype=torch.long, device=self.device)
        for i in range(NUM_LAYERS):
            self._k[i] = self._k[i].index_select(0, idx).contiguous()
            self._v[i] = self._v[i].index_select(0, idx).contiguous()
        self._mask = self._mask.index_select(0, idx).contiguous()
        self._lengths = self._lengths.index_select(0, idx).contiguous()
        self._last_tok = self._last_tok.index_select(0, idx).contiguous()

        self._compact()

    def _compact(self) -> None:
        """Repack every row's KV cache down to only its real (mask=True)
        content, discarding wasted padding columns.

        Safe because a single-query decode step attends over its valid past
        keys/values as a masked weighted sum -- the result does not depend on
        which column index a given (key, value) pair happens to live at, only
        on which columns are valid and that each row's own columns stay in
        their original relative order with K and V paired correctly. Gathering
        the mask=True columns per row into a smaller, left-aligned, contiguous
        tensor satisfies both, so this is a memory-layout change, not an
        approximation of attention. Floating-point reduction order can still
        change when its shape changes.
        """
        new_S = int(self._lengths.max().item())
        if new_S >= self._S:
            return

        B = len(self._rids)
        # Per-row column indices of valid (mask=True) entries, in ascending
        # order -- i.e. each row's true chronological content. new_S is the
        # max over all rows, so shorter rows fill only a prefix of idx[b];
        # the rest is left as the dummy index 0, which is harmless because
        # the rebuilt mask below marks those columns invalid for that row
        # regardless of what (now-unused) value got gathered into them.
        idx = torch.zeros((B, new_S), dtype=torch.long, device=self.device)
        for b in range(B):
            valid = self._mask[b].nonzero(as_tuple=True)[0]
            idx[b, : valid.numel()] = valid

        gather_idx = idx.view(B, 1, new_S, 1).expand(B, NUM_KV_HEADS, new_S, HEAD_DIM)
        for i in range(NUM_LAYERS):
            self._k[i] = self._k[i].gather(2, gather_idx).contiguous()
            self._v[i] = self._v[i].gather(2, gather_idx).contiguous()

        self._mask = (
            torch.arange(new_S, device=self.device).unsqueeze(0)
            < self._lengths.unsqueeze(1)
        )
        self._S = new_S


# =============================================================================
# Engine
# =============================================================================

class Engine:
    """Owns the model and exposes the three operations a worker needs."""

    def __init__(self, mode: Mode, device: torch.device,
                 max_slots: int = MAX_DECODE_SLOTS, *, checkpoint=None, variant=None, max_seq_len=None):
        self.mode = mode
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint or MODEL_NAME,
            revision=None if checkpoint else MODEL_REVISION,
            torch_dtype=DTYPE,
            attn_implementation="sdpa",
        ).to(device).eval()
        self.runner = None
        variant = variant or os.environ.get('DISAGG_ENGINE', 'hf')
        max_seq = max_seq_len or int(os.environ.get('DISAGG_MAX_SEQ', MAX_SEQ_LEN))
        if variant != 'hf':
            from system.fast import Model
            self.runner = Model(self.model, max_seq, variant)
        self.batch: Optional[DecodeBatch] = None
        if mode in (Mode.DECODE_ONLY, Mode.MIXED):
            if variant == 'hf':
                self.batch = DecodeBatch(self.model, device, max_slots)
            else:
                from system.fast import DecodeBatch as FastDecodeBatch
                self.batch = FastDecodeBatch(self.runner, device, max_slots, max_seq, variant)

    # -- prefill ------------------------------------------------------------

    @torch.inference_mode()
    def prefill(self, token_ids: Sequence[int], cache=None, final=True) -> Tuple[int, DynamicCache]:
        """Process a prompt or append a chunk to its existing cache.

        Returns the first generated token and the KV cache for the prompt.
        The cache holds 2 * NUM_LAYERS tensors of shape
        (1, NUM_KV_HEADS, len(token_ids), HEAD_DIM), bfloat16, on self.device.

        On a PREFILL_ONLY worker this cache is what gets handed to your
        pack_kv().
        """
        ids = torch.tensor(
            [list(token_ids)], dtype=torch.long, device=self.device
        )
        if cache is None:
            cache = DynamicCache()
        if self.runner is not None and self.runner.variant != 'static':
            start = cache.get_seq_length()
            positions = torch.arange(start, start + ids.shape[1], device=self.device)
            logits = self.runner.forward(ids[0], positions, cache, final=final)
            return (int(logits[0].argmax().item()) if final else None), cache
        # logits_to_keep=1: only the last position's logits are needed, and
        # the full (1, seq_len, vocab) tensor is ~1.2 GB at 4000 tokens.
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1)
        first = int(out.logits[0, -1, :].argmax(dim=-1).item())
        return first, cache

    @torch.inference_mode()
    def prefill_batch(self, prompts):
        """Batch equal-length queued prompts, preserving independent attention."""
        if len(prompts) == 1:
            return [self.prefill(prompts[0])]
        ids = torch.tensor(prompts, dtype=torch.long, device=self.device)
        cache = DynamicCache()
        if self.runner is not None and self.runner.variant != 'static':
            positions = torch.arange(ids.shape[1], device=self.device).repeat(ids.shape[0])
            logits = self.runner.forward(ids, positions, cache)
        else:
            logits = self.model(input_ids=ids, past_key_values=cache,
                                use_cache=True, logits_to_keep=1).logits[:, -1]
        first = logits.argmax(-1).tolist()
        legacy = cache.to_legacy_cache()
        return [(token, DynamicCache.from_legacy_cache(tuple((k[b:b+1], v[b:b+1]) for k,v in legacy)))
                for b, token in enumerate(first)]

    def synchronize(self) -> None:
        """Wait until the device has finished the work launched so far."""
        torch.cuda.current_stream().synchronize()

    # -- admission ----------------------------------------------------------

    def admit(self, rid: int, legacy: LegacyCache, first_token: int,
              max_new: int) -> None:
        """Inject an externally-supplied KV cache and begin decoding from it.

        THIS IS THE SEAM. On a DECODE_ONLY worker, every request enters the
        engine through this method carrying a cache your code produced on a
        different GPU.

        `legacy` must be exactly the format in the handout, Appendix A.3:
        a tuple of NUM_LAYERS (key, value) pairs in layer order, each of shape
        (1, NUM_KV_HEADS, seq_len, HEAD_DIM), dtype bfloat16.
        """
        if self.batch is None:
            raise RuntimeError(f"engine in {self.mode} mode cannot decode")
        self.batch.admit(rid, legacy, first_token, max_new)

    def decode_step(self) -> Dict[int, int]:
        if self.batch is None:
            raise RuntimeError(f"engine in {self.mode} mode cannot decode")
        return self.batch.step()

    # -- convenience --------------------------------------------------------

    @torch.inference_mode()
    def generate_reference(self, token_ids: Sequence[int], max_new: int
                           ) -> List[int]:
        """Single-GPU greedy generation, batch size 1.

        A single-GPU ground truth that the serving path must reproduce token
        for token. Batch size
        is pinned to 1 so that GEMM reduction order is fixed and the result is
        bit-reproducible.
        """
        ids = torch.tensor(
            [list(token_ids)], dtype=torch.long, device=self.device
        )
        cache = DynamicCache()
        # Same logits_to_keep as prefill(), so the first token is computed
        # identically on both paths.
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1)
        tok = int(out.logits[0, -1, :].argmax(dim=-1).item())
        generated = [tok]
        for _ in range(max_new - 1):
            out = self.model(
                input_ids=torch.tensor([[tok]], dtype=torch.long, device=self.device),
                past_key_values=cache,
                use_cache=True,
            )
            tok = int(out.logits[0, -1, :].argmax(dim=-1).item())
            generated.append(tok)
        return generated


# =============================================================================
# Helpers
# =============================================================================

def make_prompt(prompt_len: int, seed: int) -> List[int]:
    """Deterministic pseudo-random token ids of the requested length.

    Inference latency depends on sequence length, not on which tokens are in
    the sequence, so the traces carry lengths only. Both the prefill worker and
    the reference generator derive the same ids from the same (rid, seed) pair.
    """
    g = torch.Generator().manual_seed(seed)
    return torch.randint(
        low=10, high=VOCAB_SIZE - 10, size=(prompt_len,), generator=g
    ).tolist()


def synthetic_cache(seq_len: int, device: torch.device, seed: int = 0
                    ) -> LegacyCache:
    """A random KV cache for tests that need no model; the same seed gives the
    same cache on every rank.

    Laid out like a real prefill's cache: transformers builds K and V as
    (1, seq_len, heads, head_dim) and transposes them, so each tensor has
    shape (1, NUM_KV_HEADS, seq_len, HEAD_DIM) but is not contiguous.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)

    def one() -> torch.Tensor:
        t = torch.randn((1, seq_len, NUM_KV_HEADS, HEAD_DIM),
                        generator=g, dtype=torch.float32)
        return t.to(device=device, dtype=DTYPE).transpose(1, 2)

    return tuple((one(), one()) for _ in range(NUM_LAYERS))
