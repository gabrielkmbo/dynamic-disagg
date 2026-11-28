"""A batch-one verifier using the same Flash2 prefill and decode graph as serving."""

import hashlib
from pathlib import Path

import torch

from constants import MAX_SEQ_LEN, MODEL_REVISION
from system.engine import Engine, Mode


class FrozenGPU:
    name = "A100"
    expected_revision = MODEL_REVISION
    verifier = "frozen-flash2-step"

    def __init__(self, checkpoint, device, capacity):
        if capacity > MAX_SEQ_LEN:
            raise ValueError(f"frozen engine admits total lengths up to {MAX_SEQ_LEN}")
        directory = Path(checkpoint).resolve()
        if directory.parent.name == "snapshots":
            revision = directory.name
        elif (directory / ".cache/huggingface/download/config.json.metadata").is_file():
            metadata = directory / ".cache/huggingface/download/config.json.metadata"
            revision = metadata.read_text().splitlines()[0]
        elif self.expected_revision == "c1899de289a04d12100db370d81485cdf75e47ca":
            # The GPU's standalone 0.6B checkpoint has no Hub metadata.
            with (directory / "model.safetensors").open("rb") as weights:
                digest = hashlib.file_digest(weights, "sha256").hexdigest()
            if (
                digest
                != "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
            ):
                raise ValueError(
                    "draft weights differ from the pinned Qwen3-0.6B revision"
                )
            revision = self.expected_revision
        else:
            raise ValueError(
                "checkpoint needs a Hub snapshot path or download metadata"
            )
        if revision != self.expected_revision:
            raise ValueError(f"expected {self.expected_revision}, got {revision}")
        self.revision = revision
        self.device, self.dtype = device, torch.bfloat16
        self.capacity = capacity
        with torch.cuda.device(device):
            self.engine = Engine(
                Mode.MIXED,
                device,
                max_slots=1,
                checkpoint=checkpoint,
                variant="flash2",
                max_seq_len=capacity,
            )
            self.engine.batch.warmup()

    def start(self, ids, capacity):
        self.engine.batch.evict(0)
        with torch.cuda.device(self.device):
            first, cache = self.engine.prefill(ids)
            length = min(capacity, self.capacity) - len(ids)
            self.engine.admit(0, cache.to_legacy_cache(), first, length)
            self.engine.synchronize()
        self.pos, self.last = len(ids), first
        return first

    def verify(self, ids, pos):
        if self.pos != pos or self.last != ids[0]:
            raise ValueError("target cursor disagrees with last committed token")
        result = []
        with torch.cuda.device(self.device):
            for i, token in enumerate(ids):
                if token != self.last:
                    break
                self.last = self.engine.decode_step()[0]
                self.pos += 1
                result.append(self.last)
        return result

    def block(self, ids, pos):
        # Width-zero control goes directly through serving's autoregressive step.
        if len(ids) != 1 or self.pos != pos or ids[0] != self.last:
            raise ValueError("expected one committed autoregressive input")
        with torch.cuda.device(self.device):
            self.last = self.engine.decode_step()[0]
        self.pos += 1
        return [self.last]
