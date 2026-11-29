"""Per-GPU KV store and KV memory sampling (workload-experiments.md, "Experiment 6", KV store).

KVStore is an LRU keyed by conversation with a byte budget (free memory after warmup minus 2 GiB headroom).
A full store evicts the least recently used conversation; an entry larger than the whole budget is not
stored. A lookup that finds nothing is a miss, and the caller falls back to a full prefill: a turn never
waits for KV that is evicted or still on its way back.

Sampler records decode-active, stored and in-flight KV bytes every 100 ms. The values are bookkeeping the
worker already has (row lengths, store bytes, payload sizes), so sampling needs no GPU sync.
"""

from collections import OrderedDict


class KVStore:
    def __init__(self, budget):
        self.budget = int(budget)
        self.used = 0
        self.items = OrderedDict()   # conv -> (kv, nbytes), least recently used first
        self.hits = self.misses = self.evictions = self.rejected = 0

    def __len__(self):
        return len(self.items)

    def put(self, conv, kv, nbytes):
        """Store (or replace) a conversation's KV, evicting LRU entries until it fits."""
        self.drop(conv)
        if nbytes > self.budget:
            self.rejected += 1
            return False
        while self.used + nbytes > self.budget:
            _, (_, n) = self.items.popitem(last=False)
            self.used -= n
            self.evictions += 1
        self.items[conv] = (kv, nbytes)
        self.used += nbytes
        return True

    def get(self, conv):
        """Look up and keep (PK): a hit becomes the most recently used entry."""
        if conv not in self.items:
            self.misses += 1
            return None
        self.hits += 1
        self.items.move_to_end(conv)
        return self.items[conv][0]

    def take(self, conv):
        """Look up and remove (BF and colocated local cache): the KV leaves with the turn."""
        kv = self.get(conv)
        if kv is not None:
            self.drop(conv)
        return kv

    def drop(self, conv):
        """Remove without counting a lookup (a conversation's last turn, or a replacement)."""
        if conv in self.items:
            self.used -= self.items.pop(conv)[1]

    def stats(self):
        return dict(budget=self.budget, hits=self.hits, misses=self.misses, evictions=self.evictions,
                    rejected=self.rejected, left=len(self.items), left_bytes=self.used)


class Sampler:
    KEYS = ("active", "stored", "inflight")

    def __init__(self, period=0.1):
        self.period, self.next_t = period, 0.0
        self.samples = []   # [t, active, stored, inflight] in bytes

    def due(self, now):
        return now >= self.next_t

    def add(self, now, active, stored, inflight):
        self.next_t = now + self.period
        self.samples.append([now, int(active), int(stored), int(inflight)])

    def summary(self):
        cols = list(zip(*self.samples)) if self.samples else [[]] * 4
        out = dict(n_samples=len(self.samples), samples=self.samples)
        for key, col in zip(self.KEYS, cols[1:]):
            out[f"{key}_peak"] = max(col, default=0)
            out[f"{key}_mean"] = sum(col) / len(col) if col else 0.0
        out["total_peak"] = max((sum(s[1:]) for s in self.samples), default=0)
        return out
