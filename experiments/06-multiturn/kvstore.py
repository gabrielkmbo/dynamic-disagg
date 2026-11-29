"""Per-GPU KV store and KV memory sampling (workload-experiments.md, "Experiment 6", KV store).

KVStore is an LRU keyed by conversation with a byte budget (free memory after warmup minus 2 GiB headroom).
The budget covers everything KV-sized the rank allocates, not just the stored entries: send payloads, return
receive buffers and the prefill transient are reserved against it too (reserve/release), and making room
for them evicts LRU stored conversations. A stored-only budget let in-flight buffers run the GPU out of
memory at high load (stress gate, BF 2P2D). A lookup that finds nothing is a miss, and the caller falls back
to a full prefill: a turn never waits for KV that is evicted or still on its way back.

Sampler records decode-active, stored and in-flight KV bytes every 100 ms. The values are bookkeeping the
worker already has (row lengths, store bytes, payload sizes), so sampling needs no GPU sync.
"""

from collections import OrderedDict


class KVStore:
    def __init__(self, budget):
        self.budget = int(budget)
        self.used = 0       # stored bytes
        self.inflight = 0   # reserved for buffers outside the store
        self.items = OrderedDict()   # conv -> (kv, nbytes), least recently used first
        self.hits = self.misses = self.evictions = self.rejected = 0
        self.peak_reserved = 0   # peak stored + reserved bytes

    def __len__(self):
        return len(self.items)

    def put(self, conv, kv, nbytes):
        """Store (or replace) a conversation's KV, evicting LRU entries until it fits."""
        self.drop(conv)
        if self.inflight + nbytes > self.budget or not self._evict_for(nbytes):
            self.rejected += 1
            return False
        self.items[conv] = (kv, nbytes)
        self.used += nbytes
        return True

    def _evict_for(self, nbytes):
        """Evict LRU entries until stored + reserved + nbytes fits; False if it cannot fit even then."""
        while self.items and self.used + self.inflight + nbytes > self.budget:
            _, (_, n) = self.items.popitem(last=False)
            self.used -= n
            self.evictions += 1
        return self.used + self.inflight + nbytes <= self.budget

    def reserve(self, nbytes, force=False):
        """Reserve room for a buffer outside the store, evicting LRU entries as needed. False (nothing
        reserved) means wait or skip. It succeeds anyway when nothing else is reserved, since waiting could
        not free anything, and with force (a receive that is already committed)."""
        if self.inflight + nbytes > self.budget and not (force or self.inflight == 0):
            return False   # would not fit even with an empty store: keep the store, wait for releases
        self._evict_for(nbytes)
        self.inflight += nbytes
        self.peak_reserved = max(self.peak_reserved, self.used + self.inflight)
        return True

    def release(self, nbytes):
        self.inflight -= nbytes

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
                    rejected=self.rejected, left=len(self.items), left_bytes=self.used,
                    peak_reserved=self.peak_reserved, inflight_left=self.inflight)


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
