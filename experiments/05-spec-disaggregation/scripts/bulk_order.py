"""Order two opposite-direction KV frames at the real per-request admission gate."""

from contextlib import contextmanager
from threading import Barrier, Event, Lock
from time import perf_counter_ns


class Exchange:
    def __init__(self):
        self.ready = Barrier(2)
        self.sent = Event()
        self.edges = {"export": {}, "import": {}}
        self.first = None


class BulkOrder:
    def __init__(self, preferred, requests):
        self.preferred = preferred
        self.exchanges = [Exchange() for _ in range(requests)]
        self.ids = {}
        self.ids_lock = Lock()

    def before(self, op, args):
        if op not in ("export", "import"):
            return None
        src, dst, rid, *_ = args
        if (src, dst) != ((0, 3) if op == "export" else (1, 2)):
            raise ValueError("unexpected ordered KV edge")
        pair = self.exchanges[rid]
        edge = pair.edges[op]
        if "ready" in edge:
            raise ValueError("duplicate KV operation for one request")
        edge["ready"] = perf_counter_ns()
        pair.ready.wait(timeout=90)
        if op != self.preferred and not pair.sent.wait(timeout=90):
            raise TimeoutError("first KV frame was never admitted")
        edge["gate_exit"] = perf_counter_ns()

        def header(msg):
            # Called after the frame prefix is written under the ordinary send lock.
            with self.ids_lock:
                self.ids[msg["id"]] = edge
            edge["frame"] = perf_counter_ns()
            edge["sent_bytes"], edge["sent_sha256"] = msg["size"], msg["sha256"]
            if pair.first is None:
                pair.first = op
                pair.sent.set()

        return header

    def reply(self, msg):
        with self.ids_lock:
            edge = self.ids.pop(msg["id"], None)
        if edge is not None:
            # receive() has already checked the body size and its SHA-256.
            edge["reply"] = perf_counter_ns()
            edge["reply_bytes"], edge["reply_sha256"] = msg["size"], msg["sha256"]

    def metrics(self, rid):
        pair = self.exchanges[rid]
        if pair.first != self.preferred:
            raise ValueError("wire order differs from requested policy")
        origin = min(e["ready"] for e in pair.edges.values())
        result = {"first_frame": pair.first}
        for op, edge in pair.edges.items():
            direction = "sent" if op == "import" else "reply"
            size, digest = edge[direction + "_bytes"], edge[direction + "_sha256"]
            if size <= 0 or len(digest) != 64:
                raise ValueError("missing checked KV payload")
            stamps = [edge[key] for key in ("ready", "gate_exit", "frame", "reply")]
            if sorted(stamps) != stamps:
                raise ValueError("inconsistent KV frame clocks")
            result[op] = dict(
                bytes=size,
                sha256=digest,
                gate_wait_ms=(edge["gate_exit"] - edge["ready"]) / 1e6,
                **{
                    key + "_ms": (edge[key] - origin) / 1e6
                    for key in ("ready", "gate_exit", "frame", "reply")
                }
            )
        return {"kv_order_evidence": result}


@contextmanager
def frame_order(fabric, order, repeat, n):
    if order is None:
        yield
        return
    policy = BulkOrder(order, n)
    fabric.peer.bulk = policy
    fabric.bulk_metrics = policy.metrics
    fabric.run_metadata.update(kv_frame_order=order, kv_repeat=repeat)
    try:
        yield
    finally:
        fabric.peer.bulk = None
        del fabric.bulk_metrics
        del fabric.run_metadata["kv_frame_order"], fabric.run_metadata["kv_repeat"]
