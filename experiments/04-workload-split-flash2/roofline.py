"""Single-GPU roofline for Qwen3-8B (BF16) on an A100-SXM4-40GB.

Per request (ISL, OSL), the roofline GPU-time is
  T_p = max(prefill FLOPs / peak, (weights + KV written) / bandwidth)
  T_d = (OSL - 1) x one token's share of a batched decode step, where a step at batch B with
        mean context c costs max((B x per-token FLOPs) / peak, (weights + B x c x KV/token) / bandwidth)
        and a request's share is step / B. B = 64, the decode slot count used throughout.
The sustainable rate of n GPUs for a layout follows the same capacity rule as the model:
min(nP/T_p, nD/T_d) for nP/nD splits and 4/(T_p + T_d) for colocated. No queueing, SLOs,
transfers or kernel inefficiency, so it is a ceiling.
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots"
          / "b968826d9c46dd6066d109eabc6255188de91218/config.json")
if not CONFIG.exists():
    CONFIG = HERE / "qwen3_8b_config.json"  # same shape fields, for machines without the HF cache
PEAK_FLOPS = 312e12   # A100 dense BF16 tensor-core peak
HBM_BW = 1.555e12     # A100-SXM4-40GB HBM2 bandwidth, bytes/s
BYTES = 2             # BF16
SLOTS = 64
SPLITS = {"1p3d": (1, 3), "2p2d": (2, 2), "3p1d": (3, 1)}


def shape(path=CONFIG):
    c = json.loads(Path(path).read_text())
    h, L, nh, nkv, hd, ff, V = (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                                c["num_key_value_heads"], c["head_dim"], c["intermediate_size"],
                                c["vocab_size"])
    per_layer = h * nh * hd + 2 * h * nkv * hd + nh * hd * h + 3 * h * ff  # q, k+v, o, gate/up/down
    body = L * per_layer
    return dict(L=L, nh=nh, hd=hd, body=body, lm_head=h * V,
                weight_bytes=(body + 2 * h * V) * BYTES,          # body + embedding + untied lm_head
                kv_bytes_per_token=2 * L * nkv * hd * BYTES)


M = shape()


def attn_flops(q_tokens, ctx):
    """QK^T and AV for q_tokens queries over ctx keys each: 2 matmuls x 2 FLOPs/MAC."""
    return 4 * M["L"] * M["nh"] * M["hd"] * q_tokens * ctx


def prefill_s(isl):
    flops = 2 * M["body"] * isl + attn_flops(isl, isl / 2) + 2 * M["lm_head"]  # logits for the last token
    mem = M["weight_bytes"] + isl * M["kv_bytes_per_token"]
    return max(flops / PEAK_FLOPS, mem / HBM_BW)


def decode_step_s(batch, ctx):
    flops = batch * (2 * (M["body"] + M["lm_head"]) + attn_flops(1, ctx))
    mem = M["weight_bytes"] + batch * ctx * M["kv_bytes_per_token"]
    return max(flops / PEAK_FLOPS, mem / HBM_BW)


def decode_s(isl, osl, batch=SLOTS):
    return (osl - 1) * decode_step_s(batch, isl + osl / 2) / batch


def capacity(isl, osl, layout, batch=SLOTS):
    tp, td = prefill_s(isl), decode_s(isl, osl, batch)
    if layout == "coloc":
        return 4 / (tp + td)
    n_p, n_d = SPLITS[layout]
    return min(n_p / tp, n_d / td)


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    cal = json.loads((HERE / "calibration.json").read_text())
    print(f"weights {M['weight_bytes'] / 1e9:.2f} GB, KV/token {M['kv_bytes_per_token'] / 1024:.0f} KiB")
    print("prefill   L   roofline  measured  ratio")
    for L in (512, 1024, 1536, 2000):
        r, m = prefill_s(L), cal["prefill"][str(L)]["p50_s"]
        print(f"        {L:5d}  {r * 1e3:7.1f}  {m * 1e3:7.1f}   {m / r:.2f}")
    print("decode step  B  ctx  roofline  measured  ratio")
    for d in cal["decode"]:
        if d["batch"] in (16, 64):
            r = decode_step_s(d["batch"], d["ctx"])
            print(f"           {d['batch']:3d} {d['ctx']:5d}  {r * 1e3:6.2f}  {d['p50_s'] * 1e3:6.2f}   {d['p50_s'] / r:.2f}")


if __name__ == "__main__":
    main()
