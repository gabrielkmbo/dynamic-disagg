"""Experiment 7 data prep (CPU only): Azure LLM 2024 trace -> scaled, thinned 30-min segments.

    nice -n 19 python experiments/07-readjust/prepare.py

Steps (workload-experiments.md, "Experiment 7"):
1. check the two CSVs, record their sha256 in data/README.md;
2. merge the overlap 2024-05-12 00:00 to 05-17 00:00 UTC (code + conversation), save data/azure24_overlap.parquet;
3. scale lengths by f = 1/4 (prefill-only OSL 1 requests stay prefill-only);
4. utilization model from experiment 4's calibration, per 60 s window and layout (ranking only, not a result);
5. pick segment 1 (most changes of predicted best layout) and segment 2 (random, seed 1234), set p per segment so the
   predicted best fixed layout peaks at rho 0.85;
6. write traces/seg{1,2}.jsonl, segments.json and predicted_timeline_seg{1,2}.png.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP4 = HERE.parent / "04-workload-split-flash2"
DATA = HERE / "data"
CSVS = {"code": "AzureLLMInferenceTrace_code_1week.csv", "conv": "AzureLLMInferenceTrace_conv_1week.csv"}
START, END = pd.Timestamp("2024-05-12", tz="UTC"), pd.Timestamp("2024-05-17", tz="UTC")
S, SEED, F = 2048, 1234, 4
LAYOUTS = {"1p3d": (1, 3), "2p2d": (2, 2), "3p1d": (3, 1), "coloc": (4, 4)}
WIN, SEG, LEAD, STEP = 60, 1800, 60, 300  # model window, segment, lead-in, candidate start grid (s)
TARGET_RHO = 0.85
SLOTS = 64
# User decision (2026-11-29 03:05 UTC): the model predicts coloc best in every window (0 changes in every
# candidate), so "picked" is only a tie-break. Run only the random segment. Segment 1 is still computed because
# segment 2 is drawn from the candidates that don't overlap it; it gets no trace and no timeline.
DROPPED = {1: "user decision: model predicts one layout everywhere, so the picked segment is only a tie-break"}
# Gate 4 (thinning check) missed: coloc at p 0.777 got 0.0% (measured offered load 1.061 per GPU vs the model's 0.85;
# the model counts coloc decode as slot share, not GPU time). One adjustment, chosen by the user (2026-11-29 08:45 UTC):
# scale by measured load so the busiest minute sits at 0.85: p = 0.7774 * 0.85 / (1.061 * 1.1312 peak/mean minute).
P_GATE4 = {2: 0.5506}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def load_overlap():
    """Merged overlap as (t_s from START, isl, osl, service 0=code 1=conv), sorted by time. Cached as parquet."""
    out = DATA / "azure24_overlap.parquet"
    if out.exists():
        return pd.read_parquet(out)
    parts = []
    for svc, name in enumerate(CSVS.values()):
        for chunk in pd.read_csv(DATA / name, chunksize=2_000_000):
            t = pd.to_datetime(chunk["TIMESTAMP"], utc=True, format="ISO8601")
            keep = (t >= START) & (t < END)
            parts.append(pd.DataFrame({
                "t_s": ((t[keep] - START).dt.total_seconds()).to_numpy(),
                "isl": chunk.loc[keep, "ContextTokens"].to_numpy(np.int32),
                "osl": chunk.loc[keep, "GeneratedTokens"].to_numpy(np.int32),
                "service": np.int8(svc)}))
    df = pd.concat(parts, ignore_index=True).sort_values(["t_s", "service"], kind="stable", ignore_index=True)
    df.to_parquet(out)
    return df


def scale(df):
    """Lengths / 4: OSL 1 stays 1 (prefill-only), other OSL >= 2, and ISL' + OSL' <= 2048."""
    isl = np.maximum(1, np.round(df["isl"].to_numpy() / F)).astype(np.int32)
    osl = np.where(df["osl"].to_numpy() == 1, 1, np.maximum(2, np.round(df["osl"].to_numpy() / F))).astype(np.int32)
    over = isl + osl > S
    isl = np.where(over, S - osl, isl)
    return isl, osl, float(over.mean())


class Calibration:
    """Prefill p50 by length and decode step by (context, batch), from experiment 4 (flash2, one A100)."""

    def __init__(self):
        cal = [json.loads((EXP4 / n).read_text()) for n in
               ("calibration.json", "calibration_extra.json", "calibration_decode_small.json")]
        pre = {int(k): v["p50_s"] for c in cal[:2] for k, v in c["prefill"].items()}
        self.pl = np.array(sorted(pre), float)
        self.pt = np.array([pre[k] for k in sorted(pre)])
        # below 256 tokens (uncalibrated; gate 2 measures 64/128/256) extrapolate the 256-512 line
        self.slope = (pre[512] - pre[256]) / 256
        steps = {(d["ctx"], d["batch"]): d["p50_s"] for c in (cal[0], cal[2]) for d in c["decode"]}
        self.ctxs = np.array(sorted({c for c, _ in steps}), float)
        self.batches = np.array(sorted({b for _, b in steps}), float)
        self.grid = np.array([[steps[(int(c), int(b))] for b in self.batches] for c in self.ctxs])

    def prefill(self, isl):
        isl = np.asarray(isl, float)
        low = self.pt[0] + self.slope * (isl - self.pl[0])
        return np.where(isl < self.pl[0], low, np.interp(isl, self.pl, self.pt))

    def step_rows(self, ctx):
        """Decode step at every calibrated batch, for each context (clamped to 512..1984)."""
        return np.stack([np.interp(ctx, self.ctxs, self.grid[:, j]) for j in range(len(self.batches))], -1)


def windows(t, isl, osl, svc, cal, n_win):
    """Per-60 s aggregates over the whole overlap."""
    w = (t // WIN).astype(np.int64)
    dec = np.maximum(osl - 1, 0).astype(float)  # decode steps (OSL 1 never reaches decode)
    agg = dict(
        n=np.bincount(w, minlength=n_win).astype(float),
        code=np.bincount(w, weights=(svc == 0).astype(float), minlength=n_win),
        prefill_s=np.bincount(w, weights=cal.prefill(isl), minlength=n_win),
        dec_tokens=np.bincount(w, weights=dec, minlength=n_win),
        dec_ctx=np.bincount(w, weights=dec * (isl + osl / 2), minlength=n_win))
    agg["ctx"] = np.where(agg["dec_tokens"] > 0, agg["dec_ctx"] / np.maximum(agg["dec_tokens"], 1), 512.0)
    return agg


def rho_decode(tok_rate, rows, batches):
    """Slot utilization b/64 at the expected batch b = tok_rate * step(ctx, b) (Little's law, fixed point);
    above 1 when even 64 slots can't keep up (tok_rate * step(ctx, 64) / 64)."""
    full = tok_rate * rows[:, -1] / SLOTS
    b = np.full(len(tok_rate), float(SLOTS))
    for _ in range(40):
        j = np.clip(np.searchsorted(batches, b) - 1, 0, len(batches) - 2)
        b0, b1 = batches[j], batches[j + 1]
        s = rows[np.arange(len(b)), j] + (rows[np.arange(len(b)), j + 1] - rows[np.arange(len(b)), j]) * (b - b0) / (b1 - b0)
        b = np.minimum(SLOTS, tok_rate * s)
    return np.where(full >= 1, full, b / SLOTS)


def rho(agg, sl, p, cal, rows):
    """{layout: per-window score}: max(rho_P, rho_D) on split layouts, rho_P + rho_D over 4 GPUs for coloc."""
    out = {}
    for lay, (n_p, n_d) in LAYOUTS.items():
        rp = p * agg["prefill_s"][sl] / (n_p * WIN)
        rd = rho_decode(p * agg["dec_tokens"][sl] / WIN / n_d, rows, cal.batches)
        out[lay] = rp + rd if lay == "coloc" else np.maximum(rp, rd)
    return out


def best_fixed(scores):
    peak = {lay: float(s.max()) for lay, s in scores.items()}
    return min(peak, key=peak.get), peak


def solve_p(agg, sl, cal, rows):
    """p such that the best fixed layout's peak 60 s score is TARGET_RHO (scores grow monotonically with p)."""
    def f(p):
        return best_fixed(rho(agg, sl, p, cal, rows))[1]
    if min(f(1.0).values()) < TARGET_RHO:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if min(f(mid).values()) < TARGET_RHO else (lo, mid)
    return (lo + hi) / 2


def candidate(agg, start, cal, rows_all):
    sl = slice(start // WIN, (start + SEG) // WIN)
    rows = rows_all[sl]
    p = solve_p(agg, sl, cal, rows)
    if p is None:
        return None
    scores = rho(agg, sl, p, cal, rows)
    names = list(LAYOUTS)
    best = [names[i] for i in np.argmin(np.stack([scores[k] for k in names]), 0)]
    share = agg["code"][sl] / np.maximum(agg["n"][sl], 1)
    return dict(start_s=start, p=p, changes=sum(a != b for a, b in zip(best, best[1:])),
                code_share_var=float(share.var()), best=best, scores=scores, share=share,
                rate=agg["n"][sl] / WIN, fixed=best_fixed(scores))


def write_trace(k, seg, t, isl, osl, svc):
    lo, hi = seg["start_s"] - LEAD, seg["start_s"] + SEG
    i0, i1 = np.searchsorted(t, lo), np.searchsorted(t, hi)
    keep = np.random.default_rng(SEED).random(i1 - i0) < seg["p"]
    idx = np.arange(i0, i1)[keep]
    path = HERE / "traces" / f"seg{k}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as f:
        for rid, i in enumerate(idx):
            f.write(json.dumps(dict(rid=rid, prompt_len=int(isl[i]), output_len=int(osl[i]),
                                    arrival_s=float(t[i] - lo), service=["code", "conv"][svc[i]],
                                    scored=bool(t[i] >= seg["start_s"]))) + "\n")
    return len(idx), int((t[idx] >= seg["start_s"]).sum())


def plot(k, seg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"coloc": "#264653", "1p3d": "#2a9d8f", "2p2d": "#e9a33b", "3p1d": "#c75c48"}
    x = np.arange(len(seg["rate"]))
    fig, (a, a2, b) = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 2]))
    a.plot(x, np.array(seg["rate"]) * seg["p"], color="#111", lw=2)
    a.set_ylabel("req/s after thinning")
    a2.plot(x, 100 * np.array(seg["code_share"]), color="#111", lw=2)
    a2.set_ylabel("code share (%)")
    for lay, s in seg["scores"].items():
        b.plot(x, s, color=colors[lay], lw=2, label=lay)
    b.scatter(x, np.full(len(x), 0.05), c=[colors[lay] for lay in seg["predicted_best"]], marker="s", s=25,
              label="predicted best")
    b.axhline(TARGET_RHO, ls="--", color="grey", lw=0.8)
    b.set_ylabel("model score (lower is better)")
    b.set_xlabel("minute in segment")
    b.legend(fontsize=8, ncol=5, frameon=False)
    for ax in (a, a2, b):
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"Segment {k} ({seg['kind']}), {seg['start_utc'][:16]} UTC: p = {seg['p']:.3f}, "
                 f"best fixed (model) {seg['best_fixed']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / f"predicted_timeline_seg{k}.png", dpi=120)
    plt.close(fig)


def main():
    sums = {n: sha256(DATA / f) for n, f in CSVS.items()}
    df = load_overlap()
    t = df["t_s"].to_numpy()
    svc = df["service"].to_numpy()
    isl, osl, clipped = scale(df)
    n_win = int((END - START).total_seconds()) // WIN
    cal = Calibration()
    agg = windows(t, isl, osl, svc, cal, n_win)
    rows_all = cal.step_rows(agg["ctx"])
    # a candidate needs its 60 s lead-in inside the overlap
    cands = [c for s in range(STEP, n_win * WIN - SEG + 1, STEP) if (c := candidate(agg, s, cal, rows_all))]
    seg1 = max(cands, key=lambda c: (c["changes"], c["code_share_var"]))
    free = [c for c in cands if c["start_s"] - LEAD >= seg1["start_s"] + SEG or c["start_s"] + SEG <= seg1["start_s"] - LEAD]
    seg2 = free[int(np.random.default_rng(SEED).integers(len(free)))]
    segments = []
    for k, (c, kind) in enumerate([(seg1, "picked"), (seg2, "random")], 1):
        seg = dict(kind=kind, start_s=c["start_s"], end_s=c["start_s"] + SEG, lead_in_s=LEAD,
                   start_utc=str(START + pd.Timedelta(seconds=c["start_s"])),
                   end_utc=str(START + pd.Timedelta(seconds=c["start_s"] + SEG)), p=c["p"],
                   best_fixed=c["fixed"][0], peak_score=c["fixed"][1], changes=c["changes"],
                   code_share_var=c["code_share_var"], predicted_best=c["best"],
                   rate=c["rate"].tolist(), code_share=c["share"].tolist(),
                   scores={k2: v.tolist() for k2, v in c["scores"].items()})
        if k in DROPPED:
            seg["dropped"] = DROPPED[k]
            segments.append(seg)
            print(f"seg{k} {kind}: {seg['start_utc']} dropped ({DROPPED[k]})")
            continue
        if k in P_GATE4:
            seg["p_model"], seg["p"] = seg["p"], P_GATE4[k]
            seg["p_note"] = "gate 4 rerun: p scaled by the measured coloc load at p_model (see P_GATE4)"
        seg["n_requests"], seg["n_scored"] = write_trace(k, seg, t, isl, osl, svc)
        seg["trace_file_sha256"] = sha256(HERE / "traces" / f"seg{k}.jsonl")
        plot(k, seg)
        segments.append(seg)
        print(f"seg{k} {kind}: {seg['start_utc']} p={seg['p']:.3f} best fixed {seg['best_fixed']} "
              f"changes {seg['changes']} requests {seg['n_requests']} (scored {seg['n_scored']})")
    hours = (t // 3600).astype(int)
    code_h = np.bincount(hours, weights=(svc == 0)) / np.bincount(hours)
    meta = dict(source=CSVS, sha256=sums, overlap=[str(START), str(END)], n_overlap=len(df),
                mean_rate=len(df) / (n_win * WIN), clipped_frac=clipped, n_candidates=len(cands),
                hourly_code_share=[float(code_h.min()), float(code_h.max())],
                hourly_rate=[float(np.bincount(hours).min() / 3600), float(np.bincount(hours).max() / 3600)],
                code_osl_floor_added=float((osl[svc == 0].sum() / np.where(df["osl"].to_numpy()[svc == 0] == 1, 1,
                                           df["osl"].to_numpy()[svc == 0] / F).sum()) - 1),
                conv_osl_floor_added=float((osl[svc == 1].sum() / np.where(df["osl"].to_numpy()[svc == 1] == 1, 1,
                                           df["osl"].to_numpy()[svc == 1] / F).sum()) - 1),
                prefill_only_code_frac=float((df["osl"].to_numpy()[svc == 0] == 1).mean()),
                model=dict(window_s=WIN, target_rho=TARGET_RHO, note="ranking only; see prepare.py docstrings"),
                segments=segments)
    (HERE / "segments.json").write_text(json.dumps(meta, indent=1) + "\n")
    (DATA / "README.md").write_text(
        "# Azure LLM Inference 2024 (DynamoLLM, HPCA'25; CC-BY), gitignored\n\n"
        + "".join(f"- `{CSVS[n]}`: sha256 `{h}`\n" for n, h in sums.items())
        + f"- `azure24_overlap.parquet`: {len(df)} requests, {START} to {END}, service 0 = code, 1 = conv\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "segments"}, indent=1))


if __name__ == "__main__":
    main()
