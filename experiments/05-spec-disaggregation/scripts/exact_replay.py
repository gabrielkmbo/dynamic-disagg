"""Replay Jan arrivals over four batch-one chips using token-checked, full-length trials.

Inputs contain complete native requests and their independent greedy controls. A hardware-migrated prefill
or drafter without a matching native acceptance trace is a conditional timing
estimate. The source slot letters G and T denote A100 and TPU v6e.
"""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

from experiment_paths import RESULTS, RUNS
from score import presets, summarize, write_table
from spec_replay import DRAFT_KV, TARGET_KV, arrival_trace, wire
from ssd import LOOKAHEAD, jan_prompt, predict_outcome, records, transition
from transport import components


def device(value):
    if value and ("cuda" in value.lower() or "a100" in value.lower()):
        return "G"
    if value and ("tpu" in value.lower() or "v6e" in value.lower()):
        return "T"
    raise ValueError(f"unrecognized accelerator {value!r}")


def digest(tokens):
    return hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode()
    ).hexdigest()


def checked_samples(files):
    params = presets()
    by_key = {}
    for f in files:
        for r in records([f]):
            if r.get("kind") != "request" or r["workload"] not in params:
                continue
            w, seed, target = r["workload"], r["seed"], device(r["target_device"])
            p = params[w]
            if len(r["token_ids"]) != p["osl"] or r["isl"] != p["isl"]:
                continue
            mode = r.get("mode", "sd" if r["draft_width"] else "ar").lower()
            if mode not in {"ar", "sd", "ssd"} or r["draft_width"] not in (0, 4):
                continue
            draft = device(r["draft_device"]) if mode != "ar" else ""
            dp = (
                device(r.get("draft_prefill_device") or r["draft_device"])
                if draft
                else ""
            )
            tp = device(r.get("target_prefill_device") or r["target_device"])
            if r.get("target_verifier", "").startswith("legacy"):
                raise ValueError("legacy HF verifier in exact corpus")
            # Host-argmax TPU controls and HF GPU drafters have substantially
            # different costs. Mixed-worker control AR repeats can also include
            # RPC overhead. Only independent local controls calibrate serving.
            if mode == "ar" and (
                (target == "T" and r.get("argmax") != "device")
                or (target == "G" and r.get("draft_impl") != "flash2")
            ):
                continue
            if draft == "G" and r.get("draft_impl") != "flash2":
                continue
            key = w, target, tp, draft, dp, seed, mode
            if key in by_key and by_key[key][0]["token_ids"] != r["token_ids"]:
                raise ValueError(f"conflicting greedy output for {key}")
            by_key.setdefault(key, (r, r.get("source_file", f.name)))
    output, mismatched = [], set()
    for key, (r, _) in by_key.items():
        w, v, tp, d, dp, seed, mode = key
        ref = by_key.get((w, v, v, "", "", seed, "ar"))
        if ref and r["token_ids"] != ref[0]["token_ids"]:
            mismatched.add((w, v, tp, d, dp, mode))
    for group in sorted(mismatched):
        print(f"withholding placement with mismatched tokens: {group}")
    for (w, v, tp, d, dp, seed, mode), (r, filename) in sorted(by_key.items()):
        tokens = r["token_ids"]
        prompt = jan_prompt(r["isl"], seed)
        if r.get("prompt_ids", prompt) != prompt or seed != 1234 + r["rid"]:
            raise ValueError("Jan prompt or seed/rid differs")
        reference = by_key.get((w, v, v, "", "", seed, "ar"))
        if not reference or (w, v, tp, d, dp, mode) in mismatched:
            continue
        if r.get("target_revision") != reference[0].get("target_revision"):
            raise ValueError(
                "speculation and its oracle used different target checkpoints"
            )
        rounds, pos, light_bytes = [], 1, []
        history_bytes = (
            len(json.dumps(prompt, separators=(",", ":"))) + 1 + len(str(tokens[0]))
        )
        for q in r["rounds"] if d else ():
            cand = q["proposed_token_ids"]
            accepted, count = q["accepted"], q["emitted"]
            if (
                count != accepted + 1
                or tokens[pos : pos + accepted] != cand[:accepted]
                or pos + count > len(tokens)
                or (accepted < len(cand) and cand[accepted] == tokens[pos + accepted])
            ):
                raise ValueError(f"invalid commit in {filename} at {pos}")
            eligible = len(tokens) - pos > 2 * r["draft_width"] + 2
            prediction, calls = (
                predict_outcome(prompt + tokens[:pos], cand) if eligible else (None, 0)
            )
            hit = (
                prediction == (accepted, tokens[pos + accepted])
                if prediction is not None
                else None
            )
            if q.get("launched") and (
                bool(q["hit"]) != hit or tuple(q["forecast"]) != prediction
            ):
                raise ValueError("live and offline forecasts disagree")
            rounds.append([len(cand), count, q["draft_ms"], q["verify_ms"], calls, hit])
            light_bytes.append(
                3 + history_bytes + len(json.dumps(cand, separators=(",", ":")))
            )
            history_bytes += sum(1 + len(str(t)) for t in tokens[pos : pos + count])
            pos += count
        if d and pos != len(tokens):
            raise ValueError(f"incomplete exact trace {filename}/{seed}")
        output.append(
            dict(
                workload=w,
                seed=seed,
                mode=mode,
                v=v,
                tp=tp,
                d=d,
                dp=dp,
                source=filename,
                reference_source=reference[1],
                paired_worker=(
                    d == v
                    and bool(d)
                    and (
                        (
                            r.get("physical_draft_chip") is not None
                            and str(r["physical_draft_chip"])
                            != str(r.get("physical_target_chip"))
                        )
                        or (
                            r["draft_device"] != r["target_device"]
                            and r.get("draft_prefill_device", r["draft_device"])
                            == r["draft_device"]
                        )
                    )
                ),
                output_sha256=digest(tokens),
                prompt_sha256=digest(prompt),
                target_pf=r["target_prefill_ms"],
                draft_pf=r["draft_prefill_ms"],
                # native_cross times remote method calls including the wire. Its
                # GPU target and migrated GPU prefills are local stage timings.
                local_gpu_target=(
                    v == "G"
                    and d == "T"
                    and r.get("target_verifier") == "frozen-flash2-step"
                ),
                migrated_dpf=bool(r.get("kv_bytes")) and dp != d,
                ttft=r["ttft_ms"],
                tpot=r["tpot_ms"],
                rounds=rounds,
                light_bytes=light_bytes,
            )
        )
    if not output:
        raise ValueError("no complete requests with an independent frozen oracle")
    return output


def layouts():
    for x in "GT":
        yield "colocated4", x * 4, ("AR", "SD")
    for v, d in itertools.product("GT", repeat=2):
        modes = ("AR", "SD", "SSD") if v == d else ("SD", "SSD")
        yield "paired2", (v + d) * 2, modes
        if v == d:
            yield "paired2-wall", (v + d) * 2, ("SD", "SSD")
    for arch in ("direct", "split-draft"):
        for slots in itertools.product("GT", repeat=4):
            # Direct has two equivalent prefill replicas, so sort the pair.
            if arch == "direct" and slots[0] > slots[1]:
                continue
            yield arch, "".join(slots), ("SD", "SSD")


def role_slots(architecture, lane, rid):
    """Physical indices in target prefill, draft prefill, draft decode, verify order."""
    if architecture == "colocated4":
        return (lane,) * 4
    if architecture.startswith("paired2"):
        return 2 * lane, 2 * lane + 1, 2 * lane + 1, 2 * lane
    if architecture == "direct":
        return rid % 2, 2, 2, 3
    return 0, 1, 2, 3


class Corpus:
    def __init__(self, samples):
        self.groups = defaultdict(list)
        self.pf = defaultdict(list)
        self.costs = defaultdict(list)
        for r in samples:
            w, v, d = r["workload"], r["v"], r["d"]
            self.groups[w, v, r["tp"], d, r["dp"], r["mode"]].append(r)
            # Cross-machine wrappers can include SSH/JSON at every operation. Use
            # homogeneous worker costs to price migrated stages without those delays.
            if (d and (d != v or r["dp"] != d)) or r["tp"] != v:
                continue
            if r["mode"] == "ar":
                self.pf[w, v, "target"].append(r["target_pf"])
            if r["mode"] != "sd":
                continue
            self.pf[w, d, "draft"].append(r["draft_pf"])
            catch = False
            for width, emitted, draft, verify, *_ in r["rounds"]:
                self.costs[w, d, "draft", width, catch].append(draft)
                self.costs[w, v, "verify", emitted, False].append(verify)
                catch = width > 0 and emitted == width + 1
        self.pf = {k: median(x) for k, x in self.pf.items()}
        self.costs = {k: median(x) for k, x in self.costs.items()}
        self.ngram = {
            r["workload"]: r["ms"]
            for r in records([RUNS / "verification/ssd-inputs.jsonl.gz"])
            if r.get("kind") == "timing"
            and r["device"] == "cpu"
            and r["role"] == "ngram"
            and r["width"] == LOOKAHEAD
        }

    def source(self, w, roles, mode, native_wall, seed=None):
        tp, dp, d, v = roles
        if mode == "AR":
            return self.groups.get((w, v, v, "", "", "ar")), "exact-source"
        source_mode = "ssd" if mode == "SSD" and native_wall else "sd"
        # Prefer the actual target/draft pairing, then the native target with
        # a different draft. Never borrow acceptance from a different target.
        found = [
            (key, group)
            for key, group in self.groups.items()
            if key[0] == w and key[1] == v and key[5] == source_mode and key[3]
        ]
        if seed is not None:
            found = [
                (key, [r for r in group if r["seed"] == seed]) for key, group in found
            ]
            found = [(key, group) for key, group in found if group]
        if not found:
            return None, ""
        key, group = min(
            found,
            key=lambda x: (
                x[0][3] != d,
                x[0][2] != tp,
                x[0][4] != dp,
                -len(x[1]),
                x[0],
            ),
        )
        flags = []
        if key[2] != tp:
            flags.append("target-kv")
        if key[3] != d:
            flags.append("drafter")
        if key[4] != dp:
            flags.append("draft-kv")
        if native_wall:
            group = [r for r in group if r["paired_worker"]]
        return group, "conditional-" + "+".join(flags) if flags else "exact-source"

    @lru_cache(maxsize=None)
    def cost(self, w, chip, role, count, catch):
        key = w, chip, role, count, catch
        if key in self.costs:
            return self.costs[key]
        if count == 0:
            return 0.0
        # A short tail can have a width absent from native samples; interpolate
        # by actual single-step count. A catch-up adds one draft step.
        choices = [
            (abs(n - count), other != catch, value * (count + catch) / (n + other))
            for (wl, h, r, n, other), value in self.costs.items()
            if (wl, h, r) == (w, chip, role) and n
        ]
        if not choices:
            raise KeyError((w, chip, role))
        return min(choices)[-1]

    def stage_costs(self, w, slots, ids, row):
        tp, dp, d, v = ids
        htp, hdp, hd, hv = (slots[i] for i in ids)

        local = row["tp"] == row["v"] == row["d"] == row["dp"]
        target_pf = (
            row["target_pf"]
            if htp == row["tp"] and (local or row.get("local_gpu_target"))
            else self.pf[w, htp, "target"]
        )
        draft_pf = (
            row["draft_pf"]
            if hdp == row["dp"] and (local or row.get("migrated_dpf"))
            else self.pf[w, hdp, "draft"]
        )
        rounds = row["rounds"]
        durations = []
        catch = False
        for width, emitted, draft, verify, calls, hit in rounds:
            draft = (
                draft
                if local and hd == row["d"]
                else self.cost(w, hd, "draft", width, catch)
            )
            verify = (
                verify
                if (local or row.get("local_gpu_target")) and hv == row["v"]
                else self.cost(w, hv, "verify", emitted, False)
            )
            durations.append((draft, verify))
            catch = width > 0 and emitted == width + 1
        return target_pf, draft_pf, durations

    def stages(self, w, p, slots, ids, link, mode, row):
        _, _, d, v = ids

        def name(i):
            return slots[i] + "." + str(i)

        target_pf, draft_pf, durations = self.stage_costs(w, slots, ids, row)
        rounds = row["rounds"]
        total = 0.0
        for i, (width, _, _, _, calls, hit) in enumerate(rounds):
            draft, verify = durations[i]
            out = wire(name(d), name(v), link, width * 4) if width else 0.0
            ack = wire(name(v), name(d), link, 8) if i < len(rounds) - 1 else 0.0
            total += draft + out + verify + ack
            if mode == "SSD" and d != v and i < len(rounds) - 1:
                total += transition(
                    durations[i + 1][0], out + verify + ack, self.ngram[w] * calls, hit
                )
        return target_pf, draft_pf, total


def simulate(corpus, p, w, arch, slots, mode, link):
    """FCFS pinned D/V lanes. Dedicated P workers have one KV buffer until delivery."""
    lanes = 4 if arch == "colocated4" else 2 if arch.startswith("paired2") else 1
    free = [0.0] * 4
    link_free = defaultdict(float)
    rows, sources, flags = [], {}, set()
    seeds, stage_cache, selection = set(), {}, {}
    for rid, arrival in enumerate(arrival_trace(p)):
        lane = min(range(lanes), key=lambda i: free[role_slots(arch, i, rid)[3]])
        ids = role_slots(arch, lane, rid)
        tp, dp, d, v = ids
        chips = tuple(slots[i] for i in ids)
        if chips not in selection:
            selection[chips] = corpus.source(w, chips, mode, arch == "paired2-wall")
        group, flag = selection[chips]
        if not group:
            return None
        sample = group[rid % len(group)]
        seeds.add(sample["seed"])
        flags.add(flag)
        sources[sample["source"]] = sample
        if mode == "AR" or arch == "paired2-wall":
            # Empirical paired worker wall times already include IPC, Python,
            # first-token delivery, launch, and repair overhead. Avoid adding twice.
            start = max(arrival, free[v])
            first = start + sample["ttft"]
            finish = first + (p["osl"] - 1) * sample["tpot"]
        else:
            key = ids, sample["source"], sample["seed"]
            if key not in stage_cache:
                stage_cache[key] = corpus.stages(w, p, slots, ids, link, mode, sample)
            tpf, dpf, decode = stage_cache[key]
            first = max(arrival, free[tp]) + tpf
            draft_first = max(arrival, free[dp], first if dp == tp else 0.0) + dpf
            ready = [
                first
                + wire(slots[tp] + "." + str(tp), slots[d] + "." + str(d), link, 4)
            ]
            # Wait for pinned decode KV capacity before transfer. Independent
            # full-duplex directions can overlap. Serialize same-direction bulk.
            transfers = [(first, tp, v, TARGET_KV), (draft_first, dp, d, DRAFT_KV)]
            for at, src, dst, n in sorted(transfers):
                if src == dst:
                    ready.append(at)
                    continue
                path = slots[src], slots[dst]
                latency, serial = (
                    (0.145, 8 * n * p["isl"] / 674e6)
                    if path[0] == path[1]
                    else components(link, n * p["isl"])
                )
                start = max(at, free[dst], link_free[path])
                link_free[path] = start + serial
                delivered = start + serial + latency
                ready.append(delivered)
                free[src] = delivered
            finish = max(*ready, free[d], free[v]) + decode
        free[d] = free[v] = finish
        rows.append(
            dict(
                rid=rid,
                ttft_ms=first - arrival,
                tpot_ms=(finish - first) / (p["osl"] - 1),
            )
        )
    metric, curve = summarize(rows, p["ttft"], p["tpot"])
    valid = flags == {"exact-source"}
    label = dict(workload=w, architecture=arch, slots=slots, mode=mode, link=link)
    result = dict(
        **label,
        source_target="".join(sorted({r["v"] for r in sources.values()})),
        source_draft="".join(sorted({r["d"] for r in sources.values()})),
        source_prompts=len(seeds),
        source_exact=True,
        qualification=";".join(sorted(flags)),
        **metric,
        correct_joint90_ttft_ms=metric["joint90_ttft_ms"] if valid else "",
        correct_joint90_tpot_ms=metric["joint90_tpot_ms"] if valid else "",
        chips=4,
        active_chips=2 if arch == "paired2" and mode == "AR" else 4,
        idle_chips=2 if arch == "paired2" and mode == "AR" else 0,
        decode_lanes=lanes,
        batch_per_lane=1,
        source_files=";".join(sorted(sources)),
    )
    return result, [
        dict(
            **label,
            ttft_ms=a,
            tpot_ms=b,
            joint_passes=sum(r["ttft_ms"] <= a and r["tpot_ms"] <= b for r in rows),
        )
        for a, b in curve
    ]


def run(inputs, out):
    corpus = Corpus(checked_samples(inputs))
    metrics, frontiers = [], []
    for w, p in presets().items():
        for arch, slots, modes in layouts():
            links = ("intra",) if len(set(slots)) == 1 else ("fabric100", "cloud-ssh")
            for mode, link in itertools.product(modes, links):
                try:
                    results = simulate(corpus, p, w, arch, slots, mode, link)
                except KeyError as exc:
                    # Missing homogeneous calibrations make these projections undefined.
                    print(f"no calibration for {w}/{arch}/{slots}: {exc}")
                    continue
                if results is not None:
                    row, curve = results
                    metrics.append(row)
                    frontiers.extend(curve)
    if not metrics:
        raise ValueError("No architectures calibrated")
    write_table(out / "exact-serving.csv", metrics)
    write_table(out / "exact-frontiers.csv.gz", frontiers)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--inputs", nargs="+", type=Path, default=[RUNS / "token-audits/exact-native.jsonl.gz"]
    )
    ap.add_argument("--out", type=Path, default=RESULTS / "communication")
    args = ap.parse_args()
    run(args.inputs, args.out)
