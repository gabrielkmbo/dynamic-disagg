"""Replay a one-branch, cross-round speculative speculative decoding policy."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from experiment_paths import RESULTS, RUNS
from transport import LINKS, delay_ms

DEVICES = ("a100", "v6e")
LOOKAHEAD = 8


def predict_outcome(history, proposal, lookahead=LOOKAHEAD):
    """Predict the accepted prefix and bonus/correction, charging each trigram query."""
    pos = calls = 0
    while pos <= len(proposal):
        calls += 1
        key = history[-3:]
        for start in range(len(history)-4, -1, -1):
            if history[start:start+3] == key:
                guesses = history[start+3:start+3+lookahead]
                break
        else:
            return None, calls
        for token in guesses:
            if pos == len(proposal) or token != proposal[pos]:
                return (pos, token), calls
            pos += 1
        # All available guesses matched, but the verifier outcome is still unknown.
        history = history + guesses
    raise AssertionError("outcome must be decided by the bonus token")


def transition(next_draft_ms, verification_window_ms, predictor_ready_ms, hit):
    """Change in elapsed time from speculation launched on a dedicated drafter.

    Window covers target verification and round-trip D/V control. A miss keeps
    the drafter busy until the wrong branch finishes, then redoes the branch.
    """
    if hit is None or predictor_ready_ms >= verification_window_ms:
        return 0.
    predicted_finish = predictor_ready_ms + next_draft_ms
    if hit:
        return max(verification_window_ms, predicted_finish) - verification_window_ms - next_draft_ms
    return max(0., predicted_finish - verification_window_ms)


def chip(name):
    return "a100" if name and ("cuda" in name.lower() or name.lower() == "a100") else name


def records(files):
    for file in files:
        opener = gzip.open if file.suffix == ".gz" else open
        with opener(file, "rt") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def jan_prompt(length, seed):
    # torch.Generator on CPU uses MT19937. Cross-check against native prompt_ids.
    import numpy as np
    words = np.random.RandomState(seed).randint(0, 2**32, size=length, dtype=np.uint32)
    return (10 + words.astype(np.uint64) % (151936-20)).tolist()


def pack(files, out):
    candidates, controls = {}, {}
    timings = defaultdict(list)
    for r in records(files):
        w = r.get("workload")
        if w not in ("A", "B", "C"):
            continue
        if r["kind"] == "profile":
            role = r["role"]
            dev = chip(r.get("device"))
            width = r["width"]
            model = r.get("model", "")
            if role == "append":
                if model == "Qwen3-0.6B" and width == 1:
                    role = "draft_decode"
                elif model == "Qwen3-8B":
                    role = "target_verify"
                else:
                    continue
            if role in ("target_verify", "draft_decode", "ngram") and dev in (*DEVICES,"cpu"):
                if role == "ngram" and width != LOOKAHEAD:
                    continue
                times = r["samples_ms"] if "samples_ms" in r else [r["ms"]]
                timings[w,dev,role,width].extend(times)
            continue
        if (r["kind"] != "request" or r.get("mini_width",0) or r.get("serial_verify")
                or r.get("verify_layout") == "padded" or r.get("ngram_device")):
            continue
        wkey = r["workload"], r["seed"], r["isl"], len(r["token_ids"])
        target = chip(r["target_device"])
        k = r["draft_width"]
        if not k:
            controls[target,wkey] = r["token_ids"]
        elif chip(r["draft_device"]) in DEVICES and all("proposed_token_ids" in q for q in r["rounds"]):
            key = target, chip(r["draft_device"]), wkey, k
            candidates.setdefault(key, r)

    with out.open("wb") as dest, gzip.GzipFile(fileobj=dest, mode="wb", filename="", mtime=0) as stream:
        def emit(row):
            stream.write((json.dumps(row,separators=(",", ":"))+"\n").encode())
        for (w,dev,role,width),times in sorted(timings.items()):
            emit(dict(kind="timing",workload=w,device=dev,role=role,width=width,ms=median(times),n=len(times)))
        for (target,draft,wkey,k),r in sorted(candidates.items()):
            w,seed,isl,osl = wkey
            if osl != {"A":1472,"B":320,"C":64}[w]:
                continue
            prompt = jan_prompt(isl,seed)
            digest = hashlib.sha256(json.dumps(prompt,separators=(",",":")).encode()).hexdigest()
            if (r.get("prompt_ids",prompt) != prompt or r.get("prompt_sha256",digest) != digest):
                raise ValueError(f"Jan prompt generator differs at {w}/{seed}")
            tokens, pos = r["token_ids"], 1
            seen = controls.get((target,wkey))
            parity = tokens == seen if seen is not None else r.get("matches_reference")
            observations = []
            for q in r["rounds"]:
                accepted, count = q["accepted"], q["emitted"]
                proposal = q["proposed_token_ids"]
                confirmed = min(accepted,count)
                if (count != min(accepted+1,len(tokens)-pos)
                        or proposal[:confirmed] != tokens[pos:pos+confirmed]):
                    raise ValueError(f"inconsistent committed prefix at {w}/{seed}/{pos}")
                # Use only committed history from before this verification.
                predicted,calls = predict_outcome(prompt+tokens[:pos],proposal)
                actual = None if count <= accepted else (accepted, tokens[pos+count-1])
                if actual is not None and accepted < len(proposal) and proposal[accepted] == actual[1]:
                    raise ValueError(f"invalid correction at {w}/{seed}/{pos}")
                observations.append([len(proposal),count,predicted,actual,calls])
                pos += count
            if pos != len(tokens):
                raise ValueError("rounds do not cover the output")
            emit(dict(kind="request",workload=w,seed=seed,width=k,source_target=target,
                      source_draft=draft,parity=parity,observations=observations))


def rows_for(data, links):
    prices, requests = {}, defaultdict(list)
    for r in records([data]):
        if r["kind"] == "timing":
            prices[r["workload"],r["device"],r["role"],r["width"]] = r["ms"]
        else:
            requests[r["workload"],r["width"],r["source_target"],r["source_draft"]].append(r)
    for (w,k,target,source_draft),group in sorted(requests.items()):
        for draft in DEVICES:
            for light in ("cpu", *DEVICES):
                unit = prices.get((w,draft,"draft_decode",1))
                lookup = prices.get((w,light,"ngram",LOOKAHEAD))
                if unit is None or lookup is None:
                    continue
                for link in links:
                    base_sum = delta_sum = 0.
                    count = launched = predictions = hits = lookup_calls = 0
                    # Model target/draft and accelerator predictor as distinct pools.
                    # CPU predictor lives on the working draft node.
                    seed_deltas = {}
                    for r in group:
                        delta_for_seed = 0.
                        obs = r["observations"]
                        prior = 1
                        remaining = sum(o[1] for o in obs)
                        for curr, nxt in zip(obs,obs[1:]):
                            proposed, emitted, prediction, verified, calls = curr
                            next_width = nxt[0]
                            if next_width == 0:
                                continue
                            base = unit * next_width
                            base_sum += base
                            count += 1
                            # Near the fixed output cap every candidate must give the same
                            # next width, or a predicted branch would know the future.
                            interior = proposed == k and remaining > 2*(k+1)
                            if interior:
                                confirm = prices[w,target,"target_verify",proposed+1]
                                if target == draft:
                                    # Separate chips on the same node (same fabric as spec_replay.wire).
                                    confirm += 2*.145 + 8*(4*proposed+8)/(674e6)
                                else:
                                    confirm += delay_ms(link,4*proposed) + delay_ms(link,8)
                                lookup_calls += calls
                                ready = calls * lookup
                                if light == draft:
                                    # Additional local accelerator receives history deltas and proposal.
                                    ready += 2*.145 + 8*(4*(prior+proposed)+8)/(674e6)
                                elif light != "cpu":
                                    ready += delay_ms(link,4*(prior+proposed)) + delay_ms(link,8)
                                hit = None if prediction is None else prediction == verified
                                predictions += hit is not None
                                if hit is not None and ready < confirm:
                                    launched += 1
                                    hits += hit
                                delta_for_seed += transition(base,confirm,ready,hit)
                            prior = emitted
                            remaining -= emitted
                        seed_deltas[r["seed"]] = delta_for_seed
                        delta_sum += delta_for_seed
                    if count:
                        # One row per source. A different draft device reuses the saved
                        # proposal stream and is explicitly marked as a transfer assumption.
                        yield dict(workload=w,width=k,target=target,draft=draft,source_draft=source_draft,
                                   ssd_device=light,link=link,requests=len(group),rounds=count,
                                   parity_ok=sum(r["parity"] is True for r in group),
                                   parity_bad=sum(r["parity"] is False for r in group),
                                   parity_unknown=sum(r["parity"] is None for r in group),
                                   predictions=predictions,launched=launched,hits=hits,lookup_calls=lookup_calls,
                                   mean_baseline_next_draft_ms=round(base_sum/count,6),
                                   mean_adjusted_next_draft_ms=round((base_sum+delta_sum)/count,6),
                                   mean_delta_ms=round(delta_sum/count,6)), seed_deltas



def request_deltas(data=RUNS / "verification/ssd-inputs.jsonl.gz"):
    """Exact total critical-path change in ms, indexed by native prompt seed.

    Outer key: (workload, width, target, draft, source_draft, ssd_device, link).
    Use the actual input seed (1234 + rid in Jan's measured prompt streams).
    """
    keys = ("workload","width","target","draft","source_draft","ssd_device","link")
    return {tuple(summary[k] for k in keys): by_seed
            for summary,by_seed in rows_for(data, LINKS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action",required=True)
    p = sub.add_parser("pack",help="pack measured profiles and native round decisions")
    p.add_argument("files",nargs="+",type=Path)
    p.add_argument("--out",type=Path,default=RUNS / "verification/ssd-inputs.jsonl.gz")
    p = sub.add_parser("replay",help="write link/compute sensitivity for the recorded requests")
    p.add_argument("--input",type=Path,default=RUNS / "verification/ssd-inputs.jsonl.gz")
    p.add_argument("--out",type=Path,default=RESULTS / "verification/ssd-stage-costs.csv")
    p.add_argument("--links",nargs="+",choices=LINKS,default=LINKS)
    args = ap.parse_args()
    if args.action == "pack":
        pack(args.files,args.out)
    else:
        rows = [summary for summary,_ in rows_for(args.input,args.links)]
        with args.out.open("w") as f:
            writer = csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
