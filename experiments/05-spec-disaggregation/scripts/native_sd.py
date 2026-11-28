"""Batch-one greedy speculative decoding with real Qwen weights, rollback and KV migration.

Run from a checkout with the project dependencies on PYTHONPATH. Stage durations include
synchronization. Token release is timed when the target commits a block. Inputs A/B/C
are independent service-time samples at Jan's shapes, with no serving queue.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from scripts.jan_workload import apply_workload
from sim.calc import load_workload
from system import engine
from frozen_gpu import FrozenGPU

CLOCK = perf_counter
GIMLET = {"gimlet-model": (4096, 512), "gimlet-coding": (8192, 1024)}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def model_at(path, device):
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    return (
        AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True
        )
        .to(device)
        .eval()
    )


def forward(model, ids, cache, all_logits=False):
    # Verification consumes the last committed token plus the whole proposal in one pass.
    return model(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=0 if all_logits else 1,
    ).logits.argmax(-1)


@torch.inference_mode()
def prefill(model, ids):
    device = model.device
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        t = CLOCK()
        cache = DynamicCache()
        token = forward(model, torch.tensor([ids], device=device), cache)
        sync(device)
        return cache, token, (CLOCK() - t) * 1000


def move_cache(cache, model):
    layers = cache.to_legacy_cache()
    nbytes = sum(t.numel() * t.element_size() for pair in layers for t in pair)
    # Keep the source wire precision, then convert if the CPU worker uses float32.
    moved = tuple(tuple(t.to(model.device).to(model.dtype) for t in layer) for layer in layers)
    sync(model.device)
    return DynamicCache.from_legacy_cache(moved), nbytes


def ngram(history, length, width):
    """Latest previous occurrence of the last three tokens, with any continuation."""
    if not width or length <= 3:
        return history[:0]
    prefixes = history[: length - 1].unfold(0, 3, 1)
    matches = (prefixes == history[length - 3 : length]).all(dim=1)
    positions = torch.arange(matches.numel(), device=history.device)
    start = int(torch.where(matches, positions, -1).amax().item())
    if start < 0:
        return history[:0]
    return history[start + 3 : min(length, start + 3 + width)]


def cascade(draft, cache, output, prompt_len, span, history, mini_width, recent):
    """Generate the outer draft block using an n-gram model verified by the drafter."""
    base = prompt_len + len(output)
    history[base - recent : base] = torch.tensor(output[-recent:], device=history.device)
    guesses, mini = [], []
    while len(guesses) < span:
        pos = base + len(guesses)
        remaining = span - len(guesses)
        started = CLOCK()
        hinted = ngram(history, pos, min(mini_width, remaining - 1))
        lookup_ms = (CLOCK() - started) * 1000
        cache_len = cache.get_seq_length()
        begin_verify = CLOCK()
        q = torch.cat((history[cache_len:pos], hinted)).to(draft.device)[None, :]
        pred = forward(draft, q, cache, all_logits=True)[0, -(hinted.numel() + 1) :].tolist()
        candidates = hinted.tolist()
        accepted = next(
            (i for i, (a, b) in enumerate(zip(candidates, pred)) if a != b),
            len(candidates),
        )
        emitted = pred[: accepted + 1]
        guesses.extend(emitted)
        history[pos : pos + len(emitted)] = torch.tensor(emitted, device=history.device)
        cache.crop(pos + len(emitted) - 1)
        mini.append(
            dict(
                proposed=len(candidates),
                accepted=accepted,
                emitted=len(emitted),
                lookup_ms=lookup_ms,
                verify_ms=(CLOCK() - begin_verify) * 1000,
            )
        )
    return torch.tensor([guesses], device=draft.device), mini


@torch.inference_mode()
def generate(
    ids,
    output_len,
    k,
    target,
    draft,
    draft_prefill,
    pool,
    mini_width=0,
    mini_device="cpu",
    serial_verify=False,
):
    begin = CLOCK()
    future = None
    if k and draft_prefill.device != target.device:
        future = pool.submit(prefill, draft_prefill, ids)
    frozen = isinstance(target, FrozenGPU)
    if frozen:
        first = target.start(ids, len(ids) + max(2, output_len))
        tpf = (CLOCK() - begin) * 1000
        output = [first]
    else:
        tcache, first, tpf = prefill(target, ids)
        output = [int(first.item())]
    first_at = CLOCK()
    dpf, kv_ms, kv_bytes, rounds = 0.0, 0.0, 0, []
    dcache = None
    history = None
    if mini_width:
        history = torch.empty(len(ids) + output_len, dtype=torch.long, device=mini_device)
        history[: len(ids)] = torch.tensor(ids, device=mini_device)
    if k and output_len > 1:
        dcache, _, dpf = future.result() if future is not None else prefill(draft_prefill, ids)
        if draft_prefill.device != draft.device:
            transfer_start = CLOCK()
            dcache, kv_bytes = move_cache(dcache, draft)
            kv_ms = (CLOCK() - transfer_start) * 1000
    recent = 1
    while len(output) < output_len:
        span = min(k, output_len - len(output) - 1)
        cached = len(ids) + len(output) - 1 if frozen else tcache.get_seq_length()
        start = CLOCK()
        guesses, mini = [], []
        if span and mini_width:
            proposed, mini = cascade(draft, dcache, output, len(ids), span, history, mini_width, recent)
            sync(draft.device)
        elif span:
            missing = len(ids) + len(output) - dcache.get_seq_length()
            assert 1 <= missing <= 2
            q = torch.tensor([output[-missing:]], device=draft.device)
            for _ in range(span):
                q = forward(draft, q, dcache)
                guesses.append(q)
            proposed = torch.cat(guesses, dim=1)
            sync(draft.device)
        draft_ms = (CLOCK() - start) * 1000 if span else 0.0
        verify_start = CLOCK()
        current = torch.tensor([[output[-1]]], device=target.device)
        if span:
            # On the split layout these candidate IDs physically traverse devices.
            candidates = proposed.to(target.device)
            current = torch.cat((current, candidates), dim=1)
        if frozen:
            method = target.verify if k else target.block
            predictions = method(current[0].tolist(), cached)
        elif serial_verify:
            predictions = []
            for j in range(current.shape[1]):
                pred = int(forward(target, current[:, j : j + 1], tcache).item())
                predictions.append(pred)
                if j < span and pred != int(current[0, j + 1]):
                    break
        else:
            predictions = forward(target, current, tcache, all_logits=True)[0].tolist()
        accepted = 0
        if span:
            candidate_ids = candidates[0].tolist()
            for guess, expected in zip(candidate_ids, predictions):
                if guess != expected:
                    break
                accepted += 1
        verified = predictions[: accepted + 1]
        recent = len(verified)
        output.extend(verified)
        committed_pos = cached + len(verified)
        if not frozen:
            tcache.crop(committed_pos)
        if dcache is not None and dcache.get_seq_length() > committed_pos:
            dcache.crop(committed_pos)
        committed = CLOCK()
        rounds.append(
            dict(
                proposed=span,
                proposed_token_ids=candidate_ids if span else [],
                accepted=accepted,
                emitted=len(verified),
                mini_rounds=mini,
                draft_ms=draft_ms,
                verify_ms=(committed - verify_start) * 1000,
                release_ms=(committed - begin) * 1000,
            )
        )
    end = committed if rounds else first_at
    return dict(
        ttft_ms=(first_at - begin) * 1000,
        tpot_ms=(end - first_at) * 1000 / max(1, output_len - 1),
        target_prefill_ms=tpf,
        draft_prefill_ms=dpf,
        kv_ms=kv_ms,
        kv_bytes=kv_bytes,
        token_ids=output,
        rounds=rounds,
    )


def shapes(name):
    if name in GIMLET:
        return GIMLET[name]
    args = argparse.Namespace(workload=name, trace=None)
    apply_workload(args)
    row = load_workload(args.trace, 1)[0]
    return row["prompt_len"], row["output_len"]


def make_input(name, n, seed, tokenizer):
    if name not in GIMLET:
        return engine.make_prompt(n, seed)
    # A reproducible code-completion context from the versioned project source.
    root = Path(engine.__file__).resolve().parents[1]
    paths = sorted((root / "system").glob("*.py"))
    text = "\n".join(p.read_text() for p in paths[seed % len(paths) :] + paths[: seed % len(paths)])
    encoded = tokenizer.encode(text, add_special_tokens=False)
    ending = tokenizer.encode("\n# Write the next unit test.\ndef test_", add_special_tokens=False)
    return (encoded * ((n // len(encoded)) + 1))[: n - len(ending)] + ending


@torch.inference_mode()
def profile(model, ids, role, widths, repeats):
    n = len(ids)
    if isinstance(model, FrozenGPU):
        # Each sample follows a freshly committed prefix, allowing all width steps.
        for _ in range(repeats):
            begin = CLOCK()
            model.start(ids, model.capacity)
            yield dict(role="target_prefill", width=n, ms=(CLOCK() - begin) * 1000)
        for width in widths:
            if n + width > model.capacity:
                continue
            for _ in range(repeats):
                model.start(ids, model.capacity)
                begin = CLOCK()
                for _ in range(width):
                    model.verify([model.last], model.pos)
                yield dict(role="target_verify", width=width, ms=(CLOCK() - begin) * 1000)
        return
    cache, token, _ = prefill(model, ids)
    for _ in range(repeats):
        _, _, ms = prefill(model, ids)
        yield dict(role=role + "_prefill", width=n, ms=ms)
    for width in widths:
        q = token.expand(1, width).contiguous()
        for i in range(repeats + 1):
            sync(model.device)
            t = CLOCK()
            forward(model, q, cache, all_logits=True)
            sync(model.device)
            ms = (CLOCK() - t) * 1000
            cache.crop(n)
            if i:
                yield dict(
                    role=role + ("_decode" if role == "draft" and width == 1 else "_verify"),
                    width=width,
                    ms=ms,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--target-device", default="cuda:0")
    p.add_argument("--draft-device", default="cuda:0")
    p.add_argument("--draft-prefill-device", help="default is the draft decode device")
    p.add_argument("--workloads", nargs="+", default=["C"], choices=["A", "B", "C", *GIMLET])
    p.add_argument("--widths", nargs="+", type=int, default=[0, 1, 2, 4, 8])
    p.add_argument("--requests", type=int, default=10)
    p.add_argument("--start-rid", type=int, default=0)
    p.add_argument("--max-new", type=int, help="explicit truncated-output diagnostic")
    p.add_argument("--target-verifier", choices=["frozen", "legacy-hf"], default="frozen")
    p.add_argument("--profile-only", action="store_true")
    p.add_argument("--profile-role", choices=["both", "target", "draft"], default="both")
    p.add_argument(
        "--ngram-from",
        type=Path,
        help="profile the lookup against saved target-only output tokens",
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--serial-verify",
        action="store_true",
        help="one target call per token for an exact greedy control",
    )
    p.add_argument(
        "--mini-width",
        type=int,
        default=0,
        help="enable a measured three-token suffix drafter cascade",
    )
    p.add_argument("--mini-device", default="cpu")
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if (
        min(a.requests, a.repeats, a.cpu_threads) < 1
        or min(a.mini_width, a.start_rid) < 0
        or any(k < 0 for k in a.widths)
        or (a.max_new is not None and a.max_new < 2)
    ):
        p.error(
            "check positive request/repeat/thread counts, nonnegative widths and an output cap of at least two"
        )

    def tokhash(path):
        return hashlib.sha256((path / "tokenizer.json").read_bytes()).hexdigest()

    tokenizer_sha = tokhash(a.target)
    if tokhash(a.draft) != tokenizer_sha:
        p.error("tokenizers differ")
    torch.set_num_threads(a.cpu_threads)
    td = torch.device(a.target_device)
    dd = torch.device(a.draft_device)
    pd = torch.device(a.draft_prefill_device or a.draft_device)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(a.target, local_files_only=True)
    if a.ngram_from:
        with a.ngram_from.open() as src, a.output.open("x") as out:
            for line in src:
                row = json.loads(line)
                if row["kind"] != "request" or row["draft_width"] != 0 or row["workload"] not in a.workloads:
                    continue
                ids = row.get("prompt_ids") or make_input(
                    row["workload"],
                    row["isl"],
                    row["seed"],
                    tokenizer,
                )
                output = row["token_ids"]
                history = torch.tensor(ids + output, device=a.mini_device)
                for k in a.widths:
                    costs = []
                    hits = []
                    accepted = []
                    for j in range(len(output) - 1):
                        pos = len(ids) + j + 1
                        t = CLOCK()
                        guesses = ngram(history, pos, k).tolist()
                        costs.append((CLOCK() - t) * 1000)
                        ref = output[j + 1 :]
                        hits.append(len(guesses))
                        accepted.append(
                            next(
                                (n for n, (x, y) in enumerate(zip(guesses, ref)) if x != y),
                                min(len(guesses), len(ref)),
                            )
                        )
                    out.write(
                        json.dumps(
                            dict(
                                kind="profile",
                                role="ngram",
                                device=a.mini_device,
                                workload=row["workload"],
                                rid=row["rid"],
                                isl=row["isl"],
                                osl=row["osl"],
                                width=k,
                                samples_ms=costs,
                                proposals=hits,
                                accepted=accepted,
                            )
                        )
                        + "\n"
                    )
        return
    target = None
    if not a.profile_only or a.profile_role != "draft":
        if a.target_verifier == "frozen":
            capacity = max(isl + min(a.max_new or osl, osl) for isl, osl in map(shapes, a.workloads))
            target = FrozenGPU(a.target, td, capacity)
        else:
            target = model_at(a.target, td)
    draft = (
        model_at(a.draft, dd)
        if (a.profile_only and a.profile_role != "target") or (not a.profile_only and any(a.widths))
        else None
    )
    draft_pf = model_at(a.draft, pd) if draft is not None and pd != dd else draft
    common = dict(
        target_device=str(td),
        draft_device=str(dd),
        draft_prefill_device=str(pd),
        mini_width=a.mini_width,
        mini_device=a.mini_device,
        serial_verify=a.serial_verify or isinstance(target, FrozenGPU),
        target_verifier=target.verifier if isinstance(target, FrozenGPU) else "legacy-hf-sdpa",
        target_model=a.target.name,
        draft_model=a.draft.name,
        tokenizer_sha256=tokenizer_sha,
        target_dtype=str(target.dtype) if target else None,
        draft_dtype=str(draft.dtype) if draft else None,
    )
    with (
        a.output.open("x", buffering=1) as out,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):

        def save(**r):
            out.write(json.dumps({**common, **r}, separators=(",", ":")) + "\n")

        for name in a.workloads:
            isl, osl = shapes(name)
            limit = min(a.max_new or osl, osl)
            prompt = make_input(name, isl, 1234, tokenizer)
            if a.profile_only:
                for model, role, widths in (
                    (target, "target", sorted({k + 1 for k in a.widths})),
                    (draft, "draft", [1, 3, 5, 9]),
                ):
                    if model is None:
                        continue
                    for row in profile(model, prompt, role, widths, a.repeats):
                        save(
                            kind="profile",
                            workload=name,
                            isl=isl,
                            device=str(model.device),
                            **row,
                        )
                continue
            for k in a.widths:
                # The warmup is excluded from all measurements and logs.
                generate(
                    prompt,
                    min(limit, max(3, k + 3)),
                    k,
                    target,
                    draft,
                    draft_pf,
                    pool,
                    a.mini_width,
                    a.mini_device,
                    a.serial_verify,
                )
                for rid in range(a.start_rid, a.start_rid + a.requests):
                    seed = 1234 + rid
                    ids = make_input(name, isl, seed, tokenizer)
                    result = generate(
                        ids,
                        limit,
                        k,
                        target,
                        draft,
                        draft_pf,
                        pool,
                        a.mini_width,
                        a.mini_device,
                        a.serial_verify,
                    )
                    save(
                        kind="request",
                        workload=name,
                        rid=rid,
                        seed=seed,
                        isl=isl,
                        osl=limit,
                        canonical_osl=osl,
                        draft_width=k,
                        prompt_ids=ids,
                        **result,
                    )
                print(f"{name}: width {k}, {a.requests} requests", flush=True)


if __name__ == "__main__":
    main()
