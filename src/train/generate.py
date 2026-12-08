"""Generate the model's output for every pair of a split file, one JSON line per pair.

    .venv-vllm/bin/python -m src.train.generate <model_dir> <split.jsonl> <out.jsonl> [--variants clean,messy]
        [--max-tokens 512] [--tp 1] [--limit N] [--backend vllm|hf|...]
        [--shard k/n] [--no-prefix-caching (vllm)] [--sorted-batches (hf)]

The prompt is src/train/data.task_prompt, the same text the model was trained on. Greedy decoding. The output records carry the pair id, the variant rendered and
the raw text, and src/train/evaluate.py scores them; nothing here parses or repairs the output.
vLLM runs in its own environment (.venv-vllm) because it pins its own torch; --backend hf is the
slow fallback inside the training environment, and --backend prefixlm is the E2 path (bidirectional
prefill with the prefix-LM mask, then ordinary cached decoding), also inside the training environment;
--backend encdec is the E3 path (encoder once, cached decoding with cross-attention); --backend hf_encdec
is a native Hugging Face encoder-decoder (T5Gemma 2) through the library's own generate (hf_encdec_hybrid: the E6
native hybrid, whose decoder is also fed the prompt); --backend hybrid,
stitched, soft and merged are the E6 decoder-only + encoder, E4-mix-and-match, E5-soft-tokens and E5-merged-attention models
(src/train/hybrid.py, stitched.py, soft.py, merged.py). An hf_encdec export trained with model.pool_lines (E4-pooled) is
recognised from its train_config.json and generates from the pooled memory.

--shard k/n splits one generation over n processes, one per GPU (CUDA_VISIBLE_DEVICES): each plans the same length-sorted
batches over the whole split and decodes every n-th from its k-th (mine), writing <out>.shard<k>of<n>; merge_shards(<out>)
then appends them to <out>. Each batch holds the rows it would hold unsharded, so sharding changes the wall-clock time,
not what a batch decodes. The exceptions are --backend vllm and the hf backend without --sorted-batches, which give each
shard every n-th pair instead. A resume skips every row already in <out> or in any shard file.
"""

import argparse
import json
import os
import time
from pathlib import Path

from src.train.data import SEP, fit_prompt, record_prompt


def encoder_pad_len(n: int) -> int:
    """The padded length for a batch of encoder inputs whose longest row has n tokens: the next multiple of 32 strictly
    above n, so every row is padded and a padding mask is always present. Measured 2026-09-28 on the base T5Gemma 2
    270m-270m (torch 2.8, transformers 5.17, RTX 5090): under SDPA in eval mode, an unpadded input whose length is 1 mod 32
    decodes differently from the same prompt under eager attention on 16 of 16 rows, and the longest (unpadded) row of a
    batch is affected too; padded this way, 3 of 16 and 2 of 16 differ, the same as eager's own batch-to-batch jitter. The
    training forward (grad enabled) does not show the effect. The archived native-run outputs had 10 to 13% unparseable
    outputs on such rows against 1 to 2% elsewhere. The raw kernel is not at fault for plain shapes (bf16 against an fp32
    reference at 0.002 for every length), and forcing the MATH backend on the model makes the effect vanish (4 of 16 differ,
    eager's own jitter) while disabling cuDNN does not: a fused SDPA kernel goes wrong on this model's eval-mode call shapes
    (head dim 256, grouped queries, sliding-window masks) at these lengths. Padding keeps the fast path and avoids them."""
    return ((n + 32) // 32) * 32


def tokenise_prompts(tok, pairs: list, chunk: int = 1000) -> list:
    """Each pair's prompt as int32 token ids, with the tokenizer's default special tokens (as training). Tokenised in
    chunks and stored compactly: one call over a whole benchmark holds every id as a Python int at once, about 150 bytes
    a token, which on labelled data v2 (52,800 prompts, about 454M tokens) is more memory than the machine has."""
    import numpy as np

    out = []
    for i in range(0, len(pairs), chunk):
        out.extend(np.asarray(ids, dtype=np.int32) for ids in tok([p for _, _, p in pairs[i:i + chunk]])["input_ids"])
    return out


def sorted_batches(lengths: list[int], batch: int, budget: int) -> list[list[int]]:
    """Indices into `lengths`, sorted by length (shortest first) and cut into batches of at most `batch` prompts whose
    longest prompt times the batch size stays within `budget` tokens (one prompt per batch at least): the batching of
    generate_hf_encdec, for the hf backend's --sorted-batches."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, bi = [], 0
    while bi < len(order):
        longest = lengths[order[min(bi + batch, len(order)) - 1]]
        bs = max(1, min(batch, budget // max(longest, 1)))
        out.append(order[bi:bi + bs])
        bi += bs
    return out


def mine(idx: list[int], n_batches: int, pairs: list, skip: frozenset, shard: tuple[int, int]) -> list[int]:
    """The rows of batch number `n_batches` (1-based) that this process generates. Every shard plans the same
    length-sorted batches over the whole split and takes every n-th batch from its k-th, so a sharded run decodes exactly
    the batches an unsharded run does and no pair belongs to two shards; rows already written (`skip`) are dropped, so a
    batch resumed part-way is smaller than first planned."""
    k, n = shard
    if (n_batches - 1) % n != k:
        return []
    return [i for i in idx if (pairs[i][0], pairs[i][1]) not in skip]


def shard_path(out: Path, shard: tuple[int, int]) -> Path:
    """Where a shard writes: the output file itself unsharded, else a sibling `<out>.shard<k>of<n>`."""
    k, n = shard
    return out if n == 1 else out.with_name(f"{out.name}.shard{k}of{n}")


def shard_files(out: Path) -> list[Path]:
    return sorted(out.parent.glob(f"{out.name}.shard*of*"))


def read_keys(path: Path, partial_tail_ok: bool) -> set[tuple[str, str]]:
    """The (id, variant) keys written to an output file. A partial last line (a writer killed mid-line, or another shard
    still writing) is ignored where `partial_tail_ok`, else an error; a bad line anywhere else is always an error."""
    if not path.exists():
        return set()
    lines = path.read_bytes().split(b"\n")
    keys = set()
    for j, line in enumerate(lines):
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if partial_tail_ok and j == len(lines) - 1:
                continue
            raise SystemExit(f"{path}: line {j + 1} is not JSON")
        keys.add((r["id"], r["variant"]))
    return keys


def drop_partial_tail(path: Path) -> None:
    """Truncate a partial last line (no trailing newline and not JSON), so appending does not glue rows together."""
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    head, _, last = data.rpartition(b"\n")
    try:
        json.loads(last)
        path.write_bytes(data + b"\n")
    except json.JSONDecodeError:
        path.write_bytes(head + b"\n" if head else b"")
        print(f"{path}: dropped a partial last line", flush=True)


def merge_shards(out: Path) -> None:
    """Append every shard file's rows to `out` (rows already in `out` are not appended again, so a merge interrupted after
    appending and before deleting can be rerun), make it durable, then delete the shard files."""
    files = shard_files(out)
    for p in files:  # a leftover of a run with another n may end mid-line: its writer was killed, and its row is not lost
        drop_partial_tail(p)  # (that pair is in no file, so `complete` fails and the next generation makes it)
    have = read_keys(out, partial_tail_ok=False)
    n_new = 0
    with out.open("a") as f:
        for p in files:
            for line in p.read_text().splitlines():
                if not line:
                    continue
                r = json.loads(line)
                if (r["id"], r["variant"]) not in have:
                    have.add((r["id"], r["variant"]))
                    f.write(line + "\n")
                    n_new += 1
        f.flush()
        os.fsync(f.fileno())
    for p in files:
        p.unlink()
    print(f"merged {n_new} rows from {len(files)} shard files into {out} ({len(have)} rows)", flush=True)


def load_pairs(split: Path, variants: list[str], limit: int | None, truncate_to: int | None = None,
               tokenizer=None) -> list[tuple[str, str, str]]:
    """(id, variant, prompt) for every pair. `truncate_to` cuts a document from the tail so the prompt fits that many
    tokens (data.fit_prompt), the policy the transfer runs trained under; the compliance benchmarks never truncate."""
    out = []
    n_cut = 0
    sep_len = len(tokenizer(SEP, add_special_tokens=False)["input_ids"]) if truncate_to else 0
    for line in split.open():
        r = json.loads(line)
        have = {v["kind"] for v in r["transcript"]["variants"]}
        for v in variants:
            v = r["generation_info"]["labelled_variant"] if v == "labelled" else v
            if v in have:
                if truncate_to:
                    prompt, kept = fit_prompt(r, v, tokenizer, truncate_to - sep_len)
                    n_cut += kept < len(next(x["lines"] for x in r["transcript"]["variants"] if x["kind"] == v))
                else:
                    prompt = record_prompt(r, v)
                out.append((r["id"], v, prompt + SEP))
        if limit and len(out) >= limit:
            break
    if truncate_to:
        print(f"{n_cut} of {len(out)} prompts truncated to {truncate_to} tokens", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("split", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--variants", default="clean,messy")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", choices=["vllm", "hf", "prefixlm", "encdec", "hf_encdec", "hf_encdec_hybrid", "hybrid", "stitched", "soft", "merged"], default="vllm")
    ap.add_argument("--batch", type=int, default=16,
                    help="sequences per batch: prefixlm and the encoder-decoder backends, and hf with --sorted-batches")
    ap.add_argument("--batch-tokens", type=int, default=160_000,
                    help="stitched / soft / merged backends, and hf with --sorted-batches: prompt-token budget per batch "
                         "(160k suits a 1B encoder; a 4B encoder needs about 40k)")
    ap.add_argument("--truncate-to", type=int, default=None,
                    help="cut documents from the tail so every prompt fits this many tokens (the transfer runs' training policy); "
                         "the model directory's tokenizer counts them")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="vllm backend: no CUDA graphs (a model whose RoPE cache grows on demand, e.g. Hunyuan's dynamic NTK, cannot be captured)")
    ap.add_argument("--shard", default="0/1",
                    help="k/n: generate only the k-th of every n length-sorted batches (vllm and hf: every n-th pair), into "
                         "<out>.shard<k>of<n>; run one process per GPU, then merge_shards(<out>)")
    # opt-in, for timing a decoder-only model like for like against the encoder-decoder backends; off by default
    ap.add_argument("--no-prefix-caching", action="store_true",
                    help="vllm backend: switch off prefix caching (by default a transcript shared by many questions is prefilled once)")
    ap.add_argument("--sorted-batches", action="store_true",
                    help="hf backend: length-sorted batches of up to --batch prompts under the --batch-tokens prompt-token budget, "
                         "as generate_hf_encdec batches, instead of fixed batches of 4 in file order")
    args = ap.parse_args()
    if args.no_prefix_caching and args.backend != "vllm":
        raise SystemExit("--no-prefix-caching is a vllm backend option")
    if args.sorted_batches and args.backend != "hf":
        raise SystemExit("--sorted-batches is an hf backend option")
    k_, n_ = (int(x) for x in args.shard.split("/"))
    if not (n_ >= 1 and 0 <= k_ < n_):
        raise SystemExit(f"--shard {args.shard}: want k/n with 0 <= k < n")
    shard = (k_, n_)
    own = shard_path(args.out, shard)
    tok = None
    if args.truncate_to:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir)
    pairs = load_pairs(args.split, args.variants.split(","), args.limit, args.truncate_to, tok)
    # a resumed output file must have been started under the same generation settings, or the rows would not be comparable
    settings = {"model_dir": args.model_dir, "split": str(args.split), "variants": args.variants, "max_tokens": args.max_tokens,
                "truncate_to": args.truncate_to, "backend": args.backend}
    for flag in ("no_prefix_caching", "sorted_batches"):  # recorded only when set, so earlier runs' settings still match
        if getattr(args, flag):
            settings[flag] = True
    if args.sorted_batches:  # the plan depends on these, so a resume must use the same
        settings.update(batch=args.batch, batch_tokens=args.batch_tokens)
    meta = args.out.with_suffix(args.out.suffix + ".settings.json")
    if meta.exists():
        earlier = json.loads(meta.read_text())
        if earlier != settings:
            raise SystemExit(f"{args.out} was started with other settings {earlier}; now {settings}. Remove it to regenerate.")
    # done: rows in the output file and in every shard file (this shard's own first repaired; another shard's may be
    # mid-line, and its rows are never this shard's anyway unless it is a leftover of a run with another n)
    drop_partial_tail(own)
    done = read_keys(args.out, partial_tail_ok=False) if own != args.out else set()
    done |= read_keys(own, partial_tail_ok=False)
    for p in shard_files(args.out):
        if p != own:
            done |= read_keys(p, partial_tail_ok=True)
    skip = frozenset(done)
    n_left = sum((p[0], p[1]) not in skip for p in pairs)
    print(f"{n_left} prompts left over all shards ({len(done)} already written); this is shard {k_} of {n_}", flush=True)
    if not n_left:
        return
    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not meta.exists():  # written once, atomically: a second shard may read it at any moment
        tmp = meta.with_name(f"{meta.name}.tmp{k_}")
        tmp.write_text(json.dumps(settings))
        os.replace(tmp, meta)
    if args.backend == "vllm" or (args.backend == "hf" and not args.sorted_batches):  # no batch plan of our own: every n-th pair
        pairs = [p for j, p in enumerate(pairs) if j % n_ == k_ and (p[0], p[1]) not in skip]
        if not pairs:
            return
    kw = {"skip": skip, "shard": shard}
    if args.backend == "vllm":
        # FlashInfer's sampler fails its device-capability check on sm_120 (RTX 5090); vLLM's own sampler is fine
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
        llm = LLM(model=args.model_dir, dtype="bfloat16", max_model_len=args.max_model_len,
                  tensor_parallel_size=args.tp, gpu_memory_utilization=0.9, enable_prefix_caching=not args.no_prefix_caching,
                  enforce_eager=args.enforce_eager)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        with own.open("a") as f:
            for i in range(0, len(pairs), 2048):
                chunk = pairs[i:i + 2048]
                outs = llm.generate([p for _, _, p in chunk], sp)
                for (id_, v, _), o in zip(chunk, outs):
                    f.write(json.dumps({"id": id_, "variant": v, "text": o.outputs[0].text,
                                        "prompt_tokens": len(o.prompt_token_ids), "output_tokens": len(o.outputs[0].token_ids)}) + "\n")
                f.flush()
                print(f"[{i + len(chunk)}/{len(pairs)}] {time.time() - t0:.0f}s", flush=True)
    elif args.backend == "prefixlm":
        with own.open("a") as f:
            generate_prefix_lm(args.model_dir, pairs, f, args.max_tokens, args.batch, **kw)
    elif args.backend == "encdec":
        with own.open("a") as f:
            generate_encdec(args.model_dir, pairs, f, args.max_tokens, args.batch, **kw)
    elif args.backend == "hf_encdec":
        with own.open("a") as f:
            generate_hf_encdec(args.model_dir, pairs, f, args.max_tokens, args.batch, **kw)
    elif args.backend == "hf_encdec_hybrid":
        with own.open("a") as f:
            generate_hf_encdec_hybrid(args.model_dir, pairs, f, args.max_tokens, args.batch, **kw)
    elif args.backend == "hybrid":
        with own.open("a") as f:
            generate_hybrid(args.model_dir, pairs, f, args.max_tokens, args.batch, **kw)
    elif args.backend == "stitched":
        with own.open("a") as f:
            generate_stitched(args.model_dir, pairs, f, args.max_tokens, args.batch, args.batch_tokens, **kw)
    elif args.backend == "soft":
        with own.open("a") as f:
            generate_soft(args.model_dir, pairs, f, args.max_tokens, args.batch, args.batch_tokens, **kw)
    elif args.backend == "merged":
        with own.open("a") as f:
            generate_merged(args.model_dir, pairs, f, args.max_tokens, args.batch, args.batch_tokens, **kw)
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16).cuda().eval()  # type: ignore[call-arg]
        if args.sorted_batches:
            # as generate_hf_encdec: one tokenisation, one length-sorted plan over the whole split, every n-th batch per
            # shard (mine), and every row padded (encoder_pad_len), so no row of a batch runs unpadded under SDPA (BUG-2)
            ids_all = tokenise_prompts(tok, pairs)
            plan = sorted_batches([len(x) for x in ids_all], args.batch, args.batch_tokens)
        else:
            plan = [list(range(i, min(i + 4, len(pairs)))) for i in range(0, len(pairs), 4)]
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        with own.open("a") as f:
            for n_done, idx in enumerate(plan):
                if args.sorted_batches:
                    idx = mine(idx, n_done + 1, pairs, skip, shard)
                    if not idx:
                        continue
                chunk = [pairs[i] for i in idx]
                if args.sorted_batches:
                    n = encoder_pad_len(max(len(ids_all[i]) for i in idx))
                    ids_t = torch.full((len(idx), n), pad_id, dtype=torch.long)
                    mask_t = torch.zeros((len(idx), n), dtype=torch.long)
                    for r_, i in enumerate(idx):  # left padding, as the tokenizer's own
                        ids_t[r_, n - len(ids_all[i]):] = torch.from_numpy(ids_all[i].astype("int64"))
                        mask_t[r_, n - len(ids_all[i]):] = 1
                    enc = {"input_ids": ids_t.cuda(), "attention_mask": mask_t.cuda()}
                else:
                    enc = tok([p for _, _, p in chunk], return_tensors="pt", padding=True).to("cuda")  # as training: default special tokens (Gemma's <bos>)
                with torch.no_grad():
                    gen = model.generate(  # type: ignore[call-arg,operator]
                        **enc, max_new_tokens=args.max_tokens, do_sample=False)
                for r_, ((id_, v, _), row) in enumerate(zip(chunk, gen[:, enc["input_ids"].shape[1]:])):
                    f.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(row, skip_special_tokens=True),
                                        "prompt_tokens": int(enc["attention_mask"][r_].sum()), "output_tokens": int((row != tok.pad_token_id).sum())}) + "\n")
                f.flush()
                if args.sorted_batches and n_done // shard[1] % 50 == 0:
                    print(f"[{n_done + 1}/{len(plan)} batches] {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {own}")



def generate_prefix_lm(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 16,
                       causal: bool = False, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for a prefix-LM model (E2): vLLM cannot express the mask, so this is a plain HF
    loop. Prompts are left-padded and sorted by length; the prefill uses the prefix-LM mask (every
    prompt token sees every prompt token), then each generated token attends causally to everything
    before it through the KV cache, which is ordinary decoding with a 2D padding mask. causal=True
    replaces the prefill mask with a causal one, which must reproduce a causal model's outputs (a check
    of the loop, not a mode anyone evaluates with)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from src.train.masks import (
        FLEX_KERNEL_OPTIONS,
        left_padded_block_mask,
        left_padded_prompt_mask,
    )

    tok = AutoTokenizer.from_pretrained(model_dir)
    # prefill runs on FlexAttention (block-sparse: a dense 4D mask through SDPA materialises the full
    # score matrix at 15k tokens); decode switches to SDPA with the ordinary 2D padding mask
    model = AutoModelForCausalLM.from_pretrained(  # type: ignore[call-arg]
        model_dir, dtype=torch.bfloat16, attn_implementation="flex_attention").cuda().eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    enc_all = tokenise_prompts(tok, pairs)  # as training: default special tokens
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        # batch size capped by the KV cache (tokens), set by the longest prompt in the batch; prompts are
        # length-sorted so the cap is tight
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, 80_000 // longest))  # SDPA decode expands the KV heads, so the cache costs double
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        attn = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):  # left padding
            ids[r, n - len(s):] = torch.tensor(s)
            attn[r, n - len(s):] = 1
        ids, attn = ids.cuda(), attn.cuda()
        if causal:  # loop check only: dense causal mask through SDPA on short prompts
            model.set_attn_implementation("sdpa")
            mask = left_padded_prompt_mask(attn, causal=True)
            extra: dict = {}
        else:
            model.set_attn_implementation("flex_attention")
            mask = left_padded_block_mask(attn)
            extra = {"kernel_options": FLEX_KERNEL_OPTIONS}
        pos = (attn.cumsum(1) - 1).clamp(min=0)
        cache = DynamicCache()
        with torch.no_grad():
            out_ = model(input_ids=ids, attention_mask={"full_attention": mask}, position_ids=pos, past_key_values=cache,
                         use_cache=True, logits_to_keep=1, **extra)
            model.set_attn_implementation("sdpa")
            next_tok = out_.logits[:, -1].argmax(-1)
            gen = [next_tok]
            done = next_tok == eos
            attn2 = attn
            for _ in range(max_tokens - 1):
                if bool(done.all()):
                    break
                attn2 = torch.cat([attn2, torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")], 1)
                pos = pos[:, -1:] + 1
                out_ = model(input_ids=next_tok[:, None], attention_mask=attn2, position_ids=pos, past_key_values=cache, use_cache=True)
                next_tok = out_.logits[:, -1].argmax(-1)
                next_tok = torch.where(done, torch.full_like(next_tok, pad), next_tok)
                gen.append(next_tok)
                done = done | (next_tok == eos)
        gen_t = torch.stack(gen, 1).tolist()
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen_t[r]  # a capped output has no EOS and is counted as it stands
            for t in gen_t[r]:
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            out.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                                  "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)



def generate_encdec(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 32, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for the encoder-decoder (E3): encoder once per prompt (right-padded batch, key mask),
    then cached causal decoding over the output with cross-attention to the fixed encoder states. Prompts
    are length-sorted; the batch is capped by encoder tokens."""
    import torch
    from transformers import DynamicCache

    from src.train.encdec import EncDec, load_tokenizer

    tok = load_tokenizer(model_dir)
    model = EncDec.load(model_dir, gradient_checkpointing=False).cuda().eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    enc_all = tokenise_prompts(tok, pairs)  # as training: default special tokens
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, 160_000 // longest))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
            mask[r, :len(s)] = 1
        ids, mask = ids.cuda(), mask.cuda()
        with torch.no_grad():
            enc = model.encode(ids, mask)
            cache = DynamicCache()
            cur = torch.full((len(seqs), 1), eos, dtype=torch.long, device="cuda")  # decoder start token
            done = torch.zeros(len(seqs), dtype=torch.bool, device="cuda")
            gen = []
            for _ in range(max_tokens):
                h = model.decode(cur, None, enc, mask, past=cache)
                nxt = model.lm_head(h[:, -1]).argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                gen.append(nxt)
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
                cur = nxt[:, None]
        gen_t = torch.stack(gen, 1).tolist()
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen_t[r]  # a capped output has no EOS and is counted as it stands
            for t in gen_t[r]:
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            out.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                                  "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)


def generate_hf_encdec(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 16, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for a native Hugging Face encoder-decoder (T5Gemma 2) through the library's generate.
    Prompts open with the tokenizer's own start token, as in training; length-sorted, batched under an
    encoder-token cap; the decoder starts from <bos>. A checkpoint trained with model.pool_lines (E4-pooled, read from
    its train_config.json) runs the encoder over the full prompt, pools each transcript line (src/train/pooled.py, the
    marks from data.prompt_pool_marks as in training) and generates from that memory."""
    import numpy as np
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from src.train.data import prompt_pool_marks
    from src.train.pooled import pooled_memory

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    start = tok.bos_token_id if tok.bos_token_id is not None else eos
    tc = Path(model_dir) / "train_config.json"
    pooled = tc.exists() and bool(json.loads(tc.read_text())["model"].get("pool_lines"))
    if pooled:
        enc_all, marks = [], []
        for i in range(0, len(pairs), 1000):  # chunked, int32 / int8 storage, as tokenise_prompts
            ids_, mk_ = prompt_pool_marks(tok, [p for _, _, p in pairs[i:i + 1000]])
            enc_all.extend(np.asarray(x, dtype=np.int32) for x in ids_)
            marks.extend(mk_)
        print(f"pool_lines: the decoder reads one memory position per transcript line ({model_dir})", flush=True)
    else:
        enc_all = tokenise_prompts(tok, pairs)
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, 160_000 // longest))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
            mask[r, :len(s)] = 1
        mem_len = [0] * len(seqs)
        with torch.no_grad():
            if pooled:
                cont = torch.zeros((len(seqs), n), dtype=torch.long)
                for r, i in enumerate(idx):
                    cont[r, :len(marks[i])] = torch.from_numpy(marks[i].astype(np.int64))
                enc_out, mem_mask = pooled_memory(model, ids.cuda(), mask.cuda(), cont.cuda())
                mem_len = mem_mask.sum(1).tolist()
                gen = model.generate(encoder_outputs=enc_out, attention_mask=mem_mask, max_new_tokens=max_tokens,  # type: ignore[operator]
                                     do_sample=False, num_beams=1, decoder_start_token_id=start, eos_token_id=eos, pad_token_id=pad)
            else:
                gen = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=max_tokens,  # type: ignore[operator]
                                     do_sample=False, num_beams=1, decoder_start_token_id=start, eos_token_id=eos, pad_token_id=pad)
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen[r, 1:].tolist()
            for t in gen[r, 1:].tolist():  # the row opens with the decoder start token
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            row = {"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                   "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}
            if pooled:
                row["memory_tokens"] = int(mem_len[r])  # what the decoder read: the measured compression
            out.write(json.dumps(row) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)


def generate_hf_encdec_hybrid(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 16, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for the E6 native hybrid: the encoder reads the prompt; the decoder is prefilled with start token +
    prompt (left-padded within a length-sorted batch, so padding is a few tokens; explicit position ids start
    at 0 on the first real token) with cross-attention to the encoder states, then decodes the label."""
    import torch
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DynamicCache,
        EncoderDecoderCache,
    )

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    dec_cfg = model.config.get_text_config(decoder=True)
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    start = tok.bos_token_id if tok.bos_token_id is not None else eos
    enc_all = tokenise_prompts(tok, pairs)
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, 80_000 // (longest + 1)))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        enc_ids = torch.full((len(seqs), n), pad, dtype=torch.long); enc_mask = torch.zeros((len(seqs), n), dtype=torch.long)
        m = encoder_pad_len(n)  # decoder prefix: start token + prompt, left-padded; a multiple of 32 for the same reason as n
        dec_ids = torch.full((len(seqs), m), pad, dtype=torch.long); dec_mask = torch.zeros((len(seqs), m), dtype=torch.long)
        pos = torch.zeros((len(seqs), m), dtype=torch.long)
        for r, s in enumerate(seqs):
            enc_ids[r, :len(s)] = torch.tensor(s); enc_mask[r, :len(s)] = 1
            k = m - (len(s) + 1)
            dec_ids[r, k] = start; dec_ids[r, k + 1:] = torch.tensor(s); dec_mask[r, k:] = 1
            pos[r, k:] = torch.arange(len(s) + 1)
        enc_ids, enc_mask, dec_ids, dec_mask, pos = (x.cuda() for x in (enc_ids, enc_mask, dec_ids, dec_mask, pos))
        with torch.no_grad():
            enc = model.model.encoder(input_ids=enc_ids, attention_mask=enc_mask, return_dict=True).last_hidden_state
            cache = EncoderDecoderCache(DynamicCache(config=dec_cfg), DynamicCache())
            h = model.model.decoder(input_ids=dec_ids, attention_mask=dec_mask, position_ids=pos, past_key_values=cache,
                                    encoder_hidden_states=enc, encoder_attention_mask=enc_mask, use_cache=True, return_dict=True).last_hidden_state
            nxt = model.lm_head(h[:, -1]).argmax(-1)
            done = torch.zeros(len(seqs), dtype=torch.bool, device="cuda")
            gen = []
            next_pos = pos[:, -1] + 1
            for _ in range(max_tokens):
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                gen.append(nxt)
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
                dec_mask = torch.cat([dec_mask, torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")], 1)
                h = model.model.decoder(input_ids=nxt[:, None], attention_mask=dec_mask, position_ids=next_pos[:, None], past_key_values=cache,
                                        encoder_hidden_states=enc, encoder_attention_mask=enc_mask, use_cache=True, return_dict=True).last_hidden_state
                nxt = model.lm_head(h[:, -1]).argmax(-1)
                next_pos = next_pos + 1
        gen_t = torch.stack(gen, 1).tolist()
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen_t[r]  # a capped output has no EOS and is counted as it stands
            for t in gen_t[r]:
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            out.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                                  "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)


def generate_hybrid(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 16, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for the E6 decoder-only + encoder arm (src/train/hybrid.py): the encoder reads the prompt once and its keys and values
    are cached per layer; the decoder is prefilled with the prompt (its own start token in front, as the prompt
    is tokenised; left-padded within a length-sorted batch; explicit position ids from 0 on the first real
    token) and decodes the label with a growing cache, reading the encoder through cross-attention."""
    import torch
    from transformers import AutoTokenizer, DynamicCache

    from src.train.hybrid import Hybrid, flash_varlen_available

    tok = AutoTokenizer.from_pretrained(model_dir)
    attn = "flash_attention_2" if flash_varlen_available(torch.zeros(1, device="cuda", dtype=torch.bfloat16)) else "sdpa"
    model = Hybrid.load(model_dir, attn=attn, gradient_checkpointing=False).cuda().eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    enc_all = tokenise_prompts(tok, pairs)  # opens with the tokenizer's start token, as in training
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, 40_000 // (longest + 1)))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        enc_ids = torch.full((len(seqs), n), pad, dtype=torch.long); enc_mask = torch.zeros((len(seqs), n), dtype=torch.long)
        dec_ids = torch.full((len(seqs), n), pad, dtype=torch.long); dec_mask = torch.zeros((len(seqs), n), dtype=torch.long)
        pos = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):
            enc_ids[r, :len(s)] = torch.tensor(s); enc_mask[r, :len(s)] = 1
            k = n - len(s)
            dec_ids[r, k:] = torch.tensor(s); dec_mask[r, k:] = 1
            pos[r, k:] = torch.arange(len(s))
        enc_ids, enc_mask, dec_ids, dec_mask, pos = (x.cuda() for x in (enc_ids, enc_mask, dec_ids, dec_mask, pos))
        with torch.no_grad():
            enc = model.encode(enc_ids, enc_mask)
            # prefill: the prompt's queries over the encoder's keys through the varlen kernel (SDPA with a key mask
            # materialises the 16k × 16k matrix per layer, 2 GiB, which is where the first run died); decoding
            # steps: one query per step over cached keys and values, cheap under SDPA
            model.set_context(enc, enc_mask, cache_kv=False, dec_mask=dec_mask)
            cache = DynamicCache(config=model.config)
            h = model.decode(dec_ids, dec_mask, pos, cache)
            model.set_context(enc, enc_mask, cache_kv=True)
            nxt = model.lm_head(h[:, -1]).argmax(-1)
            done = torch.zeros(len(seqs), dtype=torch.bool, device="cuda")
            gen = []
            next_pos = pos[:, -1] + 1
            for _ in range(max_tokens):
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                gen.append(nxt)
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
                dec_mask = torch.cat([dec_mask, torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")], 1)
                h = model.decode(nxt[:, None], dec_mask, next_pos[:, None], cache)
                nxt = model.lm_head(h[:, -1]).argmax(-1)
                next_pos = next_pos + 1
            model.set_context(None, None)
        gen_t = torch.stack(gen, 1).tolist()
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen_t[r]  # a capped output has no EOS and is counted as it stands
            for t in gen_t[r]:
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            out.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                                  "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)


def generate_soft(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 16,
                  batch_tokens: int = 160_000, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for E5-soft-tokens (src/train/soft.py): the encoder reads the prompt once and its stitched states become the
    decoder's input at the prompt positions (left-padded within a length-sorted batch, explicit position ids from 0 on
    the first real position); the decoder prefills over them with a growing cache and decodes the answer through its
    ordinary embeddings."""
    import torch
    from transformers import AutoTokenizer, DynamicCache

    from src.train.hybrid import flash_varlen_available
    from src.train.soft import SoftStitched

    tok = AutoTokenizer.from_pretrained(model_dir)
    attn = "flash_attention_2" if flash_varlen_available(torch.zeros(1, device="cuda", dtype=torch.bfloat16)) else "sdpa"
    model = SoftStitched.load(model_dir, attn=attn, gradient_checkpointing=False).cuda().eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    enc_all = tokenise_prompts(tok, pairs)  # opens with the tokenizer's start token, as in training
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, batch_tokens // (longest + 1)))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        enc_ids = torch.full((len(seqs), n), pad, dtype=torch.long); enc_mask = torch.zeros((len(seqs), n), dtype=torch.long)
        dec_ids = torch.full((len(seqs), n), pad, dtype=torch.long); dec_mask = torch.zeros((len(seqs), n), dtype=torch.long)
        pos = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):
            enc_ids[r, :len(s)] = torch.tensor(s); enc_mask[r, :len(s)] = 1
            k = n - len(s)
            dec_ids[r, k:] = torch.tensor(s); dec_mask[r, k:] = 1
            pos[r, k:] = torch.arange(len(s))
        enc_ids, enc_mask, dec_ids, dec_mask, pos = (x.cuda() for x in (enc_ids, enc_mask, dec_ids, dec_mask, pos))
        with torch.no_grad():
            enc = model.encode(enc_ids, enc_mask)
            emb = model.embed(dec_ids)
            for r, s in enumerate(seqs):  # the stitched states sit where the row's prompt sits (left-padded)
                emb[r, n - len(s):] = enc[r, :len(s)].to(emb.dtype)
            cache = DynamicCache(config=model.config)
            h = model.decode(emb, dec_mask, pos, cache)
            nxt = model.lm_head(h[:, -1]).argmax(-1)
            done = torch.zeros(len(seqs), dtype=torch.bool, device="cuda")
            gen = []
            next_pos = pos[:, -1] + 1
            for _ in range(max_tokens):
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                gen.append(nxt)
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
                dec_mask = torch.cat([dec_mask, torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")], 1)
                h = model.decode(model.embed(nxt[:, None]), dec_mask, next_pos[:, None], cache)
                nxt = model.lm_head(h[:, -1]).argmax(-1)
                next_pos = next_pos + 1
        gen_t = torch.stack(gen, 1).tolist()
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen_t[r]  # a capped output has no EOS and is counted as it stands
            for t in gen_t[r]:
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            out.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                                  "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)


def generate_stitched(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 16,
                      batch_tokens: int = 160_000, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for E4-mix-and-match (src/train/stitched.py): encoder pass through the stitch once per batch,
    then the T5Gemma 2 decoder from its start token with a growing cache, reading the stitched states."""
    import torch
    from transformers import AutoTokenizer, DynamicCache, EncoderDecoderCache

    from src.train.stitched import Stitched

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Stitched.load(model_dir, attn="sdpa", gradient_checkpointing=False).cuda().eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    start = tok.bos_token_id if tok.bos_token_id is not None else eos
    enc_all = tokenise_prompts(tok, pairs)
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, batch_tokens // longest))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        enc_ids = torch.full((len(seqs), n), pad, dtype=torch.long); enc_mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):
            enc_ids[r, :len(s)] = torch.tensor(s); enc_mask[r, :len(s)] = 1
        enc_ids, enc_mask = enc_ids.cuda(), enc_mask.cuda()
        with torch.no_grad():
            enc = model.encode(enc_ids, enc_mask)
            cache = EncoderDecoderCache(DynamicCache(config=model.config), DynamicCache())
            dec_mask = torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")
            nxt = torch.full((len(seqs),), start, dtype=torch.long, device="cuda")
            pos = torch.zeros((len(seqs), 1), dtype=torch.long, device="cuda")
            done = torch.zeros(len(seqs), dtype=torch.bool, device="cuda")
            gen = []
            for step in range(max_tokens + 1):
                h = model.decode(nxt[:, None], dec_mask, enc, enc_mask, pos, cache)
                nxt = model.lm_head(h[:, -1]).argmax(-1)
                if step == max_tokens:
                    break
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                gen.append(nxt)
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
                dec_mask = torch.cat([dec_mask, torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")], 1)
                pos = pos + 1
        gen_t = torch.stack(gen, 1).tolist()
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen_t[r]  # a capped output has no EOS and is counted as it stands
            for t in gen_t[r]:
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            out.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                                  "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)


def generate_merged(model_dir: str, pairs: list[tuple[str, str, str]], out, max_tokens: int, batch: int = 16,
                    batch_tokens: int = 160_000, *, skip: frozenset = frozenset(), shard: tuple[int, int] = (0, 1)) -> None:
    """Greedy decoding for E5-merged-attention (src/train/merged.py): one encoder pass and the stitch per batch, then the Gemma 3 decoder from <bos> with a growing, untrimmed cache, every layer attending to its stitched
    encoder states (projected once per batch) and to the answer so far."""
    import torch
    from transformers import AutoTokenizer, DynamicCache

    from src.train.merged import MergedAttention

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = MergedAttention.load(model_dir, attn="sdpa", gradient_checkpointing=False).cuda().eval()
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    start = tok.bos_token_id if tok.bos_token_id is not None else eos
    enc_all = tokenise_prompts(tok, pairs)
    order = sorted(range(len(pairs)), key=lambda i: len(enc_all[i]))
    t0 = time.time()
    bi = 0
    n_batches = 0
    while bi < len(order):
        longest = len(enc_all[order[min(bi + batch, len(order)) - 1]])
        bs = max(1, min(batch, batch_tokens // longest))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        seqs = [enc_all[i] for i in idx]
        n = encoder_pad_len(max(len(s) for s in seqs))
        enc_ids = torch.full((len(seqs), n), pad, dtype=torch.long); enc_mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):
            enc_ids[r, :len(s)] = torch.tensor(s); enc_mask[r, :len(s)] = 1
        enc_ids, enc_mask = enc_ids.cuda(), enc_mask.cuda()
        with torch.no_grad():
            model.set_encoder(model.encode(enc_ids, enc_mask))
            cache = DynamicCache()  # untrimmed: the merged mask applies the sliding window itself
            dec_mask = torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")
            nxt = torch.full((len(seqs),), start, dtype=torch.long, device="cuda")
            pos = torch.zeros((len(seqs), 1), dtype=torch.long, device="cuda")
            done = torch.zeros(len(seqs), dtype=torch.bool, device="cuda")
            gen = []
            for step in range(max_tokens + 1):
                h = model.decode(nxt[:, None], dec_mask, enc_mask, pos, cache)
                nxt = model.lm_head(h[:, -1]).argmax(-1)
                if step == max_tokens:
                    break
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                gen.append(nxt)
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
                dec_mask = torch.cat([dec_mask, torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")], 1)
                pos = pos + 1
        gen_t = torch.stack(gen, 1).tolist()
        for r, i in enumerate(idx):
            toks = []
            hit_eos = eos in gen_t[r]  # a capped output has no EOS and is counted as it stands
            for t in gen_t[r]:
                if t == eos:
                    break
                toks.append(t)
            id_, v, _ = pairs[i]
            out.write(json.dumps({"id": id_, "variant": v, "text": tok.decode(toks, skip_special_tokens=True),
                                  "prompt_tokens": len(seqs[r]), "output_tokens": len(toks) + int(hit_eos)}) + "\n")
        out.flush()
        if (n_batches - 1) // shard[1] % 50 == 0:
            print(f"[{bi}/{len(order)}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
