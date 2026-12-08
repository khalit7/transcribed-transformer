"""Where each decoder layer's attention goes: the share of its attention mass on encoder keys.

    python -m src.train.attn_diag --model-dir <export> --out <file.json>          # a MergedAttention or T5Gemma 2 export
    python -m src.train.attn_diag --merged-config <adapt.yaml> --out <file.json>  # E5-merged-attention at step 0

The E5-merged-attention pilot's diagnostic (experiments/2026-11-06-e5-merged-attention-pilot/, "Diagnostic: where each
layer's attention goes"). In merged attention every decoder layer runs one softmax over its own keys and the encoder's,
so how much of that mass lands on the encoder says whether a layer reads the transcript at all. Gemma 3's local layers
could never reach the transcript from the answer before (only its 3 global layers of 18 could); this measures whether
they learn to, and how far that is from T5Gemma 2's own decoder.

How: both `src/train/merged.py` and transformers' `T5Gemma2MergedAttention` look up their attention function at call
time (`ALL_ATTENTION_FUNCTIONS.get_interface`) and pass keys ordered [decoder keys, encoder keys]. Inside `recording()`
the "sdpa" entry is replaced by a wrapper that still returns SDPA's output (the forward is unchanged) and, for decoder
merged-attention modules only, recomputes the softmax weights in fp32 from the same query, keys, mask and scaling, and
records the mass on the last S = keys - queries positions (no cache; the decoder sequence is the answer only, so the
first `queries` keys are the decoder's). Weights are averaged over heads and answer positions, then over prompts.

Inputs: a fixed sample of 64 v2 val records, 16 per length band (`meta.stratum`), drawn with seed 0 from the records
whose prompt, target and eos fit 16,384 tokens; each is rendered and tokenised as training renders it (the labelled
variant, `record_prompt + SEP` with the tokenizer's start token, target then eos), run teacher-forced one at a time, the
encoder side padded as every evaluation-mode forward is (`encoder_pad_len`, BUG-2) with its mask, the decoder from the
start token training uses (<bos> for both architectures).
"""

import argparse
import contextlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

BANDS = ["0-4k", "4-8k", "8-12k", "12-16k"]
VAL = Path("data/labelled_data_v2/val.jsonl")


def _is_decoder_merged(module) -> bool:
    if hasattr(module, "_merged_enc"):  # src/train/merged.py's patched Gemma 3 attention
        return True
    from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2MergedAttention
    return isinstance(module, T5Gemma2MergedAttention)


def encoder_share(module, query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor | None, scaling: float | None) -> torch.Tensor:
    """Per head, the mean over query positions of the softmax mass on the last (keys - queries) keys: [heads]."""
    q = query.float()
    k = key.float().repeat_interleave(q.shape[1] // key.shape[1], dim=1)  # grouped queries share their key head
    s = (q @ k.transpose(-1, -2)) * (scaling if scaling is not None else module.head_dim ** -0.5)
    if mask is not None:
        m = mask[..., : k.shape[-2]]
        s = s.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else s + m.float()
    w = torch.softmax(s, dim=-1)
    n_enc = k.shape[-2] - q.shape[-2]
    return w[..., -n_enc:].sum(-1).mean(-1)[0]  # batch of one


@contextlib.contextmanager
def recording(store: dict[int, list[float]]):
    """Within the block, every decoder merged-attention call appends its layer's encoder share (mean over heads) to
    store[layer_idx]; the SDPA entry is restored on exit, whatever happened."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    had_local = "sdpa" in ALL_ATTENTION_FUNCTIONS._local_mapping
    before = ALL_ATTENTION_FUNCTIONS._local_mapping.get("sdpa")
    inner = before or sdpa_attention_forward

    def wrapped(module, query, key, value, attention_mask, **kwargs):
        out = inner(module, query, key, value, attention_mask, **kwargs)
        if _is_decoder_merged(module):
            if query.shape[0] != 1:
                raise ValueError("attn_diag records one prompt at a time")
            share = encoder_share(module, query, key, attention_mask, kwargs.get("scaling"))
            store[module.layer_idx].append(float(share.mean()))
        return out

    ALL_ATTENTION_FUNCTIONS["sdpa"] = wrapped
    try:
        yield store
    finally:
        if had_local:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = before
        else:
            del ALL_ATTENTION_FUNCTIONS["sdpa"]


def sample_records(path: Path, tokenizer, per_band: int = 16, seed: int = 0, max_len: int = 16384) -> list[dict]:
    """`per_band` val records per length band, deterministic: ids sorted, then a seeded sample, among records whose
    training example (prompt, target, eos) fits `max_len`, as the trainer keeps them."""
    from src.synthesis.schema import Label, Question
    from src.train.data import SEP, record_prompt, target_text

    by_band: dict[str, list[dict]] = defaultdict(list)
    for line in path.open():
        r = json.loads(line)
        by_band[(r.get("meta") or {}).get("stratum")].append(r)
    out = []
    rng = random.Random(seed)
    for band in BANDS:
        pool = sorted(by_band[band], key=lambda r: r["id"])
        rng.shuffle(pool)
        kept = 0
        for r in pool:
            v = r["generation_info"]["labelled_variant"]
            prompt = record_prompt(r, v) + SEP
            target = target_text(Label.model_validate(r["label"]), Question.model_validate(r["question"]))
            ip = tokenizer(prompt)["input_ids"]
            it = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            if len(ip) + len(it) > max_len:
                continue
            out.append({"id": r["id"], "band": band, "enc": ip, "target": it})
            kept += 1
            if kept == per_band:
                break
        if kept < per_band:  # the pre-registered sample is 16 per band; say so rather than report a smaller one
            raise SystemExit(f"band {band}: only {kept} of {per_band} val records fit {max_len} tokens")
    return out


def summarise(per_prompt: list[tuple[str, dict[int, float]]], layer_types: list[str]) -> dict:
    def means(rows):
        layers = [sum(d[i] for _, d in rows) / len(rows) for i in range(len(layer_types))]
        loc = [x for x, t in zip(layers, layer_types) if t == "sliding_attention"]
        glo = [x for x, t in zip(layers, layer_types) if t != "sliding_attention"]
        return {"n": len(rows), "per_layer": [round(x, 5) for x in layers],
                "local_mean": round(sum(loc) / len(loc), 5) if loc else None,
                "global_mean": round(sum(glo) / len(glo), 5) if glo else None}
    out = {"all": means(per_prompt), "layer_types": layer_types}
    for band in BANDS:
        rows = [p for p in per_prompt if p[0] == band]
        if rows:
            out[band] = means(rows)
    return out


def load(model_dir: str | None, merged_config: str | None):
    """(model, tokenizer, kind, start token id, decoder layer types). Step 0 builds the model as train.py does."""
    from transformers import AutoTokenizer

    from src.train.merged import MergedAttention
    if merged_config:
        from src.train.config import load_config
        cfg = load_config(Path(merged_config))
        if cfg.model.arch != "merged":
            raise SystemExit(f"{merged_config}: not a merged config")
        tok = AutoTokenizer.from_pretrained(cfg.model.base)
        if MergedAttention.is_merged_dir(cfg.model.base):
            model = MergedAttention.load(cfg.model.base, "sdpa", gradient_checkpointing=False)
        else:
            model = MergedAttention.from_pretrained(cfg.model.base, cfg.model.encoder_base, "sdpa", False, cfg.model.stitch,
                                                    seed=cfg.seed)
        kind = "merged"
    elif model_dir and MergedAttention.is_merged_dir(model_dir):
        tok = AutoTokenizer.from_pretrained(model_dir)
        model, kind = MergedAttention.load(model_dir, "sdpa", gradient_checkpointing=False), "merged"
    elif model_dir:
        from transformers import AutoModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained(model_dir)
        model, kind = AutoModelForSeq2SeqLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"), "hf_encdec"
    else:
        raise SystemExit("give --model-dir or --merged-config")
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    types = list(model.config.layer_types) if kind == "merged" else list(model.config.get_text_config(decoder=True).layer_types)
    return model.eval(), tok, kind, start, types


@torch.no_grad()
def measure(model, kind: str, records: list[dict], start: int, pad: int, n_layers: int, device: str) -> list[tuple[str, dict[int, float]]]:
    from src.train.data import encoder_pad_len
    out = []
    for r in records:
        n = encoder_pad_len(len(r["enc"]))
        enc_ids = torch.full((1, n), pad, dtype=torch.long); enc_mask = torch.zeros((1, n), dtype=torch.long)
        enc_ids[0, : len(r["enc"])] = torch.tensor(r["enc"]); enc_mask[0, : len(r["enc"])] = 1
        dec_ids = torch.tensor([[start] + r["target"][:-1]]); dec_mask = torch.ones_like(dec_ids)
        enc_ids, enc_mask, dec_ids, dec_mask = (t.to(device) for t in (enc_ids, enc_mask, dec_ids, dec_mask))
        store: dict[int, list[float]] = defaultdict(list)
        with recording(store):
            if kind == "merged":
                model(enc_ids, enc_mask, dec_ids, dec_mask)
            else:
                model(input_ids=enc_ids, attention_mask=enc_mask, decoder_input_ids=dec_ids, decoder_attention_mask=dec_mask,
                      use_cache=False)  # no cache: every decoder key comes back from this one forward
        if sorted(store) != list(range(n_layers)) or any(len(v) != 1 for v in store.values()):
            raise RuntimeError(f"expected one record per decoder layer, got {({k: len(v) for k, v in store.items()})}")
        out.append((r["band"], {k: v[0] for k, v in store.items()}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", help="a MergedAttention export or a Hugging Face encoder-decoder (dir or hub id)")
    ap.add_argument("--merged-config", help="an E5-merged-attention config: the model as its training run starts it")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=VAL)
    ap.add_argument("--per-band", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="smoke: only the first N sampled prompts")
    args = ap.parse_args()
    t0 = time.time()
    model, tok, kind, start, types = load(args.model_dir, args.merged_config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    records = sample_records(args.val, tok, args.per_band, args.seed)
    if args.limit:
        records = records[: args.limit]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = measure(model, kind, records, start, pad, len(types), device)
    result = {"model": args.model_dir or args.merged_config, "kind": kind,
              "point": "step 0 (config)" if args.merged_config else "export", "val": str(args.val), "seed": args.seed,
              "ids": [r["id"] for r in records], **summarise(rows, types), "seconds": round(time.time() - t0)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("model", "kind")} | {"all": result["all"]}))


if __name__ == "__main__":
    main()
