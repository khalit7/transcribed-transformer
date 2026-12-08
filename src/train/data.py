"""(transcript, question) -> (prompt, target) examples for fine-tuning, and the batching plan.

The prompt is the task template of the record's family (PROMPT_TEMPLATES: data/labelled_data/prompts/
train_task_compliance.txt for v1, which is the labelling prompt of src/synthesis/label.py without the confidence
request; train_task_transfer.txt for the transfer data; data/labelled_data_v2/prompts/train_task.txt for v2), so
every arm sees the same text: the numbered transcript, the question,
its options with their grading rules, and the instruction to cite evidence first. The target is the
label as compact JSON in the same order (evidence, answer, summary, tags when the question has a
tag vocabulary). Loss is taken on the target tokens only.

Examples are rendered from the transcript variant the label was made on (`generation_info.
labelled_variant`; clean for the service-call corpora, real ASR for SPoRC) unless the config asks
for more variants, which are line-aligned so the label transfers unchanged.
"""

import hashlib
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import prompts
from src.synthesis.label import numbered
from src.synthesis.schema import Label, Question
from src.synthesis_v2 import file_sha1
from src.synthesis_v2 import numbered as numbered_v2

SEP = "\n\n"


# The prompt the trained models see, one template file per task family (data/labelled_data*/prompts/, see src/prompts.py):
# a written document for the transfer task (ECtHR: paragraphs, no speaker roles), a podcast episode for the v2 bank, and
# a quality-assurance review of a call for the compliance families.
PROMPT_TEMPLATES = {"transfer": prompts.V1 / "train_task_transfer.txt", "podcast": prompts.V2 / "train_task.txt"}
PROMPT_DEFAULT = prompts.V1 / "train_task_compliance.txt"
# How the transcript's lines are numbered, per family: v2's podcast data uses `<n>. <speaker>:<utterance>` (D76), the
# rest v1's `<n>: <speaker>: <utterance>`.
NUMBERING = {"podcast": numbered_v2}

# E4-pooled (model.pool_lines, src/train/pooled.py): where the transcript sits in a task prompt, so each line's content
# can be pooled into one memory position. Every task template carries these markers and numbers its lines: `<n>.` in
# data/labelled_data_v2/prompts/train_task.txt (numbered_v2), `<n>:` in the v1 templates (numbered). pool_lines is used on
# the v1 and v2 compliance-style data only: pooling needs overlong: drop, so the transfer configs, which truncate
# (overlong: truncate), are refused.
POOL_HEAD, POOL_TAIL = "\nTRANSCRIPT\n", "\n\nQUESTION: "
_LINE_NO = re.compile(r"(\d+)[.:]")


def pooled_line_spans(prompt: str) -> list[tuple[int, int]]:
    """Character spans of the transcript lines' contents in a task prompt: each runs from just after a line's `<n>.`
    (v2) or `<n>:` (v1) to
    the start of the next line's number (its closing newline included), the last to the end of the transcript block. A
    new span opens only at the next expected number at the start of a line, so a stray newline inside an utterance stays
    inside its line's span. Raises when the prompt has no transcript block or no line numbered 1."""
    a = prompt.find(POOL_HEAD)
    b = prompt.rfind(POOL_TAIL)
    if a < 0 or b < a:
        raise ValueError("pool_lines: the prompt has no TRANSCRIPT ... QUESTION block")
    pos, expect, starts = a + len(POOL_HEAD), 1, []
    while pos <= b:
        m = _LINE_NO.match(prompt, pos, b)
        if m and int(m.group(1)) == expect:
            starts.append((pos, m.end()))
            expect += 1
        nl = prompt.find("\n", pos, b)
        if nl < 0:
            break
        pos = nl + 1
    if not starts:
        raise ValueError("pool_lines: no line numbered 1 in the transcript block")
    return [(c, starts[k + 1][0] if k + 1 < len(starts) else b) for k, (_, c) in enumerate(starts)]


def pooled_spans_match(prompt: str, lines: list[str], family: str = "podcast") -> bool:
    """True when the prompt's pooled spans are exactly its transcript lines' contents as the family's numbering renders
    them (everything after the line's number and its `.` or `:`, then the newline for every line but the last): a
    stronger check than counting spans, which a newline followed by the next number inside an utterance could pass
    while mis-grouping. Each line is rendered on its own as line 1 and its leading `1.` / `1:` removed."""
    spans = pooled_line_spans(prompt)
    if len(spans) != len(lines):
        return False
    number = NUMBERING.get(family, numbered)
    for k, ((s, e), ln) in enumerate(zip(spans, lines)):
        if prompt[s:e] != number([ln])[2:] + ("\n" if k + 1 < len(lines) else ""):
            return False
    return True


def pool_marks(spans: list[tuple[int, int]], offsets: list[tuple[int, int]]) -> np.ndarray:
    """Per prompt token, 1 where it continues the pooled group of the token before it (both lie wholly inside the same
    line's span), else 0. Every other token (the frame, the line numbers, a token straddling a span's edge, special
    tokens with empty offsets) keeps its own memory position."""
    out = np.zeros(len(offsets), dtype=np.int8)
    k, prev = 0, -1
    for t, (s, e) in enumerate(offsets):
        g = -1
        if e > s:
            while k < len(spans) and spans[k][1] <= s:
                k += 1
            if k < len(spans) and spans[k][0] <= s and e <= spans[k][1]:
                g = k
        out[t] = 1 if g >= 0 and g == prev else 0
        prev = g
    return out


def prompt_pool_marks(tokenizer, prompts_: list[str]) -> tuple[list[list[int]], list[np.ndarray]]:
    """Token ids (with the tokenizer's default special tokens, as everywhere) and pool marks for each prompt; the one
    function training and generation both use, so the two cannot group tokens differently."""
    enc = tokenizer(prompts_, return_offsets_mapping=True)
    return enc["input_ids"], [pool_marks(pooled_line_spans(p), off) for p, off in zip(prompts_, enc["offset_mapping"])]


def prompt_template(family: str) -> Path:
    return PROMPT_TEMPLATES.get(family, PROMPT_DEFAULT)


def task_prompt(lines: list[str], speakers: list[str], q: Question) -> str:
    if q.family == "podcast":  # the v2 bank stores its shared definitions once; the prompt opens the context with them
        from src.synthesis_v2.question_bank import with_definitions

        q = with_definitions(q)
    opts = "\n".join(f"- {o.value}: {o.criteria}" for o in q.options)
    ctx = f"\nContext: {q.description}" if q.description else ""
    tag_txt = ("\nThe answer must also carry tags chosen only from this list (empty list if none applies): "
               + "; ".join(q.tags)) if q.tags else ""
    tag_field = ', "tags": ["<tag>", ...]' if q.tags else ""
    transcript = NUMBERING.get(q.family, numbered)(lines)
    return prompts.render(prompt_template(q.family), speakers=", ".join(speakers), transcript=transcript, question=q.text,
                          context=ctx, options=opts, tags_rule=tag_txt, values=q.values, tag_field=tag_field)


def target_text(label: Label, q: Question) -> str:
    out: dict = {"evidence": label.evidence, "answer": label.answer, "summary": label.summary}
    if q.tags:
        out["tags"] = label.tags
    return json.dumps(out, ensure_ascii=False, separators=(", ", ": "))


def record_lines(r: dict, variant: str) -> list[str]:
    t = r["transcript"]
    return next((v["lines"] for v in t["variants"] if v["kind"] == variant), t["variants"][0]["lines"])


def record_prompt(r: dict, variant: str, n_lines: int | None = None) -> str:
    """Prompt for a ledger/split record rendered from one transcript variant; `n_lines` keeps only the first n lines."""
    lines = record_lines(r, variant)
    if n_lines is not None:
        lines = lines[:n_lines]
    return task_prompt(lines, r["transcript"]["speakers"], Question.model_validate(r["question"]))


def fit_prompt(r: dict, variant: str, tokenizer, budget: int) -> tuple[str, int]:
    """The record's prompt cut to `budget` tokens (counted as the trainer counts them, with the tokenizer's own start
    token) by dropping trailing document lines, so a document longer than the context keeps its head. Returns the prompt
    and the number of lines kept; 0 lines kept means even the first line does not fit and the caller drops the record.
    Used only where a split asks for it (`data.overlong: truncate`; the transfer datasets, where no evidence refers to
    line numbers): on the compliance data an over-long record is dropped, never cut, because its evidence lines could
    fall in the cut part."""
    n_tok = lambda text: len(tokenizer(text)["input_ids"])
    full = record_prompt(r, variant)
    n = len(record_lines(r, variant))
    if n_tok(full) <= budget:
        return full, n
    lo, hi = 0, n  # invariant: lo lines fit (0 always "fits" as the empty document), hi lines do not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if n_tok(record_prompt(r, variant, mid)) <= budget:
            lo = mid
        else:
            hi = mid
    return record_prompt(r, variant, lo), lo


@dataclass
class Example:
    id: str
    variant: str
    input_ids: np.ndarray  # int32; a Python list of ints would cost ~30x the memory over 200M tokens
    n_prompt: int  # loss starts after this many tokens
    pool_cont: np.ndarray | None = None  # E4-pooled: int8 per prompt token, pool_marks (None when not pooling)

    @property
    def n_target(self) -> int:
        return len(self.input_ids) - self.n_prompt


def _variants_of(r: dict, requested: list[str]) -> list[str]:
    have = [v["kind"] for v in r["transcript"]["variants"]]
    labelled = r["generation_info"]["labelled_variant"]
    out = []
    for v in requested:
        v = labelled if v == "labelled" else v
        if v in have and v not in out:
            out.append(v)
    return out


_RECORD_ID = re.compile(r'"id"\s*:\s*"([^"]+)"')


def question_subset(path: Path, k: int, seed: int) -> set[str]:
    """The record ids kept when each transcript contributes only `k` of its questions: per transcript (the id's part
    before `::`), the k question ids with the smallest seeded hash. Fixed by (seed, transcript, question), so the choice
    does not depend on file order, and a larger k keeps every pair a smaller one kept. Caps a run's compute where every
    transcript carries many questions (labelled data v2: 32 trained questions per episode) while keeping every transcript."""
    by_doc: dict[str, list[str]] = {}
    with path.open() as f:
        for line in f:
            rid = _RECORD_ID.search(line[:300]).group(1)  # type: ignore[union-attr]
            by_doc.setdefault(rid.split("::")[0], []).append(rid)
    keep: set[str] = set()
    for doc, rids in by_doc.items():
        ranked = sorted(rids, key=lambda rid: hashlib.sha1(f"{seed}|{doc}|{rid.split('::', 1)[1]}".encode()).hexdigest())
        keep.update(ranked[:k])
    return keep


def check_questions(split_dir: Path) -> None:
    """Refuse to train on split files out of step with their build (labelled data v2): `benchmark_summary.json` records the
    hash of the `questions.jsonl` they were built against and of each of train / val / benchmark.jsonl, and every one must
    match. A v2 directory (one with a v2 `splits.json`) must have the summary; other directories (v1, ECtHR) are not checked."""
    summary = split_dir / "benchmark_summary.json"
    splits = split_dir / "splits.json"
    is_v2 = splits.exists() and json.loads(splits.read_text()).get("version") == "v2"
    if not summary.exists():
        if is_v2:
            raise SystemExit(f"{split_dir}: a v2 split without benchmark_summary.json; rebuild (python -m src.synthesis_v2.benchmark)")
        return
    s = json.loads(summary.read_text())
    if "questions_sha1" not in s:
        if is_v2:
            raise SystemExit(f"{split_dir}: benchmark_summary.json records no hashes; rebuild (python -m src.synthesis_v2.benchmark)")
        return
    if is_v2 and s.get("splits_created") != json.loads(splits.read_text()).get("created"):
        raise SystemExit(f"{split_dir}: the split files were built from an earlier splits.json; rebuild (python -m src.synthesis_v2.benchmark)")
    want = {"questions.jsonl": s["questions_sha1"], **(s.get("files_sha1") or {})}
    if is_v2 and set(want) != {"questions.jsonl", "train.jsonl", "val.jsonl", "benchmark.jsonl"}:
        raise SystemExit(f"{split_dir}: benchmark_summary.json lacks the split files' hashes; rebuild (python -m src.synthesis_v2.benchmark)")
    for name, sha in want.items():
        have = file_sha1(split_dir / name)
        if have != sha:
            raise SystemExit(f"{split_dir}: {name} ({have[:8]}) differs from the one the split was built with ({sha[:8]}); "
                             "rebuild (python -m src.synthesis_v2.benchmark)")


def _render_digest(pooled: bool = False) -> str:
    """Everything that shapes a rendered prompt or target beyond the record itself: every template file in both prompt
    folders (the v2 shared definitions included) and the source of the functions that number lines and assemble the
    prompt and target. A change to any of them must miss the example cache, or training and evaluation would see
    different text."""
    import inspect

    from src.synthesis_v2 import question_bank
    files = sorted([*prompts.V1.glob("*.txt"), *prompts.V2.glob("*.txt")])
    funcs: tuple[Callable[..., Any], ...] = (numbered, *NUMBERING.values(), task_prompt, target_text, record_prompt, record_lines, prompt_template,
             fit_prompt, _variants_of, prompts.render, question_bank.with_definitions)
    if pooled:  # only a pooled build's key covers the pooling functions, so existing caches stay valid
        funcs = (*funcs, pooled_line_spans, pool_marks, prompt_pool_marks, pooled_spans_match)
    src = "".join(inspect.getsource(f) for f in funcs)
    if pooled:  # and the module constants they read
        src += POOL_HEAD + POOL_TAIL + _LINE_NO.pattern
    return hashlib.sha1((prompts.digest(*files) + src).encode()).hexdigest()[:12]


def build_examples(path: Path, tokenizer, variants: list[str], max_seq_len: int,
                   cache_dir: Path | None = None, limit: int | None = None,
                   overlong: str = "drop", questions_per_episode: int | None = None,
                   question_seed: int = 0, pool_lines: bool = False) -> tuple[list[Example], dict]:
    """Tokenised examples for one side of the split, every record whatever its licence track (training is
    research-only; the tracks govern the labelled-data release, not what a model may see). Cached by
    content as one flat int32 tensor plus offsets; prompts are tokenised in chunks so the text never
    sits in memory all at once. A record whose prompt, target and eos exceed max_seq_len is dropped
    (`overlong="drop"`, the compliance data) or has its document cut to fit (`"truncate"`, see fit_prompt).
    `questions_per_episode`: keep only that many questions per transcript (question_subset), None keeps every record.
    `pool_lines` (E4-pooled): also record each prompt token's pool mark (prompt_pool_marks), checking that every prompt
    yields exactly its transcript lines as pooled spans (pooled_spans_match); only with `overlong="drop"`."""
    templates = prompts.digest(PROMPT_DEFAULT, *PROMPT_TEMPLATES.values())  # a changed prompt file invalidates the cache
    # an unpooled build's key is unchanged from before pooling existed, so its existing caches stay valid
    key = hashlib.sha1((f"{path}|{path.stat().st_mtime_ns}|{tokenizer.name_or_path}|{variants}|{max_seq_len}|{limit}|{overlong}|{templates}"
                        f"|{_render_digest(pool_lines)}|{questions_per_episode}|{question_seed}"
                        + ("|pool_lines" if pool_lines else "")).encode()).hexdigest()[:16]
    cache = (cache_dir / f"{path.stem}-{key}.pt") if cache_dir else None
    if pool_lines and overlong != "drop":
        raise ValueError("pool_lines: only with overlong=drop (a truncated document would need its marks recomputed)")
    if cache and cache.exists():
        return _load_cache(cache)
    eos = tokenizer.eos_token_id
    pending: list[tuple[str, str, str, str, dict]] = []  # (id, variant, prompt, target, record)
    examples: list[Example] = []
    dropped = truncated = 0
    sep_len = len(tokenizer(SEP, add_special_tokens=False)["input_ids"])

    def flush() -> None:
        nonlocal dropped, truncated
        if not pending:
            return
        # the prompt opens with the tokenizer's own start token when it has one (<bos> for Gemma; Qwen adds nothing)
        if pool_lines:
            enc_p, marks = prompt_pool_marks(tokenizer, [p for _, _, p, _, _ in pending])
            for id_, v, p, _, r in pending:
                if not pooled_spans_match(p, record_lines(r, v), r["question"]["family"]):
                    raise ValueError(f"pool_lines: {id_} ({v}): the pooled spans are not exactly the transcript's lines")
        else:
            enc_p, marks = tokenizer([p for _, _, p, _, _ in pending])["input_ids"], [None] * len(pending)
        enc_t = tokenizer([t for _, _, _, t, _ in pending], add_special_tokens=False)["input_ids"]
        for (id_, v, _, _, r), ip, it, mk in zip(pending, enc_p, enc_t, marks):
            if len(ip) + len(it) + 1 > max_seq_len:
                if overlong != "truncate":
                    dropped += 1
                    continue
                cut, kept = fit_prompt(r, v, tokenizer, max_seq_len - len(it) - 1 - sep_len)
                if kept == 0:
                    dropped += 1
                    continue
                ip = tokenizer(cut + SEP)["input_ids"]
                assert len(ip) + len(it) + 1 <= max_seq_len, (id_, len(ip), len(it))
                truncated += 1
            examples.append(Example(id=id_, variant=v, input_ids=np.asarray(ip + it + [eos], dtype=np.int32), n_prompt=len(ip),
                                    pool_cont=mk))
        pending.clear()

    keep = question_subset(path, questions_per_episode, question_seed) if questions_per_episode else None
    n_seen = 0
    for line in path.open():
        if keep is not None and _RECORD_ID.search(line[:300]).group(1) not in keep:  # type: ignore[union-attr]
            continue
        r = json.loads(line)
        q = Question.model_validate(r["question"])
        tgt = target_text(Label.model_validate(r["label"]), q)
        for v in _variants_of(r, variants):
            pending.append((r["id"], v, record_prompt(r, v) + SEP, tgt, r))
            n_seen += 1
        if len(pending) >= 1000:
            flush()
        if limit and n_seen >= limit:
            break
    flush()
    stats = {"examples": len(examples), "dropped_too_long": dropped, "truncated": truncated,
             "questions_per_episode": questions_per_episode, "question_seed": question_seed,
             "prompt_tokens": sum(e.n_prompt for e in examples), "target_tokens": sum(e.n_target for e in examples),
             "max_len": max((len(e.input_ids) for e in examples), default=0)}
    if cache:
        _save_cache(cache, examples, stats)
    return examples, stats


def _save_cache(cache: Path, examples: list[Example], stats: dict) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray([len(e.input_ids) for e in examples], dtype=np.int64)
    flat = np.concatenate([e.input_ids for e in examples]) if examples else np.zeros(0, dtype=np.int32)
    torch.save({"ids": [e.id for e in examples], "variants": [e.variant for e in examples],
                "n_prompt": np.asarray([e.n_prompt for e in examples], dtype=np.int64),
                "offsets": np.concatenate([[0], np.cumsum(lengths)]), "flat": torch.from_numpy(flat), "stats": stats,
                # E4-pooled: the prompt tokens' pool marks, concatenated in example order (n_prompt each)
                "pool_flat": (torch.from_numpy(np.concatenate([e.pool_cont for e in examples]))
                              if examples and examples[0].pool_cont is not None else None)}, cache)


def _load_cache(cache: Path) -> tuple[list[Example], dict]:
    d = torch.load(cache, weights_only=False)
    flat = d["flat"].numpy()
    off = d["offsets"]
    examples = [Example(id=i, variant=v, input_ids=flat[off[k]:off[k + 1]], n_prompt=int(d["n_prompt"][k]))
                for k, (i, v) in enumerate(zip(d["ids"], d["variants"]))]
    if d.get("pool_flat") is not None:
        pool = d["pool_flat"].numpy()
        poff = np.concatenate([[0], np.cumsum(d["n_prompt"])])
        for k, e in enumerate(examples):
            e.pool_cont = pool[poff[k]:poff[k + 1]]
    return examples, d["stats"]


def build_transcript_examples(path: Path, tokenizer, variants: list[str], max_seq_len: int,
                              cache_dir: Path | None = None, limit: int | None = None) -> tuple[list[Example], dict]:
    """One example per call (not per pair) for the adaptation stage: the numbered transcript exactly as
    it appears in the prompt's TRANSCRIPT block, plus the end-of-text token, with n_prompt=0 so every
    token is a target. Variants as in build_examples."""
    key = hashlib.sha1(f"transcripts|bos|{path}|{path.stat().st_mtime_ns}|{tokenizer.name_or_path}|{variants}|{max_seq_len}|{limit}"
                       .encode()).hexdigest()[:16]
    cache = (cache_dir / f"{path.stem}-transcripts-{key}.pt") if cache_dir else None
    if cache and cache.exists():
        return _load_cache(cache)
    eos = tokenizer.eos_token_id
    seen: set[tuple[str, str]] = set()
    pending: list[tuple[str, str, str]] = []
    examples: list[Example] = []
    dropped = 0

    def flush() -> None:
        nonlocal dropped
        enc = tokenizer([t for _, _, t in pending], add_special_tokens=False)["input_ids"]
        for (cid, v, _), ids in zip(pending, enc):
            ids = start_tokens(tokenizer) + ids  # opens as a fine-tune prompt does
            if len(ids) + 1 > max_seq_len:
                dropped += 1
                continue
            examples.append(Example(id=cid, variant=v, input_ids=np.asarray(ids + [eos], dtype=np.int32), n_prompt=0))
        pending.clear()

    for line in path.open():
        r = json.loads(line)
        cid = r["id"].split("::")[0]
        t = r["transcript"]
        for v in _variants_of(r, variants):
            if (cid, v) in seen:
                continue
            seen.add((cid, v))
            lines = next(x["lines"] for x in t["variants"] if x["kind"] == v)
            pending.append((cid, v, numbered(lines)))
        if len(pending) >= 500:
            flush()
        if limit and len(examples) + len(pending) >= limit:
            break
    flush()
    stats = {"examples": len(examples), "dropped_too_long": dropped, "prompt_tokens": 0,
             "target_tokens": sum(e.n_target for e in examples), "max_len": max((len(e.input_ids) for e in examples), default=0)}
    if cache:
        _save_cache(cache, examples, stats)
    return examples, stats


def render_document(doc: dict) -> str:
    """An interim document as numbered lines: speaker turns when the corpus has them (`SPEAKER_NN: text`
    lines, as SPoRC), otherwise one sentence per line. The task's transcripts are always numbered
    lines, and the numbering is what evidence pointing rests on; the speaker label varies by corpus
    anyway (agent/customer, assistant/user, host/SPEAKER_01), so a corpus without one gets none."""
    text = doc["text"].strip()
    if doc.get("has_speakers"):
        lines = [ln for ln in text.split("\n") if ln.strip()]
    else:
        lines = [x for x in re.split(r"(?<=[.?!])\s+", text) if x.strip()]
    return numbered(lines)


def labelled_doc_ids(split_dir: Path) -> set[str]:
    """The tail of every labelled record's source_id, over train/val/benchmark: an interim document whose
    doc_id is among them is a labelled call and stays out of the adaptation text."""
    out: set[str] = set()
    for side in ("train", "val", "benchmark"):
        f = split_dir / f"{side}.jsonl"
        if f.exists():
            for line in f.open():
                out.add(json.loads(line)["source_id"].rsplit("/", 1)[-1])
    return out


def start_tokens(tokenizer) -> list[int]:
    """What the tokenizer puts in front of a prompt (Gemma's <bos>, nothing for Qwen): adaptation documents open the same
    way as every fine-tune prompt, so a decoder adapted on them reads the input format it is fine-tuned and evaluated on."""
    return tokenizer("x")["input_ids"][:-1] if tokenizer.bos_token_id is not None else []


def _encode_docs(pending: list[tuple[str, str]], tokenizer, max_seq_len: int, eos: int, out: list[Example]) -> int:
    """Tokenise rendered documents into `out`, opening each with the tokenizer's start token and truncating to
    max_seq_len; returns how many were truncated."""
    truncated = 0
    if not pending:
        return 0
    # a 170k-token document is tokenised in full before truncation otherwise; cap the text first
    enc = tokenizer([t[:max_seq_len * 8] for _, t in pending], add_special_tokens=False)["input_ids"]
    for (did, _), ids in zip(pending, enc):
        ids = start_tokens(tokenizer) + ids
        if len(ids) + 1 > max_seq_len:
            ids = ids[:max_seq_len - 1]
            truncated += 1
        out.append(Example(id=did, variant="corpus", input_ids=np.asarray(ids + [eos], dtype=np.int32), n_prompt=0))
    pending.clear()
    return truncated


def build_corpus_examples(corpora, tokenizer, max_seq_len: int, side: str, seed: int, exclude: set[str],
                          cache_dir: Path | None = None, limit: int | None = None) -> tuple[list[Example], dict]:
    """Adaptation examples from interim corpora: a seeded one-pass sample of each corpus's <side>.jsonl,
    rendered as numbered lines, truncated to max_seq_len (adaptation text, so truncation beats dropping).
    `docs`/`val_docs` per corpus set the expected sample size."""
    spec = [(str(c.path), c.docs if side == "train" else c.val_docs) for c in corpora]
    excl = hashlib.sha1("\n".join(sorted(exclude)).encode()).hexdigest()[:12]  # the members, not the count: a changed exclusion must miss the cache
    key = hashlib.sha1(f"corpora|bos|{spec}|{side}|{seed}|{tokenizer.name_or_path}|{max_seq_len}|{limit}|{excl}".encode()).hexdigest()[:16]
    cache = (cache_dir / f"corpora-{side}-{key}.pt") if cache_dir else None
    if cache and cache.exists():
        return _load_cache(cache)
    eos = tokenizer.eos_token_id
    examples: list[Example] = []
    per_corpus: dict[str, int] = {}
    truncated = 0
    for c in corpora:
        path = c.path.parent / f"{side}.jsonl"
        want = c.docs if side == "train" else c.val_docs
        total = json.loads((c.path.parent / "summary.json").read_text())["docs"][side]
        rng = random.Random(f"{seed}|{path}")
        p_keep = min(1.0, want / total)
        pending: list[tuple[str, str]] = []
        taken = 0

        for line in path.open():
            if rng.random() > p_keep:
                continue
            d = json.loads(line)
            if d["doc_id"] in exclude:
                continue
            pending.append((f"{d['source']}/{d['doc_id']}", render_document(d)))
            taken += 1
            if len(pending) >= 200:
                truncated += _encode_docs(pending, tokenizer, max_seq_len, eos, examples)
            if taken >= want or (limit and len(examples) + len(pending) >= limit):
                break
        truncated += _encode_docs(pending, tokenizer, max_seq_len, eos, examples)
        per_corpus[c.path.parent.name] = taken
        if limit and len(examples) >= limit:
            break
    stats = {"examples": len(examples), "per_corpus": per_corpus, "truncated": truncated, "dropped_too_long": 0, "prompt_tokens": 0,
             "target_tokens": sum(e.n_target for e in examples), "max_len": max((len(e.input_ids) for e in examples), default=0)}
    if cache:
        _save_cache(cache, examples, stats)
    return examples, stats


def mntp_mask(batch: dict[str, torch.Tensor], mask_prob: float, mask_id: int, seed: int) -> dict[str, torch.Tensor]:
    """LLM2Vec masked next-token prediction: replace a share of real tokens (never position 0) with the
    mask token; labels keep only the masked positions. Deterministic in the seed."""
    g = torch.Generator().manual_seed(seed)
    real = batch["attention_mask"].bool()
    real[:, 0] = False
    chosen = (torch.rand(real.shape, generator=g) < mask_prob) & real
    ids = batch["input_ids"].clone()
    ids[chosen] = mask_id
    labels = torch.full_like(batch["labels"], -100)
    labels[chosen] = batch["input_ids"][chosen]
    return {**batch, "input_ids": ids, "labels": labels, "prompt_len": batch["attention_mask"].sum(1)}


def seq2seq_cuts(examples: list[Example], idx: list[int], seed: int, max_target: int, cut: tuple[float, float]) -> list[int]:
    """The cut point per example for a seq2seq micro-batch, deterministic in the seed and the document (not in the
    batch layout); collate_encdec, collate_continuation and the loss normaliser all use it, so every rank can compute
    every rank's supervised-token count and two arms on the same data see the same cuts."""
    out = []
    for i in idx:
        e = examples[i]
        n = len(e.input_ids)
        # one draw per document, seeded by the document itself: the cut does not depend on the micro-batch it lands in
        c = int(n * random.Random(f"{seed}|{e.id}|{e.variant}").uniform(*cut))
        out.append(min(max(c, 1), n - 1))
    return out


def seq2seq_target_count(examples: list[Example], idx: list[int], seed: int, max_target: int, cut: tuple[float, float]) -> int:
    return sum(min(len(examples[i].input_ids) - c, max_target) for i, c in zip(idx, seq2seq_cuts(examples, idx, seed, max_target, cut)))


def seq2seq_encoder_count(examples: list[Example], idx: list[int], seed: int, max_target: int, cut: tuple[float, float]) -> int:
    """Encoder tokens eligible for masking (every real token but the first) in a seq2seq micro-batch."""
    return sum(c - 1 for c in seq2seq_cuts(examples, idx, seed, max_target, cut))


def mask_encoder_side(batch: dict[str, torch.Tensor], mask_prob: float, mask_id: int, seed: int) -> dict[str, torch.Tensor]:
    """Mixed objective for the encoder-decoder: replace a share of the encoder's real tokens (never position 0)
    with the mask token and add `enc_labels`, the original tokens at masked positions (-100 elsewhere), for
    an MNTP loss on the encoder's own states (position t predicts enc_labels[t+1]). The decoder reads the
    masked prefix."""
    g = torch.Generator().manual_seed(seed)
    real = batch["enc_mask"].bool().clone()
    real[:, 0] = False
    chosen = (torch.rand(real.shape, generator=g) < mask_prob) & real
    enc_ids = batch["enc_ids"].clone()
    enc_labels = torch.full_like(enc_ids, -100)
    enc_labels[chosen] = batch["enc_ids"][chosen]
    enc_ids[chosen] = mask_id
    return {**batch, "enc_ids": enc_ids, "enc_labels": enc_labels}


def encoder_pad_len(n: int) -> int:
    """Padded width for a batch of T5Gemma encoder inputs whose longest row has n tokens: the next multiple of 32 strictly
    above n, so a padding mask is always present (BUG-2, 2026-09-28; the measurement is documented on the copy in
    src/train/generate.py). Used by evaluation-mode forwards: validation loss, the stitch fit and generation."""
    return ((n + 32) // 32) * 32


def collate_encdec(examples: list[Example], idx: list[int], pad_id: int, start_id: int, seed: int = 0,
                   seq2seq: bool = False, max_target: int = 2048, cut: tuple[float, float] = (0.25, 0.75),
                   dec_prompt: bool = False, dec_start: bool = True, pad_encoder: bool = False) -> dict[str, torch.Tensor]:
    """Encoder/decoder batch for E3. Fine-tuning: the prompt goes to the encoder, the target (with its final
    eos) to the decoder, teacher-forced from `start_id`. seq2seq adaptation: a document is cut at a seeded
    random point in `cut`; the encoder reads the first part, the decoder predicts up to max_target tokens
    of the rest. Both sides right-padded; labels -100 at padding. dec_prompt (E6 native hybrid): the decoder side is
    `start_id`, the prompt, then the target, with labels only on the target, so the decoder reads the raw
    prompt through self-attention as well as the encoder's states through cross-attention. dec_start=False
    (the E6 decoder-only + encoder arm, whose decoder's prompt already opens with its start token): no `start_id` is prepended, so
    the decoder side is the prompt then the target, exactly the decoder's own fine-tuning input. Under seq2seq with
    dec_prompt (E5-soft-tokens' adaptation stage) the decoder side is the document prefix then the continuation: the encoder reads
    the prefix, the decoder's prefix positions carry its states, and the loss is on the continuation only."""
    encs, tgts, prefixes = [], [], []
    off = 1 if dec_start else 0
    cuts = seq2seq_cuts(examples, idx, seed, max_target, cut) if seq2seq else [examples[i].n_prompt for i in idx]
    for i, c in zip(idx, cuts):
        ids = examples[i].input_ids
        encs.append(ids[:c]); tgts.append(ids[c:c + max_target] if seq2seq else ids[c:])
        prefixes.append(ids[:c] if dec_prompt else ids[:0])
    ne = max(len(x) for x in encs); nt = max(off + len(p) + len(x) - 1 for p, x in zip(prefixes, tgts))
    if pad_encoder:  # evaluation-mode forward (validation loss): never an unpadded row, see encoder_pad_len (BUG-2)
        ne = encoder_pad_len(ne)
    enc_ids = torch.full((len(idx), ne), pad_id, dtype=torch.long); enc_mask = torch.zeros((len(idx), ne), dtype=torch.long)
    dec_ids = torch.full((len(idx), nt), pad_id, dtype=torch.long); dec_mask = torch.zeros((len(idx), nt), dtype=torch.long)
    labels = torch.full((len(idx), nt), -100, dtype=torch.long)
    for r, (en, pre, tg) in enumerate(zip(encs, prefixes, tgts)):
        enc_ids[r, :len(en)] = torch.from_numpy(en.astype(np.int64)); enc_mask[r, :len(en)] = 1
        t = torch.from_numpy(tg.astype(np.int64))
        k = len(pre)
        if off:
            dec_ids[r, 0] = start_id
        if k:
            dec_ids[r, off:off + k] = torch.from_numpy(pre.astype(np.int64))
        dec_ids[r, off + k:off + k + len(tg) - 1] = t[:-1]; dec_mask[r, :off + k + len(tg) - 1] = 1
        labels[r, off + k - 1:off + k - 1 + len(tg)] = t  # the last prompt token (or start_id) predicts the first target token
    out = {"enc_ids": enc_ids, "enc_mask": enc_mask, "dec_ids": dec_ids, "dec_mask": dec_mask, "labels": labels}
    pooled = [examples[i].pool_cont is not None for i in idx]
    if any(pooled):  # E4-pooled: the encoder side is the whole prompt, so its marks line up token for token
        if seq2seq or not all(pooled):
            raise ValueError("pool_lines: fine-tuning batches only, and every example must carry pool marks")
        enc_cont = torch.zeros((len(idx), ne), dtype=torch.long)
        for r, i in enumerate(idx):
            mk = examples[i].pool_cont
            assert mk is not None and len(mk) == len(encs[r]), (examples[i].id, None if mk is None else len(mk), len(encs[r]))
            enc_cont[r, :len(mk)] = torch.from_numpy(mk.astype(np.int64))
        out["enc_cont"] = enc_cont
    return out


@dataclass
class Step:
    """One optimizer step: per rank, a list of micro-batches (lists of example indices); the target-token
    total over all ranks normalises the loss so accumulation and data parallelism give the token mean."""
    micro: list[list[list[int]]]  # [rank][micro][example index]
    target_tokens: int


def plan_epoch(examples: list[Example], batch_sequences: int, micro_tokens: int, world_size: int,
               seed: int, epoch: int) -> list[Step]:
    """Deterministic on every rank. Shuffle, cut into groups of batch_sequences, deal each group's
    sequences to ranks alternating by length (balanced tokens), then pack each rank's share into
    micro-batches under the padded-token budget (longest * count). A sequence longer than the budget
    goes alone."""
    order = list(range(len(examples)))
    random.Random(f"{seed}-{epoch}").shuffle(order)
    steps = []
    for g in range(0, len(order) - len(order) % batch_sequences, batch_sequences):
        group = sorted(order[g:g + batch_sequences], key=lambda i: len(examples[i].input_ids), reverse=True)
        shares: list[list[int]] = [[] for _ in range(world_size)]
        for k, i in enumerate(group):
            shares[k % world_size].append(i)
        micro = []
        for share in shares:
            packed: list[list[int]] = []
            cur: list[int] = []
            longest = 0
            for i in share:  # descending length, so `longest` is the first element's
                n = len(examples[i].input_ids)
                if cur and max(longest, n) * (len(cur) + 1) > micro_tokens:
                    packed.append(cur)
                    cur, longest = [], 0
                cur.append(i)
                longest = max(longest, n)
            if cur:
                packed.append(cur)
            micro.append(packed)
        # a sequence with no prompt (adaptation text) has no prediction for its first token after the shift
        steps.append(Step(micro=micro, target_tokens=sum(examples[i].n_target - (examples[i].n_prompt == 0) for i in group)))
    return steps


def collate_continuation(examples: list[Example], idx: list[int], pad_id: int, seed: int, max_target: int = 2048,
                         cut: tuple[float, float] = (0.25, 0.75), pad_to: int = 1, min_len: int = 1) -> dict[str, torch.Tensor]:
    """The seq2seq adaptation objective for a decoder-only model (the matched control of E5-soft-tokens' adaptation stage): each
    document is cut at the same seeded point `collate_encdec(seq2seq=True)` would use, the decoder reads the prefix as
    tokens and predicts up to max_target tokens of the continuation, loss on the continuation only. Same cut points,
    same supervised tokens (`seq2seq_target_count`), so the two arms differ only in how the prefix enters."""
    cuts = seq2seq_cuts(examples, idx, seed, max_target, cut)
    cut_examples = [Example(id=examples[i].id, variant=examples[i].variant, input_ids=examples[i].input_ids[:c + max_target], n_prompt=c)
                    for i, c in zip(idx, cuts)]
    return collate(cut_examples, list(range(len(cut_examples))), pad_id, pad_to, min_len)


def collate(examples: list[Example], idx: list[int], pad_id: int, pad_to: int = 1, min_len: int = 1) -> dict[str, torch.Tensor]:
    """Right-pad a micro-batch. pad_to / min_len round the padded length up to a multiple and a floor:
    FlexAttention (E2) wants block-aligned lengths and switches to a decoding kernel below ~128 query
    tokens whose lowering fails under dynamic shapes, so prefix-LM batches use pad_to=128, min_len=256."""
    n = max(len(examples[i].input_ids) for i in idx)
    n = max(n, min_len)
    n = ((n + pad_to - 1) // pad_to) * pad_to
    ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
    attn = torch.zeros((len(idx), n), dtype=torch.long)
    labels = torch.full((len(idx), n), -100, dtype=torch.long)
    prompt_len = torch.zeros(len(idx), dtype=torch.long)
    for row, i in enumerate(idx):
        e = examples[i]
        L = len(e.input_ids)
        ids[row, :L] = torch.from_numpy(e.input_ids.astype(np.int64))
        attn[row, :L] = 1
        labels[row, e.n_prompt:L] = ids[row, e.n_prompt:L]
        prompt_len[row] = e.n_prompt
    return {"input_ids": ids, "attention_mask": attn, "labels": labels, "prompt_len": prompt_len}


def main() -> None:
    """Print decoded examples from a tokenised cache: python -m src.train.data <cache.pt> [--show N] [--first K]"""
    import argparse

    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--show", type=int, default=2)
    ap.add_argument("--first", type=int, default=0, help="index of the first example to show")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B-Base")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    examples, stats = _load_cache(args.cache)
    print(f"{stats}\n")
    for e in examples[args.first:args.first + args.show]:
        print(f"===== {e.id} | variant {e.variant} | prompt {e.n_prompt} tokens | target {e.n_target} tokens =====")
        print(tok.decode(e.input_ids[:e.n_prompt].tolist()))
        print("----- target (loss) -----")
        print(tok.decode(e.input_ids[e.n_prompt:].tolist()), "\n")


if __name__ == "__main__":
    main()
