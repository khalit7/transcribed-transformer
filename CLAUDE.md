# CLAUDE.md

Working agreement for this repository. Read this before making changes.

## Continuing an existing session

Read `README.md`, then `notes.md` if present, followed by the relevant experiment record and implementation docs. The notes are the local research history: later dated decisions supersede earlier ones. Read `CLAUDE.local.md` for their maintenance conventions. The owner explicitly permits private material in gitignored `notes.md` (reaffirmed 2026-09-19); mark it `[PRIVATE]` and never commit or publish the file as-is. This is a specific exception to the working-tree confidentiality rule below, not permission to copy private material into other repository files.

Before acting, check the working tree and current run state; preserve existing edits. After material work, update the notes and relevant experiment record (results, decisions, failures, deferred ideas and session log). Use these existing records for continuity rather than creating a separate handover file. Keep this working agreement synchronised across `AGENTS.md` and `CLAUDE.md`.

## What this project is

Research on models that read a long conversation transcript and write a short structured answer, built by combining encoders and decoders that already exist. The motivating task is compliance question answering over ASR call transcripts. Every trained model is measured against a decoder-only control from its own model family. The run families in scope (the run-name legend in `README.md`, "What has been run so far"): **decoder-only** controls (`e1`; `e1pp` after the adaptation stage), the **T5Gemma 2 pairs as released** (`e4`), **mixed pairs** that join one T5Gemma 2 encoder to a T5Gemma 2 decoder of another size through a fitted linear map (`e4mm`), a released pair whose decoder reads **one pooled vector per transcript line** (`e4pooled`), and a T5Gemma 2 encoder in front of a decoder-only Gemma 3 through **soft tokens** (`e5-soft-tokens`) or **merged attention** (`e5-merged-attention`). Earlier designs are out of scope since 2026-12-08 (the prefix-LM mask flip E2, an encoder-decoder converted from a decoder-only model E3, the hybrids E6); their code, configs and dated records remain.

The task shape: input is a case (one or more diarised ASR transcripts of calls between staff and customers, speaker-labelled turns with no role labels, one turn per line, up to tens of thousands of tokens each). Input also includes a compliance question and explicit definitions of what constitutes each of its possible answers. Output is a triple:

- **answer**: one of the supplied options (e.g. `pass | fail | partial_pass | NA`)
- **evidence**: the set of line numbers supporting that answer. Line numbers refer to the transcript rendered one turn per line as `<n>: <role>: <text>` (1-based `n`, verbatim corpus role); every labeller, the judge, the benchmark and fine-tuning use that exact rendering (see `data/DATASHEET.md`, "Model input format"). Exception, labelled data v2 (owner's decision 2026-11-01): `<n>. <speaker tag>:<utterance>`, corpus turns verbatim with no merging or cleaning, `host_N` / `guest_N` labels, used by the v2 labeller, benchmark and fine-tuning alike
- **summary**: short reasoning for why the answer is correct

Three questions (set 2026-12-08, replacing the framing of 2026-10-28):

1. **Where the parameters go.** For a fixed parameter budget, is a large encoder with a small decoder better than the reverse, and how does either compare with a decoder-only model of the same size?
2. **How to join an encoder to a decoder it was never trained with.** Three joins, each against the decoder on its own: a fitted linear map between T5Gemma 2 parts of different sizes, soft tokens, and merged attention; the last two optionally after an adaptation stage on outside transcript text.
3. **How much of the encoder's output the decoder needs, and what the model costs to serve.** Line pooling, and generation timed against a decoder-only model on the same engine.

The two earlier questions (whether training on transcript-like text helps, and bidirectional attention with the same weights) are out of scope.

Questions must work **zero-shot**: the question text and its answer definitions are model input, not a trained-in label set. A question never seen during training must work.

See `README.md` for the three questions in full and for what has been run so far.

## Hard rules

### Confidentiality

This repository is **public**. The owner works at a company in this domain. Nothing about that employer's internal work enters this repository, ever. Specifically forbidden:

- Production or customer data, in any form, including paraphrased or partial
- Internal model names, architectures, sizes, training recipes or checkpoints
- Customer names, tenant counts, model counts, or any internal metric
- Internal findings, benchmark numbers or evaluation results
- Internal prompt text, taxonomies or question banks

Everything here is built from public datasets and public literature. When describing the motivating problem, describe it generically ("compliance question answering over call transcripts in a regulated domain"), never as a specific employer's system. Run the `confidentiality-check` skill before any commit that touches prose.

If a change would require internal knowledge to justify, it does not belong here.

**Internal source material never enters the working tree, even untracked.** Not in a scratch file, not in a notes file, not "temporarily". An untracked file is one `git add -A` away from public, and it is invisible to the diff that `confidentiality-check` reads, so the one control that would catch it never sees it. Internal reference documents live outside the repository; only their generic, derived conclusions come in, and each one has to survive the justification test above on its own. The `.gitignore` entries for this are a backstop, not the control.

### Dataset licences

Every corpus is assigned to exactly one track, recorded in `data/DATASHEET.md`:

- **Track P (permissive)** — licences allowing commercial use and derivative redistribution. Share-alike licences (CC BY-SA, CDLA-Sharing) qualify for Track P but carry an **SA flag** in the datasheet: anything released that derives from SA-flagged data must carry the share-alike licence forward, and the release must say so.
- **Track NC (non-commercial)** — CC BY-NC, research-only, or unclear. Best data; nothing derived from it is released.

**The tracks govern what leaves this repository, not what a model may see.** The labelled data is released track-filtered (`python -m src.synthesis.export --track p`), and every labeller output that could be published carries its record's track. Training and evaluation are research-only and use every record regardless of track; a training run is never restricted by track. Results are reported once, with the per-corpus slices visible so the contribution of each source can be read off. Adding a corpus without a licence decision is not allowed; use the `add-corpus` skill, which enforces this.

### Data preference hierarchy

The input this project models is **ASR output**: disfluent, full of recognition errors, and systematically unlike written prose. Text that has been cleaned up, or was never spoken, is a substitute for that and is treated as one. Corpus text is preferred in this order, and every `data/DATASHEET.md` entry records which tier it is:

1. **Real ASR output.** Disfluencies, fillers, restarts, misrecognitions, all of it. The target distribution itself. Use directly.
2. **Audio we can run ASR over ourselves.** Produces tier 1. The ASR system used becomes part of the datasheet entry, because different recognisers have different error profiles and mixing them silently is a confound.
3. **Clean written or human-verbatim text.** Only where tiers 1 and 2 are genuinely unavailable *and* the corpus is necessary. Requires the ASR channel model (see `data/SYNTHSHEET.md`) before it is used as training text, and the entry must say why a lower tier was unavoidable.

Human-verbatim transcription is **tier 3, not tier 1**. It is a record of speech, but a transcriber who silently repairs a false start has removed exactly the signal this project exists to model.

A corpus that ships both a human transcript and an ASR transcript is a tier 1 corpus whose human side is **reference data for fitting the channel model**, not training text. Preferring the human side because it is cleaner inverts the whole point.

### Two-model review before the expensive part

No training stage, adaptation stage or benchmark generation starts until the exact tree that will run has been reviewed, read-only and independently, by two models (Codex gpt-6-astra and a Claude Opus agent; since 2026-10-28, with no Codex access, two Claude Opus agents briefed separately, each without sight of the other's findings), every finding fixed or rejected in writing, and the tree hash approved through the `pre-run-review` skill's gate (`.claude/skills/pre-run-review/scripts/gate.py`). Every changed line counts: code under `src/`, configs, tests, queue scripts, the evaluator. Smokes are exempt; they check the fixes. The gate is called by every queue script before every launch; a launch that bypasses it is recorded in the notes as a violation. This exists because a gradient-synchronisation bug in the DDP path ran unreviewed for two weeks and 27 runs (2026-09-28).

**Every code change gets this review, not only those ahead of a run, and the agent starts it unprompted.** Once a change to code, configs, tests, queue scripts or prompt templates is written and its tests pass, launch the two independent reviewers (separately briefed, read-only, neither shown the other's findings nor the author's conclusions) before the change is used to produce data, reported as finished, or committed. Fix or reject every finding in writing (in `notes.md`). The owner should never have to ask for it (owner's instruction, 2026-11-05).

### Results are recorded, never estimated

Never write a number into a README, table, docstring or commit message that did not come from an actual run. If a result is not yet measured, write `TBD`. Do not infer, extrapolate or "reasonably estimate" training metrics, throughput or accuracy. A placeholder is honest; a plausible-looking invented number is not.

The same applies to negative results: if an experiment contradicts a hypothesis in this repo, that gets written up, not buried.

## Data layout

`data/` holds only data; all code lives in `src/`. Three sheets, disjoint jobs, and with the prompt templates (below) they are the only files under `data/` that git tracks:

- `data/DATASHEET.md` — datasets that are **on disk**. Its summary table is the single source of truth for all data.
- `data/SURVEYSHEET.md` — the corpus survey and every acquisition decision, including refusals. A source only earns a DATASHEET row once it is on disk.
- `data/SYNTHSHEET.md` — the recipes for synthetic transcript text (ASR channel model, TTS→ASR) and their QC gates.

Sources are immutable under `data/raw/<dataset>/`, one folder per dataset. Derived artefacts — `data/interim/<name>/{train,val}.jsonl` splits and `data/packed/<stage>/` token streams — are regenerable and not documented in the sheets. Labelled (transcript, question) → (answer, evidence, summary) records live in `data/labelled_data/` (`labelled_data.jsonl` + the derived `questions.jsonl`), generated by `src/synthesis/` (see its README) and described in the DATASHEET's "Labelled data" section; they serve both training and benchmarking (the split is decided downstream by `src/synthesis/split.py`, frozen in `splits.json`, and materialised as `train.jsonl`/`val.jsonl`/`benchmark.jsonl` by `src/synthesis/benchmark.py`), are untracked, and `python -m src.synthesis.export --track p` produces the releasable copy. Labelled data v2 (long SPoRC podcast episodes) has the same layout in `data/labelled_data_v2/`, generated by `src/synthesis_v2/`, also untracked. The transfer dataset for question 1 (ECtHR: a public long-input short-output task with its own gold, used to test whether the answer to where the parameters go holds off the compliance task) is built by `src/preprocessing/ecthr.py` into its own `data/labelled_data/ecthr/{train,val,benchmark}.jsonl` in the same record schema, untracked, never mixed into the compliance data or the pretraining packs; see `data/DATASHEET.md`, "Transfer dataset". Raw corpus data is never committed. **Prompt templates are data, not code**: every prompt a model sees (the trained models' task prompt, the speaker identifier's, the labellers', the judge's) is a file under `data/labelled_data/prompts/` (v1 and the transfer task) or `data/labelled_data_v2/prompts/` (v2), loaded through `src/prompts.py`; these folders are tracked and hashed by the review gate, each has a README naming its files and their callers. The templates hold every prompt's frame; the small per-call fragments (the context line, the tag rule, a question block, the judge's grade fields) and the question banks are still assembled in code (owner's decision, 2026-10-31).

## Code conventions

- **Python 3.11+, managed with `uv`.** Dependencies in `pyproject.toml`, never a bare `pip install` into the environment.
- **Config over code.** Adding a model, dataset or experiment means adding a class or a config and pointing YAML at it. If a change requires editing the training loop to support a new variant, the abstraction is wrong.
- **One canonical schema.** Every corpus's preprocessing module in `src/preprocessing/` emits the same document schema into `data/interim/`. Downstream code never sees a corpus-specific format.
- **Typed and validated.** pydantic for data, type hints throughout, `mypy` and `ruff` clean.
- Tests with `pytest`. Data preprocessing gets a round-trip test against a small fixture; training code gets a single-step smoke test.

## Experiment tracking — wandb

Every training and evaluation run logs to Weights & Biases. There is no second logging path.

- **Projects**: `tt-decoder` (E1, E2), `tt-encdec` (E3, E4, E5-soft-tokens, E5-merged-attention, E6), `tt-pretrain` (continued pretraining, adaptation stages, channel-model fitting).
- **Log the fully resolved config** as the run config, not a path to a YAML. A run must be reproducible from wandb alone.
- **Mandatory tags on every run**: experiment (`e1` to `e4`, `e5-soft-tokens`, `e5-merged-attention`, `e6`), base checkpoint and size. Results tables are generated from the wandb API filtered on these tags, which is what stops written numbers drifting from real ones.
- **Always logged**: loss, learning rate, grad norm, tokens seen, throughput (tokens/s and MFU), per-GPU memory.
- **Evaluation logs to the same run id** as the training job that produced the checkpoint. A checkpoint's quality and its training curve are never separated.
- **Artefacts** (tokenizer, ASR channel-model parameters, benchmark version) versioned as wandb artifacts, so any result traces back to the exact data that produced it.
- `WANDB_API_KEY` comes from the environment and is never committed. Runs use `WANDB_MODE=online` so losses appear live, including unattended runs (owner reaffirmed 2026-09-19). Use offline mode only when explicitly requested; this supersedes the older offline recommendation in the train-run skill.

Alongside wandb, each run gets a directory in `experiments/` recording hypothesis, config, result and verdict, cross-linked to the wandb run id. Use the `log-experiment` skill. wandb holds the metrics; `experiments/` holds the reasoning.

## Hardware

Dual RTX 5090 (Blackwell, sm_120, 32GB each, **no NVLink**, PCIe).

- Requires CUDA 12.8+ and a PyTorch build with sm_120 kernels. FlashAttention 2 supports sm_120; FlashAttention 3 is Hopper-only, so do not reach for it.
- No NVLink means all-gather traffic crosses PCIe. **Prefer DDP.** Use FSDP only where memory genuinely forces it, and measure the throughput cost when you do.
- Long-context training relies on FA2 varlen plus unpadding plus activation checkpointing. Expect small per-GPU batches at long context with gradient accumulation.
- Every long run must checkpoint and resume cleanly. Runs are measured in days on a machine that is also someone's desktop.

## Writing conventions

- **British spelling** throughout (optimise, anonymisation, behaviour, licence as noun).
- **Go easy on em-dashes.** Do not use them as a default connector. Prefer commas, colons, semicolons, or separate sentences.
- Prose should be legible to someone who does not already know this project. Lead with the outcome, not the plumbing.
- Do not oversell. This project's credibility rests on stated limitations being honest.
- Keep the data sheets current when a dataset is added, removed, or re-scoped.
- **Experiment records are written in the owner's first person, as decisions and reasoning.** `experiments/` is public and is read as evidence of the owner's research judgement. Write "I switched to full-parameter training so the arm matches E1", never "Khalid asked for ..." or a quote of what the owner typed in a session ("lets do it", "yes do your recommendation"). State the idea or question in its own words, not as a chat transcript. Do not describe the tooling conversation (which assistant proposed what, which account or subscription paid for a run); record only what a reader needs to reproduce the run.
- **Runs are named, never lettered.** Refer to a run by its slug or by what it is ("the 270M encoder + 4B decoder", `e4mm-270m-enc-4b-dec`), in prose, tables, configs and records alike. Letters or numbers invented for a queue script or a grid ("arm D") mean nothing to a reader and do not enter any file.
- **Two terms, never swapped.** *LLM labelling* is a model answering a question about a transcript (producing answer, evidence, summary); that model is the **labeller**. *LLM-as-a-judge* is a model assessing how good such an answer is; that model is the **judge**. `src/synthesis` labels; a judge is only ever the grader of labels. Do not call a labeller a judge, in code, prompts, docs or notes.

## Git

- Work directly on `main`. No branches unless asked.
- **Commit and push only when explicitly asked.**
- Run `confidentiality-check` before committing prose changes.
- Commit messages describe what changed and why, in the imperative.
