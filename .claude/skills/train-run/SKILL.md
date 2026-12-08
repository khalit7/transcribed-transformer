---
name: train-run
description: Launch a training run on the dual RTX 5090 machine. Use whenever starting, resuming or debugging any training job (continued pretraining, task fine-tuning of any arm, adaptation stages). Covers the config, wandb, checkpointing and Blackwell-specific conventions.
---

# Launching a training run

## Before launching

**Training uses every record regardless of licence track.** The tracks restrict what is released from this repository (the labelled-data export), not what a model may see; training and evaluation are research-only. Do not filter a run by track and do not tag one.

**Check the comparability rules.** Every arm has a decoder-only control (E1) from its own model family under the same recipe: the Gemma 3 decoders are the controls for the T5Gemma 2 pairs (E4, E4-mix-and-match, E4-pooled) and for the arms that put a T5Gemma 2 encoder in front of a decoder-only Gemma 3 (E5-soft-tokens, E5-merged-attention). An arm that goes through an adaptation stage is compared with the decoder given the same stage. Every arm uses the same split and rendering, loss on the answer only with zero prompt loss, and the same sequence length as its control. An arm differs from its control in one thing, the presence of an encoder and how the decoder reads it: a T5Gemma 2 pair as released (E4), an encoder and a decoder of different sizes joined by a fitted linear map (E4-mix-and-match), a decoder that reads one pooled vector per transcript line (E4-pooled), an encoder feeding the decoder's embedding space (E5-soft-tokens), or a decoder-only model reading the encoder through merged attention (E5-merged-attention). If a run needs a second difference to work, that is a finding to record, not a setting to bury. The earlier arms (the prefix-LM mask flip E2, the converted encoder-decoder E3, the hybrids E6) are out of scope since 2026-12-08 (`README.md`, "Three questions"); their code and configs remain, under the same rule.

**Check the config is complete.** Configs are YAML under `configs/`. Adding a model, dataset or experiment means adding a class and pointing a config at it. If launching this run requires editing the training loop, stop: the abstraction is wrong and should be fixed instead.

**Review first.** Run the `pre-run-review` skill: two independent reviewers (which two is set in that skill) review every changed line, the findings are fixed or rejected, and the tree hash is approved; the queue script's `gate.py check` refuses to launch otherwise.

**Smoke first.** Run a handful of steps at the target sequence length before committing to a multi-day job. Under DDP, confirm that a two-rank step reproduces the single-process full-batch gradient (the 2026-09-28 gradient-synchronisation bug would have failed this check). Confirm loss decreases, memory sits where expected, and a checkpoint writes and reloads. Confirm that gradient accumulation gives the same curve as the equivalent single step: completion-only loss with packing is exactly the configuration the per-micro-batch normalisation bug corrupts.

## Hardware

Dual RTX 5090, Blackwell sm_120, 32GB each, **no NVLink**, PCIe.

- CUDA 12.8+ and a PyTorch build with sm_120 kernels. FlashAttention 2 installs from the release wheel for sm_120; **FlashAttention 3 is Hopper-only**, do not reach for it. E2's prefix-LM mask (out of scope since 2026-12-08) cannot be expressed in FlashAttention 2 and ran on FlexAttention.
- **Prefer DDP.** All-gather crosses PCIe without NVLink, so FSDP costs real throughput. Use FSDP only where memory forces it, and record the measured throughput cost when you do. Do not use context parallelism from Accelerate or TRL: it is SDPA-only and forbids packing.
- Long context relies on FA2 varlen plus unpadding plus activation checkpointing, and on chunked or fused cross-entropy: at 32k tokens the logits tensor, not the weights, is what runs out of memory first.
- bf16 mixed precision. This machine is also a desktop, so leave headroom rather than tuning to the last megabyte.

## wandb

Every run logs to wandb. There is no second logging path.

- Projects: `tt-decoder` (E1, E2), `tt-encdec` (E3, E4, E5-soft-tokens, E5-merged-attention, E6), `tt-pretrain` (continued pretraining, adaptation stages, channel-model fitting).
- **Log the fully resolved config**, not a path to a YAML. The run must be reproducible from wandb alone.
- **Mandatory tags**: experiment (`e1` to `e4`, `e5-soft-tokens`, `e5-merged-attention`, `e6`), base checkpoint (the HF id), size. Results tables are meant to be generated from the wandb API filtered on these tags (a target: today each number is read from the run's `results.md`), and an untagged run would be invisible to that pipeline.
- **Always log**: loss, learning rate, grad norm, tokens seen, throughput (tokens/s and MFU), per-GPU memory. Throughput and MFU are how the project's compute estimates become measured facts rather than assumptions.
- Version the tokenizer, ASR channel parameters and dataset build (`splits.json` version) as wandb artifacts so any result traces to the data that produced it (a target: no run logs artifacts yet; the benchmark version is recorded as `bench/gold_version` in the run summary).
- `WANDB_API_KEY` from the environment, never committed.

## Long unattended runs

Continued pretraining and adaptation stages run for days on a shared desktop. Assume interruption.

- `WANDB_MODE=online`, so losses appear live (the owner's standing rule; offline only when explicitly requested).
- Checkpoint on a wall-clock interval, not only on step count, and **verify resume actually works** by killing and resuming once early in the run.
- Resume must restore optimiser state, LR schedule position, data loader position and RNG state. A resume that silently restarts the data order corrupts a matched comparison without any visible error.
- Launch in the background so the session is not held open.

## After the run

Record it with the `log-experiment` skill: hypothesis, config, result, verdict, cross-linked to the wandb run id. wandb holds the metrics, `experiments/` holds the reasoning about them.

Never transcribe a metric from memory into prose. Read it from wandb.
