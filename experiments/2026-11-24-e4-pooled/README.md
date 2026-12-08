# E4-pooled: the native 1b-1b with its decoder reading one vector per transcript line

Pre-registered 2026-11-24, before the first run started. The record now holds that run (on v2), a second run on v1
(2026-11-25) and the same-engine timing of the decoder-only control; one seed each.

## Why this run

Every encoder-decoder arm so far gives its decoder the encoder's full output: one state per prompt token, up to 16k of
them, and the decoder attends to all of them at every answer token. Most of that length is the transcript, and the
transcript comes in lines. If the encoder has already read each line in the context of the whole transcript, the decoder
may not need each line token by token: one vector per line could carry what the answer needs, and the decoder would
read a memory several times shorter.

The question here is whether that compression costs anything, measured on the native T5Gemma 2 1b-1b. It is the
strongest arm overall on labelled data v2's held-out questions and among the strongest on trained ones
(`e4-t5gemma2-1b-1b-v2`), its decoder already reads the encoder through merged
attention, and pooling the encoder's output changes nothing else about it. If the pooled pair holds the native pair's
level, the decoder's view of a long input can be made much shorter at no cost; if it loses ground, the cells it loses
on say where the token-level detail mattered.

This is the cheaper half of a larger idea. The other half encodes each line on its own, which would also cut the
encoder's cost but takes away the context across lines that many of the v2 questions depend on (who answered whom,
whether a name was taken up). I run this half first because it changes one thing: what the decoder reads.

## The run

`e4pooled-t5gemma2-1b-1b-v2`: `configs/e4/t5gemma2-1b-1b.yaml` unchanged except `model.pool_lines: true`
(`configs/e4/t5gemma2-1b-1b-pooled.yaml`), generated for v2 by `scripts/make_v2_configs.py pooled` into
`configs/v2/e4pooled-t5gemma2-1b-1b-v2.yaml`; its only difference from `configs/v2/e4-t5gemma2-1b-1b-v2.yaml` is that
flag (and the name and tags). Same checkpoint (`google/t5gemma-2-1b-1b`), data (v2 split, 20 questions per episode, seed
0), one epoch of 2,875 steps, batches, learning rate and schedule, DDP, SDPA, val every 575 steps. No adaptation stage,
as the native pair had none.

What pooling does (`src/train/pooled.py`, `src/train/data.py`):

- The encoder reads the whole prompt as in E4.
- Its output states are then pooled. Each transcript line's content (everything after the line's `<n>.`: the speaker
  tag, the utterance and the newline that ends it) is averaged into one vector, placed where the line was.
- Every other prompt token keeps its own state: the instructions, the question, its answer options and definitions, and
  each line's number. The numbers stay token by token so the decoder can still read and copy the evidence line numbers.
- The decoder reads that memory through its own merged attention, unchanged. No new weights.
- Which tokens pool together is read off the prompt's text with the tokenizer's character offsets, by one function that
  training and generation share. On every transcript in the training, validation and benchmark sets (6,000 episodes,
  checked 2026-11-24) the pooled spans are exactly the transcript's lines, one each; training checks this again on
  every example it builds.

How much shorter the memory is, measured 2026-11-24 on every benchmark episode (one prompt each, 1,200 episodes), by
the length band the evaluator reports (the episode's selection stratum):

| Band | Episodes | Prompt tokens (median) | Lines (median) | Memory positions (median) | Prompt ÷ memory (median) |
|---|---|---|---|---|---|
| 0-4k | 300 | 3,772 | 63 | 1,002 | 3.51 |
| 4-8k | 300 | 6,789 | 109 | 1,163 | 5.55 |
| 8-12k | 300 | 10,286 | 207 | 1,630 | 6.26 |
| 12-16k | 300 | 13,777 | 302 | 2,123 | 6.51 |

The compression is 3.5 to 6.5 times, not more, for two reasons, both measured on the same 1,200 benchmark episodes: the
part of the prompt outside the transcript (instructions, question, definitions) keeps its tokens, a median of 775 (499
to 857), and each line keeps a median of 3.2 tokens of its own (its number's digits and the full stop; no token straddles a
span's edge on this data). The training and validation sets give the same picture. Pooling each line's number into its vector as
well would compress further, at the risk of losing the evidence numbers; I keep the numbers so that the evidence metric
measures pooling, not number recovery.

The encoder still reads the full prompt, so I expect training to cost about what the native pair's did and any
saving to be on the decoder side, mostly in generation; both are measured, not predicted. Generation and scoring are the grid's: the 52,800 benchmark pairs, no transcript
cut, 512 answer tokens, the native backend with its encoder batch budget (160,000 tokens), the same evaluator and slices.
Length bands are the episodes' selection strata, as for every other v2 arm, so each band holds the same pairs as the
control's.

## Comparisons

| Read against | Same | Differs | What it answers |
|---|---|---|---|
| `e4-t5gemma2-1b-1b-v2` | checkpoint, data, budget, schedule, lr, batches, encoder input | what the decoder reads: pooled lines against every encoder state | does pooling cost anything, and on which cell |
| `e1-gemma3-1b-pt-v2` (descriptive) | decoder size and family, data, budget | the encoder and the pooling | does the pooled pair still beat the decoder-only control |

## Predictions and what would disconfirm them

Macro-F1 and evidence F1 by length band (0-4k / 4-8k / 8-12k / 12-16k), against `e4-t5gemma2-1b-1b-v2`, read as the grid
reads it: a gap under 0.02 is no difference (a gap of exactly 0.020 counts as a difference). The native pair scored
macro-F1 0.744 / 0.753 / 0.760 / 0.756 on the trained cell and 0.324 / 0.383 / 0.418 / 0.389 on the held-out cell, and
evidence F1 0.753 / 0.717 / 0.679 / 0.642 on the trained cell.

- **H1, no cost on trained questions.** Macro-F1 within 0.02 of the native pair, or above it, in at least three of the
  four bands on the trained cell. Disconfirmed if 0.02 or more below it in two or more bands.
- **H2, a cost on held-out questions.** At least 0.02 below the native pair in at least three of the four bands on the
  held-out cell. Disconfirmed if within 0.02 of it, or above, in two or more bands. My reason: a new question needs the
  decoder to find details it was never trained to look for, and an averaged line keeps less of them than its tokens do.
- **H3, the evidence survives.** Evidence F1 within 0.02 of the native pair, or above it, in at least three of the four
  bands on the trained cell. Disconfirmed if 0.02 or more below it in two or more bands. This tests whether the decoder
  can still point at lines when it reads them pooled, with their numbers kept.

Reported without a prediction: held-out evidence F1; the comparison with E1 1B on both cells; format validity and the
share of outputs at the 512-token cap; whether validation loss is still falling at the end; the memory length the
decoder read on each benchmark pair (logged per output); generation time against the native pair's, both split across the two
GPUs the same way: wall time (2 h 54 min for the native pair) and the two shards' own run times (10,166 s and 10,432 s,
from each shard's log; a resumed shard's log covers only its last segment, which the write-up would say); and training
time against the native pair's (19 h 37 min for the same 2,875 steps).

## How it runs

After two independent reviews of the code and this record, and the gate's approval of the tree, `scripts/queue_v2.sh
run configs/v2/e4pooled-t5gemma2-1b-1b-v2.yaml`: smoke, the build check, training, generation, completion and scoring,
with the gate checked before every stage. Nothing else is queued on the machine. Ran 2026-11-24 11:30 to 2026-11-25 09:20: training 19 h 16 min, generation 2 h 20 min, scoring 5 min.

## wandb

tt-encdec: `84j1ehsy` (fine-tune and benchmark).

## Result

Validation loss 1.905 at step 0, then 0.672 / 0.586 / 0.537 / 0.491 / 0.472 at steps 575 to 2,875, still falling at the
end; the native pair's was 1.683 at step 0 and 0.432 at the end. Format validity 1.000; 6 of 52,800 outputs reached the
512-token cap (the native pair: 2). The decoder read a median of 1,319 memory positions against a median prompt of 8,525
tokens (median ratio 5.2 over the 52,800 benchmark pairs).

Macro-F1 and evidence F1 by band (0-4k / 4-8k / 8-12k / 12-16k):

| Cell | Metric | This run | `e4-t5gemma2-1b-1b-v2` | `e1-gemma3-1b-pt-v2` |
|---|---|---|---|---|
| trained | macro-F1 | 0.715 / 0.731 / 0.742 / 0.742 | 0.744 / 0.753 / 0.760 / 0.756 | 0.621 / 0.626 / 0.658 / 0.645 |
| held-out | macro-F1 | 0.316 / 0.394 / 0.400 / 0.401 | 0.324 / 0.383 / 0.418 / 0.389 | 0.234 / 0.283 / 0.307 / 0.306 |
| trained | evidence F1 | 0.736 / 0.700 / 0.654 / 0.620 | 0.753 / 0.717 / 0.679 / 0.642 | 0.638 / 0.576 / 0.510 / 0.466 |
| held-out | evidence F1 | 0.562 / 0.494 / 0.418 / 0.382 | 0.598 / 0.545 / 0.467 / 0.419 | 0.469 / 0.375 / 0.294 / 0.255 |

- **H1 is disconfirmed, narrowly:** on the trained cell −0.029 / −0.022 / −0.018 / −0.014 against the native pair,
  within 0.02 in two bands where the prediction needed three.
- **H2 is disconfirmed:** the predicted cost on held-out questions did not appear. Within 0.02 of the native pair in
  every band (−0.008 / +0.011 / −0.018 / +0.012).
- **H3 is disconfirmed, narrowly:** trained-cell evidence F1 −0.017 / −0.017 / −0.025 / −0.022, within 0.02 in two bands.
- Without a prediction: held-out evidence F1 is 0.036 to 0.051 below the native pair. Against E1 1B the pooled pair is
  +0.084 to +0.105 on trained macro-F1 and +0.082 to +0.111 on held-out macro-F1.
- Cost: generation took 2 h 20 min of wall time against the native pair's 2 h 54 min, and the two shards ran 8,179 s and
  8,413 s against 10,166 s and 10,432 s (16,592 s against 20,598 s of GPU time, 19% less), with the same batch budget.
  Training took 19 h 16 min against 19 h 37 min, at the same throughput.

## Verdict

Reading one vector per transcript line costs the native pair a little on trained questions (0.014 to 0.029 macro-F1,
0.017 to 0.025 evidence F1) and nothing measurable on answering held-out questions, against my prediction of the
opposite; held-out evidence is where pooling costs most (0.036 to 0.051). So the decoder does not need the transcript
token by token to answer, but pointing at the right lines gets harder. The saving is real but modest at this stage:
19% less generation GPU time with the batch budget unchanged, and none in training, where the encoder's full read
dominates. One seed; differences of 0.01 to 0.03 are at the scale where a second seed could move a band across the 0.02
line.

## Second run: v1 compliance-style data (pre-registered 2026-11-25, after the v2 result above)

The v2 run is one dataset. This run repeats it on the v1 data the README's headline tables come from: public call
corpora, 51 held-out questions, clean and messy variants of the same calls, and a second gold (Opus's labels on a
selected subset).

**The run.** `e4pooled-t5gemma2-1b-1b`: `configs/e4/t5gemma2-1b-1b-pooled.yaml` as it stands, which is
`configs/e4/t5gemma2-1b-1b.yaml` with `model.pool_lines: true`; the resolved configs differ only in that flag, the name
and the tags. Same checkpoint, v1 split, 2,858 steps, recipe, DDP, SDPA; generation of both variants (38,220 outputs)
on the native backend; scoring by `src/train/evaluate.py` as for the control.

**What changed for v1.** The pooling code now also reads v1's `<n>: <role>: <text>` lines (the line-number pattern
accepts `.` or `:`; the line check renders each line with its family's numbering). On every v1 prompt, one per call,
variant and question family (17,364 in all across train, val and benchmark), the pooled spans are exactly the
transcript's lines. The v1 compression is smaller than v2's: on the 1,640 benchmark prompts the decoder reads a median
of 561.5 positions against a median prompt of 2,101.5 tokens (median ratio 3.46; 10th and 90th percentiles 1.65 and 5.25).
The calls are shorter, so the fixed part of the prompt is a larger share.

**The control.** `e4-t5gemma2-1b-1b`, trained 2026-09-28/29 after the training-loop fix, not retrained:
- **Same training data:** today's code rebuilds its training and validation examples with exactly its totals (91,480
  training examples, 252,244,507 prompt and 8,431,962 target tokens; 5,561 validation examples).
- **Same scoring:** today's evaluator reproduces its scores exactly from its September outputs.
- **New answers:** its September answers were already generated on the generation backend patched for BUG-2, but the
  native backend's batching and two-GPU sharding have changed since. So its answers are regenerated with today's code,
  making both arms' generation identical and their generation times comparable (into
  `checkpoints/e4-t5gemma2-1b-1b/eval_regen/`, logged to its wandb run under `bench-regen/`, the original results
  kept). The comparison is against the regenerated answers.
- **For reference, September's scores** (teacher gold, clean): macro-F1 0.795, no-twin held-out macro-F1 0.686,
  evidence F1 0.724.
- **E1 1B** (`e1-gemma3-1b-pt`, descriptive): 0.698 / 0.488 / 0.623.

**Predictions.** Gold = teacher, clean variant, as the README's headline numbers; v1 has no length bands, so each is
one number. A gap under 0.02 is no difference; a gap of exactly 0.020 counts as a difference. They are informed by the
v2 result, which is stated here so the reader can discount them accordingly.

- **H4, no cost on answers.** Macro-F1 within 0.02 of the regenerated control, or above it. Disconfirmed if 0.02 or
  more below.
- **H5, no cost on transfer.** No-twin held-out macro-F1 within 0.02 of the regenerated control, or above it.
  Disconfirmed if 0.02 or more below.
- **H6, a cost on evidence.** Evidence F1 at least 0.02 below the regenerated control. Disconfirmed if within 0.02 or
  above.

Reported without a prediction: the same three under the Opus gold; the messy variant and the clean-to-messy drop
against the control's; format validity; generation time against the regenerated control's, both split across two GPUs
the same way. Validation loss is reported with a caveat: today's validation pads the encoder input (the BUG-2 rule,
added to the validation loss on 2026-10-05) and the control's September validation did not, so the two curves are not
strictly like for like.

**How it runs.** `checkpoints/e4pooled_v1.log`, from a runner outside the repository that mirrors
`scripts/queue_v2.sh`'s stages for one run: the gate before every stage, smoke, training, generation on both GPUs with a
completeness check, scoring. It then regenerates and scores the control's answers.

### wandb (v1 run)

tt-encdec: `m76anrke` (fine-tune and benchmark); the control's regenerated answers logged to its own run `18lyydir` under `bench-regen/`.

### Result (v1 run)

Ran 2026-11-25 14:48 to 22:29: training 4 h 45 min (the control's: 4 h 52 min), generation 1 h 14 min, then the
control's regeneration 1 h 37 min. Every training example passed the pooled line check and the training data matched
the control's exactly. The regenerated control scores the same as its September answers on every teacher-gold number
below and within 0.001 under the Opus gold, so the comparison is against effectively the same control.

| Gold, variant | Metric | E4-pooled | Native 1b-1b (regenerated) | E1 1B |
|---|---|---|---|---|
| teacher, clean | macro-F1 | 0.786 | 0.795 | 0.698 |
| teacher, clean | no-twin held-out macro-F1 | 0.679 | 0.686 | 0.488 |
| teacher, clean | evidence F1 | 0.713 | 0.724 | 0.623 |
| teacher, messy | macro-F1 | 0.753 | 0.761 | |
| teacher, messy | no-twin held-out macro-F1 | 0.648 | 0.666 | |
| teacher, messy | evidence F1 | 0.668 | 0.679 | |
| Opus, clean | macro-F1 | 0.501 | 0.506 | 0.425 |
| Opus, clean | no-twin held-out macro-F1 | 0.353 | 0.356 | 0.284 |
| Opus, clean | evidence F1 | 0.473 | 0.478 | 0.410 |

- **H4 holds:** macro-F1 0.009 below the control.
- **H5 holds:** no-twin held-out macro-F1 0.007 below.
- **H6 is disconfirmed:** evidence F1 is 0.011 below, under the 0.02 the prediction needed. On v1 the evidence cost is
  smaller than on v2.
- Without a prediction:
  - Under the Opus gold the three gaps are 0.005, 0.003 and 0.005.
  - The clean-to-messy drop is the same for both (0.033 against 0.034 on macro-F1).
  - Format validity is 0.993 against 0.994.
- The decoder read a median of 518 memory positions against a median prompt of 2,252 tokens (median ratio 3.92 over
  the 38,220 outputs).
- Generation took 8,766 GPU-seconds (shards 4,424 s and 4,342 s) against the regenerated control's 11,648 (5,845 s and
  5,803 s): 25% less, on the same backend, batching and two-GPU split.
- Validation loss ended at 0.540 against the control's 0.482, with the caveat above: today's validation pads the
  encoder input and September's did not. It does not show in the benchmark, where every gap is under 0.02.

### Verdict (v1 run)

On the v1 data, reading one vector per transcript line costs the native 1b-1b nothing measurable: answers, held-out
transfer and evidence are all within 0.02 of the control, under both golds and on both the clean and the messy
transcripts, while generation uses a quarter less GPU time. That is a cleaner result than on v2, where answers on trained
questions and evidence paid 0.01 to 0.05. The two datasets agree that transfer to new questions survives pooling; they
differ on evidence, which v1's shorter calls (median compression 3.9 against 5.2) may explain. One seed on each.

## Same-engine timing of the decoder-only control (run 2026-11-25)

The cost lines above compare the pooled pair with the native pair, both generated through Hugging Face `generate`. The
decoder-only control, `e1-gemma3-1b-pt-v2`, was generated through vLLM, a different engine that also reuses the
transcript prefix across the 44 questions asked of one episode, so its original generation time (730 s on one GPU for
the 52,800 benchmark pairs) says more about tooling than about the architecture. I regenerated its benchmark answers
twice from the same checkpoint to separate the two (`checkpoints/e1-gemma3-1b-pt-v2/eval_timing/`):

| Run | Engine | Prefix reuse | GPUs | Generation GPU time | Trained / held-out macro-F1 |
|---|---|---|---|---|---|
| Original | vLLM | yes | 1 | 730 s | 0.638 / 0.297 |
| Timing run | vLLM, prefix caching off | no | 1 | 4,061 s | 0.640 / 0.299 |
| Timing run | Hugging Face `generate`, the encoder-decoder runs' length-sorted batching, PyTorch SDPA attention | no | 2 | 17,982 s (8,906 s and 9,076 s) | 0.639 / 0.299 |
| Native 1b-1b | Hugging Face `generate` | no | 2 | 20,598 s | 0.747 / 0.394 |
| Pooled 1b-1b | Hugging Face `generate` | no | 2 | 16,592 s | 0.728 / 0.395 |

The third row is the architecture comparison: same engine, batching and attention kernel as the encoder-decoder rows.
On it the native pair uses 15% more generation GPU time than the 1B decoder and the pooled pair 8% less. The rest of the
gap to the original run is tooling: the engine (17,982 s against 4,061 s) and prefix reuse (4,061 s against 730 s). The
regenerated answers score within 0.002 of the original, so the engine changed the time and not the result. Limits: one
timing per row, batch throughput on this machine and not single-request latency; T5Gemma 2 has no FlashAttention path in
the library version used, and Gemma 3 with FlashAttention under Hugging Face `generate` was not measured.
