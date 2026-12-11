# E5-merged-attention on v1: the join measured where its control exists

Pre-registered 2026-12-08: the first four runs before any of them started. Two more were added afterwards, each
before it started: the 270M encoder into Gemma 3 1B that evening, before any run was scored, and the run without the
stage in its final form on 2026-12-09, after the first two runs were scored. One seed per run.

## Why these runs

Merged attention has only been run on labelled data v2. Two things limit what those runs say about the join:

- **The control.** On v2 the decoder-only control did not go through the adaptation stage, so "ahead of its decoder"
  mixes the stage with the encoder.
- **The cell.** v2's held-out cell is twelve questions, and most runs there score at or below always giving the most
  common answer.

v1 has neither limit. Its decoder-only controls went through the same adaptation stage (`e1pp-gemma3-270m`,
`e1pp-gemma3-1b-pt`), the soft-token runs exist at the same sizes after the same stage, and the T5Gemma 2 pairs of the
same sizes are there to read against. So on v1 the three joins of question 2 (`README.md`, "Three questions") can be
compared on one dataset, each against a control that differs from it in the join only.

For the first four runs nothing has to be adapted again. The adaptation-stage exports made for the v2 runs
(`experiments/2026-11-06-e5-merged-attention-pilot/`, `experiments/2026-11-16-e5-merged-attention-1b/`,
`experiments/2026-11-16-e5-merged-attention-mm/`) are the starting points, and the v1 fine-tune configs were written
with them as the source of the v2 configs. The two runs added later need one new map and one new stage between them
(below).

## The runs

Six runs, the fitted start only. The learned start is left out: v2 answered its question (the fitted start ended ahead
on both cells), and its held-out score there was at the floor.

| Order | Run | Encoder into decoder | Config | Starts from |
|---|---|---|---|---|
| 1 | `e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-1b` | 1B into Gemma 3 1B | `configs/e5-merged-attention/t5gemma2-1b-enc-gemma3-1b-fitted.yaml` | `checkpoints/adapt-continuation-corpora-e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-1b/final` |
| 2 | `e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m` | 270M into Gemma 3 270M | `configs/e5-merged-attention/t5gemma2-270m-enc-gemma3-270m-fitted.yaml` | `checkpoints/adapt-continuation-corpora-e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m/final` |
| 3 | `e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-270m` | 1B into Gemma 3 270M | `configs/e5-merged-attention/t5gemma2-1b-enc-gemma3-270m-fitted.yaml` | `checkpoints/adapt-continuation-corpora-e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-270m/final` |
| 4 | `e5-merged-attention-fitted-t5gemma2-4b-enc-gemma3-270m` | 4B into Gemma 3 270M | `configs/e5-merged-attention/t5gemma2-4b-enc-gemma3-270m-fitted.yaml` | `checkpoints/adapt-continuation-corpora-e5-merged-attention-fitted-t5gemma2-4b-enc-gemma3-270m/final` |

The first two are the sizes at which both joins also exist on v2, and they started first (2026-12-08, 20:13). The last
two extend the comparison to larger encoders in front of the small decoder. I first meant to decide on them after
reading the first two. I decided the same evening instead, while the first run was still training and before any score
existed: all four run. On v1 each of the two has its soft-token run and its mixed pair to read against, which v2 does
not offer (soft tokens were never run there at these sizes). They start when the first two have finished.

### Added later: the 270M encoder into Gemma 3 1B, and the 1B encoder into Gemma 3 1B without the stage

| Order | Run | Encoder into decoder | Config | Starts from |
|---|---|---|---|---|
| 5 | `e5-merged-attention-fitted-nostage-t5gemma2-1b-enc-gemma3-1b` | 1B into Gemma 3 1B, no stage | `configs/e5-merged-attention/t5gemma2-1b-enc-gemma3-1b-fitted-nostage.yaml` | the released encoder and decoder and the fitted map `checkpoints/stitch/1b-to-gemma3-1b-layermean-v2.pt`, the map the first run's stage started from |
| 6 | `e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-1b` | 270M into Gemma 3 1B | `configs/e5-merged-attention/t5gemma2-270m-enc-gemma3-1b-fitted.yaml` | `checkpoints/adapt-continuation-corpora-e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-1b/final`, a new adaptation stage (`configs/adapt/continuation-corpora-e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-1b.yaml`) |

Two reasons, one for each run. With the 270M encoder into Gemma 3 1B, every size at which soft tokens were run on v1
after the stage has a merged-attention run beside it. And merged attention has never been trained without the
adaptation stage: the soft-token runs showed that join needs it (in front of Gemma 3 1B it added nothing to the answers
without the stage), and the run without the stage asks the same of merged attention. It is the first run of this record
again, started from the fitted map instead of from what the stage made of that map, so the two differ in the stage only.

The first version of this section had the run without the stage at 270M into Gemma 3 1B. I moved it to 1B into Gemma 3
1B on 2026-12-09, before either had started: that is the size I had meant, its staged twin and both soft-token runs
already exist there, and it needs nothing new. The 270M run without the stage was withdrawn unrun.

Nothing existed for the 270M encoder into Gemma 3 1B, so that run needs two new things. The map is fitted as the other
four were (`src/train/fit_stitch.py --target-layer-mean --one-per-transcript --max-len 16384` on the v2 training
prompts), on CPU because both GPUs were training: held-out explained variance 0.645, the same as the 1B encoder's map
into this decoder. The adaptation stage is the 1B encoder's stage with the 270M encoder and its map in place of the
1B's: the same outside-text sample, cuts, budget and recipe. The stage runs first, through `scripts/queue_v2.sh adapt`;
then the fine-tune without the stage; then the fine-tune from the stage's export.

**How they run.** `scripts/queue_v1.sh run <config>...`: the review gate before every stage, a smoke on the longest
examples, the fine-tune, generation of both transcript variants on both GPUs with a completeness check (38,220 outputs),
then scoring by `src/train/evaluate.py` into the run's own wandb run. The queue pins the v1 build by the hash of
`benchmark.jsonl`, `train.jsonl`, `val.jsonl` and `questions.jsonl`, checks it before each run trains, before its
answers are generated and before it is scored, and refuses any other. The files of each adaptation-stage export are
hashed with the review gate, so a run cannot start from an export other than the reviewed one.

## What each run is compared with

All on v1, gold = teacher, clean variant: answers (macro-F1) / new questions (macro-F1 on the held-out questions with no
reworded twin in training) / evidence F1. Numbers are from each run's `results.md`, as in the root README.

| Encoder into decoder | Decoder alone, after the stage | Soft tokens, after the stage | T5Gemma 2 pair of the same sizes |
|---|---|---|---|
| 1B into Gemma 3 1B | `e1pp-gemma3-1b-pt` 0.707 / 0.507 / 0.628 | `e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-1b` 0.742 / 0.505 / 0.695 | `e4-t5gemma2-1b-1b` 0.795 / 0.686 / 0.724 |
| 270M into Gemma 3 270M | `e1pp-gemma3-270m` 0.528 / 0.359 / 0.400 | `e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-270m` 0.687 / 0.486 / 0.650 | `e4-t5gemma2-270m-270m` 0.731 / 0.540 / 0.670 |
| 1B into Gemma 3 270M | `e1pp-gemma3-270m` 0.528 / 0.359 / 0.400 | `e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-270m` 0.747 / 0.530 / 0.687 | `e4mm-1b-enc-270m-dec` 0.781 / 0.641 / 0.713 |
| 4B into Gemma 3 270M | `e1pp-gemma3-270m` 0.528 / 0.359 / 0.400 | `e5-soft-tokens-pp-t5gemma2-4b-enc-gemma3-270m` 0.790 / 0.657 / 0.710 | `e4mm-4b-enc-270m-dec` 0.803 / 0.683 / 0.725 |

The two added runs, in the same three numbers. The run without the stage is read against the decoder and the soft-token
run that also skipped it, and against its staged twin, the first run of this record:

| Run | Decoder alone | Soft tokens | T5Gemma 2 parts of the same sizes |
|---|---|---|---|
| 270M into Gemma 3 1B, with the stage | `e1pp-gemma3-1b-pt` 0.707 / 0.507 / 0.628 | `e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-1b` 0.721 / 0.500 / 0.668 | `e4mm-270m-enc-1b-dec` 0.742 / 0.565 / 0.677 |
| 1B into Gemma 3 1B, no stage | `e1-gemma3-1b-pt` 0.698 / 0.488 / 0.623 | `e5-soft-tokens-t5gemma2-1b-enc-gemma3-1b` 0.708 / 0.494 / 0.651 | `e4-t5gemma2-1b-1b` 0.795 / 0.686 / 0.724 |

**What is matched.** The fine-tune recipe is the soft-token runs': the same v1 split, one epoch, 32 sequences per step,
learning rate 1e-5 with the map at ten times that, 50 warm-up steps, weight decay 0.1, 8-bit AdamW, every parameter
trained. The adaptation stage is the same outside-text sample, cuts, budget and recipe as the stage behind the controls
and the soft-token runs, with v1's labelled calls excluded.

**What is not.** These are the differences beyond the join itself:

- Attention runs on PyTorch's SDPA, which the merged mask needs, against FlashAttention 2 for the soft-token runs and
  the controls.
- How a step is split into micro-batches. That changes how a step's gradient is accumulated, not which examples the
  step holds. The fine-tunes here use 16,384 tokens per micro-batch (8,192 for the 4B encoder, under FSDP); the
  soft-token fine-tunes use the same except at 1B into Gemma 3 1B (8,192), and the decoder-only controls use 32,768.
  In the adaptation stage, the 1B into Gemma 3 1B export used 16,384 against the soft-token stage's 8,192, and the
  4B-encoder export ran under FSDP at 8,192 against DDP at 16,384 for the Gemma 3 270M control's stage.
- The map's starting point was fitted on v2 training prompts, one per episode, because the exports were made for the v2
  runs. None of the 60 SPoRC episodes in the v1 benchmark is among v2's 4,600 training episodes (checked 2026-12-08).
- The controls and the soft-token runs were generated and scored in September and October. The benchmark file is the
  same one, pinned by its hash.
- For the two added runs: the new adaptation stage uses 16,384 tokens per micro-batch against 8,192 for the soft-token
  stage of the same sizes (as at 1B into Gemma 3 1B). The soft-token run without the stage started from a map fitted on
  v1 training prompts onto the decoder's token embeddings and used 8,192 tokens per micro-batch; the run here starts
  from the map fitted on v2 training prompts onto the decoder's layer inputs, the map its staged twin's stage started
  from, and uses 16,384 as that twin did.

One limit is shared by every v1 run and so does not separate them: answers are generated under a 512-token budget, and
116 of the 20,700 gold answers are longer (the longest 1,573 tokens).

## Predictions

A gap under 0.02 is no difference; a gap of exactly 0.020 counts as a difference. They are informed by the v2 results,
stated here so the reader can discount them accordingly.

- **H1, the join helps its decoder.** Each run is at least 0.02 above its decoder after the stage on answers and on
  evidence. Disconfirmed for a run if either gap is under 0.02.
- **H2, new questions.** Each run is at least 0.02 above its decoder after the stage on new questions. For the 1B
  encoder into Gemma 3 1B this follows v2, where it was the one run clearly ahead of its decoder on held-out questions,
  and goes against soft tokens at the same sizes, which gained nothing here (0.505 against 0.507). For the Gemma 3 270M
  decoder it follows the soft-token runs on v1 and goes against v2's held-out cell. Disconfirmed for a run if the gap is
  under 0.02.
- **H3, level with or ahead of soft tokens.** On answers each run is within 0.02 of the soft-token run of the same
  sizes, or above it; on v2 merged attention was ahead at both matched sizes. Disconfirmed for a run if it is 0.02 or
  more below.
- **H4, short of a pair.** On new questions each run is at least 0.02 below the T5Gemma 2 pair of the same sizes.
  Disconfirmed for a run if it is within 0.02 or above.

H1 to H4 are about the runs that went through the stage. For the 270M encoder into Gemma 3 1B, added later, I predict
H1 on evidence only, plus H3 and H4. Its answers and its new questions against the decoder are reported without a
prediction: soft tokens at these sizes gained 0.014 on answers and nothing on new questions, and nothing else points
either way.

- **H5, merged attention needs the stage too.** Without the stage the 1B encoder into Gemma 3 1B is less than 0.02
  above Gemma 3 1B alone (`e1-gemma3-1b-pt`) on answers and on new questions, as soft tokens were (0.708 / 0.494 against
  0.698 / 0.488); and the run with the stage is at least 0.02 above the run without it on answers. Disconfirmed if the
  run without the stage is 0.02 or more above the decoder alone on either, or if the stage adds less than 0.02. The
  staged run's score (0.781 on answers) was known when this was written for the 1B encoder; the prediction itself is
  the one written for the 270M encoder before any run was scored, moved with the run.

Reported without a prediction: new questions and evidence against the soft-token runs; the messy variant; the same
three numbers under the second labeller's gold; format validity; durations.

## wandb

Project `tt-encdec`; one run per fine-tune, the benchmark scores logged to the same run.

- `e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-1b`: run `726gktl7`, trained 2026-12-08 20:16 to 2026-12-09 01:13,
  scored 02:57.
- `e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m`: run `u9wapigu`, trained 2026-12-09 03:00 to 05:21, scored
  06:36.
- `e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-270m`: run `6vhlxnid`, trained 2026-12-09 06:41 to 11:17, scored
  12:41.
- `e5-merged-attention-fitted-t5gemma2-4b-enc-gemma3-270m`: run `v13l4ms4`, trained 2026-12-09 12:49 to 2026-12-10
  04:04, scored 06:22.
- `e5-merged-attention-fitted-nostage-t5gemma2-1b-enc-gemma3-1b`: run `okix0a6d`, trained 2026-12-10 13:29 to 18:21,
  scored 20:03.
- `e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-1b`: run `pix3wajc`, trained 2026-12-10 20:06 to 22:43, scored
  00:17 on 2026-12-11; its adaptation stage is `tt-pretrain` run `yyyprz7f`,
  trained 2026-12-10 06:25 to 13:20 (4,107 steps, 445.8M tokens, validation loss 4.581 at the start and 1.699 at the
  end).

## Result

Filled in run by run as each is scored. Every number is from the run's `results.md`; v1, gold = teacher, clean variant
unless stated; differences are differences of the rounded numbers.

### 1B into Gemma 3 1B (`e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-1b`)

Fine-tune 4 h 57 min (2,858 steps, 260.6M tokens), validation loss 0.537 at the end. Generation 1 h 43 min; all 20,700
pairs answered in every variant they carry (38,220 outputs); format validity 0.992.

| | Answers | New questions | Evidence |
|---|---|---|---|
| This run | 0.781 | 0.618 | 0.712 |
| Gemma 3 1B alone, after the stage (`e1pp-gemma3-1b-pt`) | 0.707 | 0.507 | 0.628 |
| Soft tokens, after the stage (`e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-1b`) | 0.742 | 0.505 | 0.695 |
| T5Gemma 2 pair (`e4-t5gemma2-1b-1b`) | 0.795 | 0.686 | 0.724 |
| Against the decoder | +0.074 | +0.111 | +0.084 |
| Against soft tokens | +0.039 | +0.113 | +0.017 |
| Against the pair | -0.014 | -0.068 | -0.012 |

For this run: H1 holds (+0.074 on answers, +0.084 on evidence), H2 holds (+0.111), H3 holds (0.039 above soft tokens),
H4 holds (0.068 below the pair on new questions).

Reported without a prediction, in the same order (answers / new questions / evidence):

| | This run | Decoder alone | Soft tokens | Pair |
|---|---|---|---|---|
| Messy variant (20,700 pairs) | 0.749 / 0.596 / 0.668 | 0.684 / 0.508 / 0.584 | 0.718 / 0.511 / 0.655 | 0.761 / 0.666 / 0.679 |
| Second labeller's gold, clean (3,410 pairs) | 0.501 / 0.331 / 0.472 | 0.423 / 0.282 / 0.413 | 0.466 / 0.296 / 0.451 | 0.507 / 0.356 / 0.478 |
| Format validity, clean | 0.992 | 0.974 | 0.989 | 0.994 |

### 270M into Gemma 3 270M (`e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m`)

Fine-tune 2 h 21 min (2,858 steps, 260.6M tokens), validation loss 0.737 at the end. Generation 1 h 14 min; all 38,220
outputs present; format validity 0.980.

| | Answers | New questions | Evidence |
|---|---|---|---|
| This run | 0.699 | 0.455 | 0.642 |
| Gemma 3 270M alone, after the stage (`e1pp-gemma3-270m`) | 0.528 | 0.359 | 0.400 |
| Soft tokens, after the stage (`e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-270m`) | 0.687 | 0.486 | 0.650 |
| T5Gemma 2 pair (`e4-t5gemma2-270m-270m`) | 0.731 | 0.540 | 0.670 |
| Against the decoder | +0.171 | +0.096 | +0.242 |
| Against soft tokens | +0.012 | -0.031 | -0.008 |
| Against the pair | -0.032 | -0.085 | -0.028 |

For this run: H1 holds (+0.171 on answers, +0.242 on evidence), H2 holds (+0.096), H3 holds (0.012 above soft tokens,
inside the threshold, so level), H4 holds (0.085 below the pair on new questions). Not predicted: on new questions
this run is 0.031 below soft tokens, where the 1B run was 0.113 above.

| | This run | Decoder alone | Soft tokens | Pair |
|---|---|---|---|---|
| Messy variant (20,700 pairs) | 0.672 / 0.458 / 0.601 | 0.509 / 0.353 / 0.370 | 0.670 / 0.504 / 0.607 | 0.701 / 0.547 / 0.628 |
| Second labeller's gold, clean (3,410 pairs) | 0.437 / 0.266 / 0.437 | 0.349 / 0.272 / 0.263 | 0.441 / 0.293 / 0.434 | 0.447 / 0.314 / 0.443 |
| Format validity, clean | 0.980 | 0.790 | 0.985 | 0.991 |

Under the second labeller's gold the gain on new questions is not there (0.266 against the decoder's 0.272).

### 1B into Gemma 3 270M (`e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-270m`)

Fine-tune 4 h 36 min (2,858 steps, 260.6M tokens), validation loss 0.698 at the end. Generation 1 h 22 min; all 38,220
outputs present; format validity 0.981.

| | Answers | New questions | Evidence |
|---|---|---|---|
| This run | 0.769 | 0.590 | 0.693 |
| Gemma 3 270M alone, after the stage (`e1pp-gemma3-270m`) | 0.528 | 0.359 | 0.400 |
| Soft tokens, after the stage (`e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-270m`) | 0.747 | 0.530 | 0.687 |
| T5Gemma 2 parts of the same sizes (`e4mm-1b-enc-270m-dec`) | 0.781 | 0.641 | 0.713 |
| Against the decoder | +0.241 | +0.231 | +0.293 |
| Against soft tokens | +0.022 | +0.060 | +0.006 |
| Against the mixed pair | -0.012 | -0.051 | -0.020 |

For this run: H1 holds (+0.241 on answers, +0.293 on evidence), H2 holds (+0.231), H3 holds (0.022 above soft tokens),
H4 holds (0.051 below the mixed pair on new questions). Not predicted: on new questions this run is 0.060 above soft
tokens, the direction of the 1B decoder's run and the opposite of the 270M encoder's with this same decoder.

| | This run | Decoder alone | Soft tokens | Mixed pair |
|---|---|---|---|---|
| Messy variant (20,700 pairs) | 0.736 / 0.590 / 0.650 | 0.509 / 0.353 / 0.370 | 0.727 / 0.528 / 0.642 | 0.750 / 0.634 / 0.668 |
| Second labeller's gold, clean (3,410 pairs) | 0.476 / 0.318 / 0.463 | 0.349 / 0.272 / 0.263 | 0.466 / 0.276 / 0.456 | 0.488 / 0.309 / 0.474 |
| Format validity, clean | 0.981 | 0.790 | 0.985 | 0.992 |

Under the second labeller's gold the order on new questions against the mixed pair is not the headline's: this run is
at 0.318 and the mixed pair at 0.309, a gap inside the 0.02 threshold, where the teacher's gold puts the run 0.051
below.

### 4B into Gemma 3 270M (`e5-merged-attention-fitted-t5gemma2-4b-enc-gemma3-270m`)

Fine-tune 15 h 15 min under FSDP (2,858 steps, 260.6M tokens), validation loss 0.6795 at the end. Generation 2 h
16 min; all 38,220 outputs present; format validity 0.984.

| | Answers | New questions | Evidence |
|---|---|---|---|
| This run | 0.797 | 0.655 | 0.714 |
| Gemma 3 270M alone, after the stage (`e1pp-gemma3-270m`) | 0.528 | 0.359 | 0.400 |
| Soft tokens, after the stage (`e5-soft-tokens-pp-t5gemma2-4b-enc-gemma3-270m`) | 0.790 | 0.657 | 0.710 |
| T5Gemma 2 parts of the same sizes (`e4mm-4b-enc-270m-dec`) | 0.803 | 0.683 | 0.725 |
| Against the decoder | +0.269 | +0.296 | +0.314 |
| Against soft tokens | +0.007 | -0.002 | +0.004 |
| Against the mixed pair | -0.006 | -0.028 | -0.011 |

For this run: H1 holds (+0.269 on answers, +0.314 on evidence), H2 holds (+0.296), H3 holds (0.007 above soft tokens,
inside the threshold, so level), H4 holds (0.028 below the mixed pair on new questions). Not predicted: with this
encoder the two joins are level on all three numbers, so the lead merged attention has over soft tokens on new
questions with the 1B encoder (0.060 into this decoder, 0.113 into Gemma 3 1B) does not grow with the encoder.

| | This run | Decoder alone | Soft tokens | Mixed pair |
|---|---|---|---|---|
| Messy variant (20,700 pairs) | 0.758 / 0.636 / 0.665 | 0.509 / 0.353 / 0.370 | 0.752 / 0.651 / 0.665 | 0.766 / 0.652 / 0.680 |
| Second labeller's gold, clean (3,410 pairs) | 0.511 / 0.350 / 0.477 | 0.349 / 0.272 / 0.263 | 0.508 / 0.350 / 0.464 | 0.516 / 0.370 / 0.473 |
| Format validity, clean | 0.984 | 0.790 | 0.987 | 0.992 |

The second labeller's gold gives the same reading: level with soft tokens (0.350 each on new questions) and 0.020
below the mixed pair.

### 1B into Gemma 3 1B, no stage (`e5-merged-attention-fitted-nostage-t5gemma2-1b-enc-gemma3-1b`)

Fine-tune 4 h 52 min (2,858 steps, 260.6M tokens), validation loss 0.543 at the end against 0.537 for the run with the
stage. Generation 1 h 41 min; all 38,220 outputs present; format validity 0.991.

| | Answers | New questions | Evidence |
|---|---|---|---|
| This run | 0.782 | 0.629 | 0.709 |
| Gemma 3 1B alone, no stage (`e1-gemma3-1b-pt`) | 0.698 | 0.488 | 0.623 |
| Soft tokens, no stage (`e5-soft-tokens-t5gemma2-1b-enc-gemma3-1b`) | 0.708 | 0.494 | 0.651 |
| The same run with the stage (`e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-1b`) | 0.781 | 0.618 | 0.712 |
| T5Gemma 2 pair (`e4-t5gemma2-1b-1b`) | 0.795 | 0.686 | 0.724 |
| Against the decoder | +0.084 | +0.141 | +0.086 |
| Against soft tokens | +0.074 | +0.135 | +0.058 |
| Against the run with the stage | +0.001 | +0.011 | -0.003 |
| Against the pair | -0.013 | -0.057 | -0.015 |

**H5 is disconfirmed, on both halves.** Without the stage the run is 0.084 above Gemma 3 1B alone on answers and 0.141
above it on new questions, where I predicted less than 0.02 on each. And the stage adds nothing: the run with it is
0.001 below this one on answers, 0.011 below on new questions and 0.003 above on evidence, all inside the threshold.
At these sizes merged attention started from the fitted map does not need the adaptation stage, where soft tokens did.
The two runs differ in the stage only, and each is one seed.

Not predicted: this run, with no stage, is also ahead of the soft-token run that went through it
(`e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-1b`, 0.742 / 0.505 / 0.695) by 0.040 on answers and 0.124 on new questions;
evidence is 0.014 higher, inside the threshold. What the stage is worth to each at these sizes, as the same three
numbers with it minus without it: Gemma 3 1B alone +0.009 / +0.019 / +0.005, soft tokens +0.034 / +0.011 / +0.044,
merged attention -0.001 / -0.011 / +0.003.

| | This run | Decoder alone | Soft tokens | With the stage | Pair |
|---|---|---|---|---|---|
| Messy variant (20,700 pairs) | 0.750 / 0.615 / 0.665 | 0.676 / 0.501 / 0.579 | 0.687 / 0.488 / 0.608 | 0.749 / 0.596 / 0.668 | 0.761 / 0.666 / 0.679 |
| Second labeller's gold, clean (3,410 pairs) | 0.497 / 0.319 / 0.477 | 0.425 / 0.284 / 0.410 | 0.428 / 0.275 / 0.425 | 0.501 / 0.331 / 0.472 | 0.507 / 0.356 / 0.478 |
| Format validity, clean | 0.991 | 0.970 | 0.980 | 0.992 | 0.994 |

The messy variant and the second labeller's gold give the same reading: the runs with and without the stage are within
0.02 of each other on every number. The largest gap is 0.019, on new questions in the messy variant, in favour of the
run without the stage.

### 270M into Gemma 3 1B (`e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-1b`)

Fine-tune 2 h 37 min (2,858 steps, 260.6M tokens), validation loss 0.576 at the end. Generation 1 h 33 min; all 38,220
outputs present; format validity 0.991.

| | Answers | New questions | Evidence |
|---|---|---|---|
| This run | 0.724 | 0.546 | 0.664 |
| Gemma 3 1B alone, after the stage (`e1pp-gemma3-1b-pt`) | 0.707 | 0.507 | 0.628 |
| Soft tokens, after the stage (`e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-1b`) | 0.721 | 0.500 | 0.668 |
| T5Gemma 2 parts of the same sizes (`e4mm-270m-enc-1b-dec`) | 0.742 | 0.565 | 0.677 |
| Against the decoder | +0.017 | +0.039 | +0.036 |
| Against soft tokens | +0.003 | +0.046 | -0.004 |
| Against the mixed pair | -0.018 | -0.019 | -0.013 |

For this run I predicted H1 on evidence only, H3 and H4. H1 holds on evidence (+0.036). H3 holds (0.003 above soft
tokens on answers, inside the threshold, so level). **H4 is disconfirmed for this run**: on new questions it is 0.019
below the mixed pair, inside the threshold, where I predicted at least 0.02. The margin is the narrowest the rule
allows, and it is one seed.

Reported without a prediction: against the decoder the answers are 0.017 higher, inside the threshold, and new
questions 0.039 higher, where soft tokens at these sizes gained nothing (0.500 against 0.507). This is the smallest
gain over its decoder of the five runs with the stage.

| | This run | Decoder alone | Soft tokens | Mixed pair |
|---|---|---|---|---|
| Messy variant (20,700 pairs) | 0.696 / 0.536 / 0.620 | 0.684 / 0.508 / 0.584 | 0.701 / 0.506 / 0.625 | 0.713 / 0.565 / 0.637 |
| Second labeller's gold, clean (3,410 pairs) | 0.442 / 0.298 / 0.443 | 0.423 / 0.282 / 0.413 | 0.440 / 0.283 / 0.439 | 0.471 / 0.317 / 0.458 |
| Format validity, clean | 0.991 | 0.974 | 0.987 | 0.986 |

In the messy variant the gap to the mixed pair on new questions is 0.029, a difference by the rule; under the second
labeller's gold it is 0.019 again. Under that gold the gain over the decoder on new questions is 0.016, inside the
threshold.

### All six runs

| Run | Answers / new questions / evidence | Against its decoder | Against soft tokens | Against the T5Gemma 2 parts |
|---|---|---|---|---|
| 1B into Gemma 3 1B | 0.781 / 0.618 / 0.712 | +0.074 / +0.111 / +0.084 | +0.039 / +0.113 / +0.017 | -0.014 / -0.068 / -0.012 |
| 270M into Gemma 3 270M | 0.699 / 0.455 / 0.642 | +0.171 / +0.096 / +0.242 | +0.012 / -0.031 / -0.008 | -0.032 / -0.085 / -0.028 |
| 1B into Gemma 3 270M | 0.769 / 0.590 / 0.693 | +0.241 / +0.231 / +0.293 | +0.022 / +0.060 / +0.006 | -0.012 / -0.051 / -0.020 |
| 4B into Gemma 3 270M | 0.797 / 0.655 / 0.714 | +0.269 / +0.296 / +0.314 | +0.007 / -0.002 / +0.004 | -0.006 / -0.028 / -0.011 |
| 270M into Gemma 3 1B | 0.724 / 0.546 / 0.664 | +0.017 / +0.039 / +0.036 | +0.003 / +0.046 / -0.004 | -0.018 / -0.019 / -0.013 |
| 1B into Gemma 3 1B, no stage | 0.782 / 0.629 / 0.709 | +0.084 / +0.141 / +0.086 | +0.074 / +0.135 / +0.058 | -0.013 / -0.057 / -0.015 |

The run without the stage is compared with the decoder and the soft-token run that also skipped it; the others with
those that went through it.

## Verdict

- **H1, the join helps its decoder: confirmed** for the four runs it was stated for, on answers and on evidence, and
  for the 270M encoder into Gemma 3 1B on evidence, the only half predicted there.
- **H2, new questions: confirmed** for the four runs it was stated for (+0.096 to +0.296). The fifth, not predicted, is
  0.039 ahead.
- **H3, level with or ahead of soft tokens on answers: confirmed** for all five runs with the stage. Merged attention
  is ahead with the 1B encoder (+0.039 and +0.022) and level in the other three.
- **H4, short of the T5Gemma 2 parts on new questions: confirmed for four runs, disconfirmed for one.** The 270M encoder
  into Gemma 3 1B is 0.019 below its mixed pair, inside the threshold.
- **H5, merged attention needs the stage too: disconfirmed.** Without the stage the 1B encoder into Gemma 3 1B is far
  ahead of its decoder, and the stage adds nothing measurable.

What changes:

- The first limit this record set out to remove is removed. Against a decoder that went through the same stage,
  merged attention helps its decoder at every size. The gain is largest where the decoder is weakest (Gemma 3 270M)
  and smallest with the 270M encoder into Gemma 3 1B, where the answers gap is inside the threshold.
- The second is removed in part. v1's held-out cell is larger (31 questions against twelve) and the runs spread over
  it, but predicting each question's most common answer scores 0.582 there. Four of the six runs are above that (0.590
  to 0.655). The two with the 270M encoder are below it (0.455 and 0.546), as are all three decoder-only controls
  (0.359, 0.507 and 0.488).
- Of the two ways to put an encoder in front of a decoder-only Gemma 3, merged attention is the one I would start from.
  It is never behind soft tokens on answers, and on new questions it is ahead at three sizes (+0.113, +0.060, +0.046),
  level at one and behind at one (270M into Gemma 3 270M, -0.031). The lead does not follow encoder size: with the 4B
  encoder the two joins are level on everything.
- "The join needs the adaptation stage" is a finding about soft tokens, not about putting an encoder in front of a
  decoder in general. I carried it over to merged attention and it did not hold at the one size tested. I have not
  measured why. The fitted map hands each layer something close to what it already reads, which may be enough for the
  fine-tune alone; that is a reading, not a result.
- A T5Gemma 2 pair of the same sizes is still the better model on new questions at four sizes out of five, by 0.028 to
  0.085. Merged attention gets a decoder-only Gemma 3 most of the way to a pair; it does not replace one.

Limits: one seed per run, so the gaps near the threshold (the stage's effect, H4 for the last run, the level results
against soft tokens) could move either way; the run without the stage exists at one size and for the fitted start
only; and the differences listed under "What is not" apply throughout.

## Follow-ups

- A second seed for the 1B encoder into Gemma 3 1B with and without the stage. The verdict on the stage rests on two
  single runs 0.001 apart on answers.
- The run without the stage with Gemma 3 270M as the decoder. It is the decoder that gains most from an encoder, and
  neither join has been run into it without the stage.
- The learned start without the stage, to see whether it is the fitted map that makes the stage unnecessary. On v2 the
  learned start was behind the fitted one even with the stage.
- The v2 decoder-only controls after the stage, still not run, so that the v2 merged-attention and soft-token runs
  get the matched control the v1 runs have here.
