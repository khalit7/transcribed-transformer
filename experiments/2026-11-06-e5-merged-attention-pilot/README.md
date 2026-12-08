# E5-merged-attention pilot: can a short adaptation teach a decoder-only model to read an encoder?

Pre-registered 2026-11-06, before either run started; Result and Verdict were added after the runs were scored.

Related: the labelled-data-v2 grid (`experiments/2026-10-31-v2-long-podcast/`), which supplies the controls, the data,
the budget and the scoring; E4-mix-and-match (`experiments/2026-09-23-e4-mix-and-match/`), whose interface this
experiment copies; E5-soft-tokens (`experiments/2026-09-26-e5-soft-tokens-t5gemma2-1b-enc-gemma3-1b/` and its
successors), the other way of putting an encoder in front of Gemma 3.

## What is being tested

T5Gemma 2's decoder is a Gemma 3 decoder that Google adapted, over a large training run, to read an encoder. It reads
the encoder through merged attention: in every layer, local or global, its own key and value projections (and key norm)
run over the encoder's final states, without rotary positions, and those keys sit beside the decoder's own keys in one
softmax. E4 and E4-mix-and-match use that interface as Google trained it.

E5-merged-attention (`src/train/merged.py`) gives a decoder-only Gemma 3 exactly that interface: the T5Gemma 2 text
encoder, one affine stitch (640 -> 640, 410,240 parameters) on its output, and Gemma 3 270M's own `k_proj`, `v_proj` and
`k_norm` in every layer over the stitched states. No attention weights are added. With the same weights it equals
transformers' T5Gemma 2 decoder to 1e-4 (verified on CPU). So against E4 the interface and the reach are identical: every
decoder layer sees the whole encoded transcript, whereas in E1 only the 3 global layers of 18 can reach it from the
answer. What differs from E4 is the decoder's weights and its training history. Gemma 3 has never read encoder keys or
unrotated keys. My adaptation stage is one pass over about 131k outside-text documents (at most about 2B tokens, three
orders of magnitude less than Google's adaptation).

The question: with the interface held identical to E4's, does a short adaptation stage teach a decoder-only model to read
an encoder well enough to beat that decoder on its own?

## Runs

Two starts for the one stitch, each run through the same two stages:

| Run | Stitch at step 0 | Stage 1: adaptation | Stage 2: v2 fine-tune |
|---|---|---|---|
| fitted (main) | ridge fit onto Gemma 3's layer-mean input (below) | `configs/adapt/continuation-corpora-e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m.yaml` | `configs/v2/e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m-v2.yaml` |
| learned (control for the start) | fresh, seeded (seed 0) | `configs/adapt/continuation-corpora-e5-merged-attention-learned-t5gemma2-270m-enc-gemma3-270m.yaml` | `configs/v2/e5-merged-attention-learned-t5gemma2-270m-enc-gemma3-270m-v2.yaml` |

Encoder: the text encoder of `google/t5gemma-2-270m-270m`. Decoder: `google/gemma-3-270m`. One seed.

**Stage 1, adaptation.** The E5-soft-tokens++ adaptation stage on the same pair, unchanged except for the interface: the
continuation objective (the encoder reads the first part of a document, cut at 25 to 75%; the decoder writes up to
2,048 tokens of the rest), on the same outside-text sample (CallCenterEN 88,933, SPoRC 35,000, MeetingBank 1,218,
CourtListener 6,400 documents; the v2 split keeps every SPoRC episode and show this sample reads out of v2 val and
benchmark), one epoch, max 16,384 tokens, lr 1e-5 with the stitch at 10x, AdamW 8-bit, batch 32, SDPA. Every parameter
trains.

**Stage 2, v2 fine-tune.** The grid's recipe for a 270M-decoder arm: the v2 split, 20 questions per episode
(seed 0), one epoch of 2,875 steps of 32, lr 1e-5 with the stitch at 10x, val every 575 steps. The configs are generated
by `scripts/make_v2_configs.py pilot` from `configs/e5-merged-attention/`, so data, budget and val rule cannot drift from
the grid's arms. Generation and scoring are the grid's: the benchmark's 52,800 pairs, no transcript cut, 512 answer
tokens, the same evaluator, probe report and slices.

### Why two starts

At step 0 every decoder layer attends over up to 16,384 encoder keys, and `k_norm` makes them as large as real keys
whatever the stitch outputs. A random stitch therefore floods every layer's attention with uninformative keys from the
first step, which is expected (not measured) to cost the decoder much of what it knows before adaptation can teach it
anything. The fitted start aims to make the encoder states look like Gemma 3's own layer inputs, so the decoder starts
from something it can partly read. The learned start measures whether that matters.

### The fitted stitch

`src/train/fit_stitch.py --target-layer-mean`: one affine map, by ridge regression (lambda 0.01 times the mean diagonal
of the Gram matrix), from the T5Gemma 2 270m encoder's final states onto the average over Gemma 3 270M's 18 layers of
each layer's input-norm output (what that layer's key and value projections read), on the v2 training prompts, one per
episode, up to 16,384 tokens: 3,017,671 fit tokens, 300,389 held-out tokens from other episodes. SHA-256 prefix of
`checkpoints/stitch/270m-to-gemma3-270m-layermean-v2.pt`: `2d27a12f`.

Held-out explained variance (measured 2026-11-06):

| target | fitted map | fitted map at its best scale | identity (no map) | identity at its best scale |
|---|---|---|---|---|
| mean of the 18 layers | 0.683 | 0.683 (scale 1.00) | -18.68 | -0.78 (scale 0.057) |
| each layer on its own | -8.97 to 0.02 (17 of 18 below 0) | -1.55 to 0.07 | -175.8 to -1.12 | -2.61 to -0.31 |

The map fits the average about as well as the E4-mix-and-match stitches fit their targets (1b -> 270m: 0.612 on v2),
and far better than no map. But no single layer is fitted: each layer's input differs from the average in direction
(each layer's input norm has its own gain per channel), not only in size, so a per-layer scale does not repair it (the
best is 0.07; the best scales run from 0.20 to 5.35). At step 0 of the fitted start every layer therefore reads keys
and values unlike its own inputs. I keep the interface exactly as T5Gemma 2's (one stitch feeding every layer), because
that is what makes this experiment comparable with E4, and record the per-layer mismatch as the main risk.

## Comparisons

| Read against | Same | Differs | What it answers |
|---|---|---|---|
| `e1-gemma3-270m-v2` (the grid's 270M decoder-only control) | decoder checkpoint, data, budget, schedule, lr | the encoder and interface; the adaptation stage (including its in-domain podcast text, below) | does the encoder help this decoder |
| `e4-t5gemma2-270m-270m-v2` (grid, stage 1) | encoder, interface, reach, data, budget, schedule, lr | the decoder's weights and training history; my adaptation stage (including its in-domain podcast text) | how much of Google's adaptation my short stage recovers |
| fitted against learned | everything but the stitch's step 0 | the stitch's start | does the start matter once adapted and fine-tuned |

The E1 comparison bundles the adaptation stage with the encoder, since the adapted control (E1++) is parked on v2. On the
compliance data the adaptation stage was worth nothing to Gemma 3 270M alone (E1++ 270M scored as E1 270M), which is the
only evidence I have that the bundle is mostly the encoder; it is not a v2 measurement, and it does not cover the
domain. The adaptation sample includes 35,000 SPoRC podcast episodes, the corpus v2 is built from (the split keeps those
episodes and their shows out of v2 val and benchmark, but the domain is the same). On the compliance data SPoRC was
outside text; on v2 it is in-domain exposure that neither E1 nor E4 gets. It favours the pilot against both: a pilot
win in H1, or a disconfirmation of H2, may be partly domain exposure rather than the encoder or the interface, and I
will say so beside either result. Separating them needs the parked E1++ 270M on v2 (the same adaptation stage on the
decoder alone).

Smaller differences from the arms read against, none expected to matter but all stated:
- against E1 270M: SDPA rather than FlashAttention 2, and 16,384 rather than 32,768 tokens per micro-batch (the loss is
  normalised by each step's supervised tokens across both GPUs, so this changes numerics only, not the gradient);
- against both: the stitch trains at 10x the learning rate (E1 has no stitch; E4 native has none either), and
  generation goes through the merged model's own greedy decoder in the training environment (`generate.py --backend
  merged`) rather than vLLM (E1) or the T5Gemma 2 backend (E4); the decoding settings (greedy, 512 answer tokens, no
  transcript cut) are checked to match when that backend is wired into the queue;
- `keep_checkpoints: 1` (disk only).

## Predictions and what would disconfirm them

The grid's reading rules apply unchanged: headline macro-F1 per band (0-4k / 4-8k / 8-12k / 12-16k) on the trained and
held-out cells, against the in-band majority floor; also accuracy and evidence F1. A gap under 0.02 is no difference,
0.02 to 0.05 provisional (one seed: reported, but not entered into a conclusion until a second seed confirms it), above
0.05 a difference. Every hypothesis below is stated on three readings: the headline; the valid-output reading (format-valid
outputs only), beside each run's format-valid rate; and the headline without the shortcut-prone questions. As in the
grid, a hypothesis that holds only with the shortcut-prone questions is not claimed. "In a band" below always means the
trained cell's macro-F1 in that band, unless a cell is named.

- **P1, step 0 (adaptation).** The fitted start's validation loss at step 0 of adaptation is lower than the learned
  start's. Disconfirmed if it is equal or higher: the fitted map gives the decoder nothing it can read at step 0.
- **P2, end of adaptation.** Both starts finish adaptation with lower validation loss than they began with, and the
  absolute gap between them is smaller than at step 0. Reported, not a hypothesis about the benchmark; if P1 fails, the
  sign of the gap at each point is reported as well.
- **H1, the encoder helps (fitted start against `e1-gemma3-270m-v2`).** The fitted run's macro-F1 is at least 0.02
  above E1 270M's in at least three of the four bands, on the trained cell. Disconfirmed if it is within 0.02 or below
  in two or more bands. Also read on the held-out cell, without a prediction: E1 270M's held-out accuracy is under the
  in-band majority floor in every band.
- **H2, short of E4 (fitted start against `e4-t5gemma2-270m-270m-v2`).** The fitted run scores more than 0.02 below
  the native 270m-270m in every band. Disconfirmed if it is within 0.02 or above in any band: a short adaptation would
  then recover what Google's long one gives, with the interface held fixed (subject to the domain caveat above). The
  two conditions are exact complements. H2 is read only if E4 270m-270m beats E1 270M by at least 0.02 in at least three of the four bands; otherwise
  there is no E4 advantage for the pilot to fall short of, and H2 is reported as not read.
- **H3, the start washes out (fitted against learned).** After both stages the two runs are within 0.02 macro-F1 of
  each other in at least three of the four bands. Disconfirmed if they differ by more than 0.02 in two or more bands
  (the exact complement): the start would then matter beyond adaptation, and the better start is reported.

## Diagnostic: where each layer's attention goes

For the two pilot runs and `e4-t5gemma2-270m-270m-v2`, at the answer's positions on a fixed sample of 64 val prompts
(16 per band, seed 0), the share of each layer's attention mass on encoder keys against the decoder's own keys, reported
per layer and as the local-layer and global-layer means, at three points: step 0 of adaptation (the pilot runs only), the
end of adaptation, and the end of the fine-tune. This shows whether Gemma 3's local layers learn to use the transcript
they can now reach, and how far that is from T5Gemma 2's decoder. The script did not exist when this was
written (it is now `src/train/attn_diag.py`, reviewed before it ran); no prediction is made about its numbers.

## Planned follow-up: the per-layer input-norm variant

Whatever the pilot's result, the next E5-merged-attention run maps the encoder states into Gemma 3's residual stream and
passes them through each layer's own input norm before that layer's key and value projections. That gives every layer
its own per-channel scale at no parameter cost, removing the per-layer mismatch measured above, at the price of a second
difference from T5Gemma 2's interface. It is run from the start that wins H3 (the fitted start if H3 holds), with the
same stages, and read against the pilot's run with the same start. It needs a code change, reviewed before it runs; its
own pre-registration follows the pilot's result.

## How it runs

After the v2 grid's queue ends, on both GPUs, each stage behind the review gate. The grid's queue checks the gate before
every stage over the whole tree (`src/`, `configs/`, tests, prompts, its own script and the config generator), so these
configs and the generator change were reviewed and approved before the queue's next gate check, not only kept away from
the queue's script.

1. Adaptation, fitted start, then learned start (`torchrun --nproc_per_node 2 -m src.train.train <adapt config>`).
   On compliance data the E5-soft-tokens++ adaptation of the same pair took 4 h 39 min; this stage took 5.2 h for each start (Result).
2. The two v2 fine-tunes, generation and scoring through the grid's queue (`scripts/queue_v2.sh run <config>`). The
   queue has no generation backend for this architecture yet; it is added, with `generate.py --backend merged`, after
   the grid's queue stops (the script must not be edited while it runs), and reviewed before the pilot uses it.

## wandb

Adaptation: tt-pretrain `hju0vvrf` (fitted start), `dnivl9x8` (learned start). Fine-tune and evaluation: tt-encdec
`dyab2zmj` (fitted start), `mq7cx5lr` (learned start).

## Result

**Adaptation (both starts, 4,107 steps each, 5.2 h each, 14-15 Nov 2026).** Validation loss on the adaptation corpus:

| step | 0 | 500 | 1,000 | 2,000 | 3,000 | 4,107 |
|---|---|---|---|---|---|---|
| fitted start | 6.296 | 1.990 | 1.951 | 1.896 | 1.880 | 1.873 |
| learned start | 21.669 | 2.003 | 1.973 | 1.942 | 1.927 | 1.921 |

- **P1 holds.** The fitted start begins at 6.30 against the learned start's 21.67. The learned start's randomly
  initialised stitch does not merely give the decoder nothing to read; at step 0 it misleads it.
- **P2 holds.** Both starts end far below where they began, and the gap shrinks from 15.37 to 0.049. The learned start
  catches up within 500 steps; the fitted start stays slightly ahead to the end. Both curves were flat at the end.

**Fine-tune, fitted start** (`e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m-v2`, tt-encdec `dyab2zmj`;
2,875 steps, 11.0 h, no restart; generation 1 h 47 min on both GPUs). Val loss 3.552 / 0.783 / 0.691 / 0.649 / 0.617 /
0.599 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875: still falling 2.9% over the last interval, so flagged (E1 270M
ended at 0.730, E4 270m-270m at 0.515). Overall: format valid 0.998, accuracy 0.724, macro-F1 0.563, evidence F1 0.574.
Trained 0.801 / 0.675, held-out 0.517 / 0.183 (accuracy / macro-F1).

| macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k) | trained | held-out |
|---|---|---|
| E1 270M | 0.365 / 0.419 / 0.453 / 0.445 | 0.181 / 0.227 / 0.246 / 0.254 |
| E4 270m-270m | 0.679 / 0.696 / 0.709 / 0.705 | 0.195 / 0.264 / 0.279 / 0.276 |
| merged attention, fitted start | 0.653 / 0.669 / 0.686 / 0.695 | 0.155 / 0.180 / 0.167 / 0.196 |

- **H1 holds.** Trained +0.288 / +0.250 / +0.233 / +0.250 over E1 270M, a difference in every band: the decoder reads
  the encoder. Held-out (no prediction): -0.026 / -0.047 / -0.079 / -0.058, E1 270M ahead in every band.
- **H2 is disconfirmed, narrowly.** Its precondition holds (E4 270m-270m beats E1 270M by 0.25 to 0.31 on the trained
  cell in every band). Trained -0.026 / -0.027 / -0.023 / -0.010 against E4 270m-270m: more than 0.02 short in three
  bands but within 0.02 at 12-16k, and the prediction needed every band. On held-out questions it trails by 0.040 to
  0.112.
- Mean of the twelve held-out questions' own macro-F1: 0.306, against 0.341 for E1 270M and 0.379 for E4 270m-270m.
- It answers `none` on 73% of held-out pairs (gold 50%; E1 270M 44%, E4 270m-270m 66%) and is right on 0.21 of those
  whose gold is not `none` (E1 270M 0.35, E4 270m-270m 0.28): the strongest `none` bias of any v2 arm. Held-out accuracy
  is under the in-band majority floor in every band (0.685 / 0.544 / 0.429 / 0.411 against 0.714 / 0.565 / 0.502 /
  0.502).
- So far: a short adaptation gets a decoder-only Gemma 3 270M to within about 0.01 to 0.03 of the native encoder-decoder
  on trained questions, but on questions it never saw it is the weakest 270M model of the three.

**Fine-tune, learned start** (`e5-merged-attention-learned-t5gemma2-270m-enc-gemma3-270m-v2`, tt-encdec `mq7cx5lr`;
2,875 steps, 11.0 h, no restart; generation 2 h 55 min on both GPUs). Val loss 4.344 / 1.197 / 1.093 / 0.959 / 0.843 /
0.809 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875: still falling 4.1% over the last interval, so flagged, and above
the fitted start's at every point. Overall: format valid 0.936, accuracy 0.674, macro-F1 0.476, evidence F1 0.484.
Trained 0.755 / 0.607, held-out 0.455 / 0.105 (accuracy / macro-F1). Format validity on held-out questions is 0.831
(fitted start 0.999); 1.8% of all outputs run to the 512-token cap, most as an evidence list counting up line by line
(fitted start 0.2%).

| macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k) | trained | held-out |
|---|---|---|
| merged attention, fitted start | 0.653 / 0.669 / 0.686 / 0.695 | 0.155 / 0.180 / 0.167 / 0.196 |
| merged attention, learned start | 0.584 / 0.598 / 0.619 / 0.621 | 0.072 / 0.104 / 0.108 / 0.105 |

- **H3 is disconfirmed: the start does not wash out.** Fitted minus learned on the trained cell: +0.069 / +0.071 /
  +0.067 / +0.074, more than 0.02 in every band; on held-out questions +0.083 / +0.076 / +0.059 / +0.091. The fitted
  start is the better one. Adaptation had left the two within 0.05 in validation loss; the fine-tune widened that
  rather than closing it. Part of the gap is malformed output, but not all of it: on the valid outputs alone the
  learned start's trained macro-F1 is 0.614 against the fitted start's 0.676.
- The learned start answers `none` on 73% of held-out pairs, as the fitted start does, but is right on only 0.07 of
  those whose gold is not `none` (fitted start 0.21). Held-out macro-F1 sits at the majority floor (0.105 against
  0.102).

**Attention diagnostic** (`src/train/attn_diag.py`; mean share of a decoder layer's attention mass on encoder keys, local /
global layers, 64 val prompts). Fitted start: 0.883 / 0.641 at step 0, 0.156 / 0.169 at the end of adaptation,
0.173 / 0.226 at the end of the v2 fine-tune. Learned start: 0.903 / 0.639, 0.085 / 0.044, 0.130 / 0.048. For
comparison `e4-t5gemma2-270m-270m`: 0.566 / 0.873 as released, 0.610 / 0.882 after its v2 fine-tune.

## Verdict

A short adaptation stage teaches a decoder-only Gemma 3 270M to read a T5Gemma 2 270m encoder through its own
attention: on trained questions the fitted start is 0.23 to 0.29 macro-F1 above E1 270M in every band and 0.01 to
0.03 short of the native T5Gemma 2 270m-270m (H1 holds; H2 disconfirmed narrowly, the gap under 0.02 in one band). It
does not transfer: on held-out questions it is below E1 270M in every band and leans heavily to `none`. The stitch's
start matters beyond adaptation (H3 disconfirmed): the fitted start leads the learned one by about 0.07 in every band
on both cells, so the fitted start is the right one to carry forward, as the 1b run already does. One seed per start,
at 270M, where held-out accuracy sits at or below the majority floor for every model; whether the held-out failure
belongs to the interface or to the size is the question for `experiments/2026-11-16-e5-merged-attention-1b/`.

## Follow-ups

- **The per-layer input-norm variant is deferred, not run next** (2026-11-16), against the plan above. The learned start,
  whose step-0 loss was 21.7 against the fitted start's 6.3, caught up within 500 adaptation steps, so the step-0
  mismatch the variant targets does not look like the bottleneck; on trained questions the fitted run is already within
  0.01 to 0.03 of E4 270m-270m; and the variant does not address the held-out failure. Run next instead: the same
  interface at 1b, `experiments/2026-11-16-e5-merged-attention-1b/`.
