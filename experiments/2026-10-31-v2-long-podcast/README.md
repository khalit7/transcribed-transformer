# Labelled data v2: long podcast episodes, and the capacity grid on them

**Status: labelled (264,000 labels) and split (frozen 2026-11-05); the grid was pre-registered on 2026-11-05 and its
nine arms are trained and scored ("Results", at the end). Everything below the Pilot section was written before the
pilot ran; the pilot's measured results are filled in from the files it writes, never from memory. The sections are in
the order the decisions were made, and later ones supersede earlier ones; "The dataset as used" below states the final
state.**

## The dataset as used (2026-11-05)

- **Episodes:** 6,000 SPoRC podcast episodes (real Whisper ASR with diarisation, as distributed), 1,500 in each of four
  length bands by Gemma 3 tokens of the rendered transcript: `0-4k`, `4-8k`, `8-12k`, `12-16k` (the top band stops at
  14,808 so the longest prompt and its answer fit 16,384). None is a v1 episode or comes from a podcast title v1 used.
- **Rendering:** one corpus turn per line, verbatim, `<n>. <speaker>:<utterance>`, hosts and guests renamed `host_N` /
  `guest_N` by an identifier, other voices keeping their diarisation tag.
- **Questions:** 44, every one asked of every episode in the same words; 32 trained, 12 held out of training as the
  zero-shot cell. No question takes a per-episode argument.
- **Gold:** Claude Opus, one call per episode answering all 44 questions, for train, val and benchmark alike: one gold and
  one circularity statement (every arm is judged against Opus's reading). Opus agreed with itself on 0.914 of answers
  between two runs, the noise floor under every comparison.
- **Split:** 1,150 train / 50 val / 300 benchmark episodes per band (below, "The split").

## Why a second dataset

The compliance benchmark (v1) put the capacity in the encoder. The public transfer datasets I tried could not test
whether that holds when the input is long: ECtHR saturates on its seen articles and its held-out cell is two articles;
SCOTUS is a topic task a bag-of-words solves from its first 500 words; QuALITY is unlearnable at 1B from 2.4k questions
(`experiments/2026-10-28-transfer-grid/`, Setup, scope change). So v2 builds the long-input dataset itself, from real
diarised ASR podcast transcripts (SPoRC), labelled by a stronger labeller than v1's, with a question bank written for
podcasts whose answers depend on the whole episode. v2 is kept apart from v1 in every file (`src/synthesis_v2/`,
`data/labelled_data_v2/`, this record), so the two iterations can be read side by side.

## The dataset

**Pool** (`data/DATASHEET.md`, "Labelled data v2"): 7,000 SPoRC episodes from 6,326 podcasts, none shared with any v1
episode or show, in four length strata by the exact Gemma 3 token count of the rendered transcript: `2-4k`, `4-8k`,
`8-16k` (2,000 each; these fit the 16k training cap) and `16-32k` (1,000, labelled only if a longer-context run is
planned). Filters: 2 to 4 speakers, at least 40 turns, a known duration and at least 90 words per minute (partial
transcripts out), second speaker at least 10% of the words (monologues out), no repetition loops or collapsed lines.
Three strata inside one corpus with one question bank and one labeller is the design point: it isolates the length
effect from the dataset, which comparing ECtHR with compliance could not.

**Rendering** (`src/synthesis_v2/cases.py`): one turn per line, `n: host_1: text`, `n: host_2: text` for the
identified hosts and `n: guest_1: text`, `n: guest_2: text` for the identified guests, each numbered in order of first
appearance, and `n: SPEAKER_NN: text` for any other voice (the pilot ran with every host as `host` and guests as their
tags; changed 2026-10-31, see the labelling method section); consecutive same-speaker fragments merged before numbering (the median pool
episode had 38% of its diarised turns at two words or fewer), bracketed non-speech tokens removed, Whisper repetition
loops collapsed, merged turns over 150 words split at sentence ends. Hosts and guests are identified by Sonnet reading the opening
80 and closing 20 turns and naming every host tag and every guest tag (co-hosted shows are common: SPoRC itself names two or more hosts for
9% of pool episodes and none for 79%); SPoRC's own host label is stored beside the answer as a cross-check where it
exists (it agreed with v1's Sonnet identification on 306 of 349 episodes).

**Gold**: Claude Opus labels train, val and benchmark alike, through the `claude -p` route, so
v2 has one gold and one circularity statement: every arm is judged against Opus's reading of the episode. v1 had a
split gold (local labellers for training, Opus only on adjudicated benchmark pairs).

**Question bank** (`src/synthesis_v2/question_bank.py`, family `podcast`): 37 candidate questions entering the pilot,
of which 10 are proposed as the held-out (zero-shot) cell; my target after the pilot is 30 trained and 10 held
out. Every question pairs two places in the episode (announced against covered, asked against answered, raised against
resolved, disclosed against acknowledged, early against later) or asks a global negative, so the opening or closing
300 words cannot settle it; no question refers to a line range; every term of degree is defined once in a shared
definition block that opens every description; the "never happens" option is always `none`, defined positively;
13 questions are parametrised templates whose argument (a topic phrase paraphrased from the episode's description or
drawn from its body, a proper-noun name, or two of either) is generated per episode and stored on the record. The bank
was written by three independent analyses of the pool and the literature and rewritten by three independent clarity
audits in each of two rounds; the reasoning is in the module docstring and the notes (D66 to D68).

## Pilot

**Purpose.** Replace the bank's estimated answer distributions with measured ones, measure labeller agreement by
stratum before any production label is bought, measure the real cost per call on the `claude -p` route, and decide the
final bank.

**Design.** 120 episodes (`data/labelled_data_v2/pilot_ids.txt`): 40 per in-cap stratum, one per podcast, six per
category. Host identification (Sonnet) and template arguments (Sonnet for the paraphrased topic phrases, extraction
for the names) on those 120; a 5-episode smoke comparing one question per call with seven questions per call under
Sonnet, cache reads and cost read from the CLI's usage block; then one **Opus pass** (the gold) and one **Sonnet pass**
over all 120 episodes and all 37 candidates, seven questions per call, grouped and ordered by a seed.

**Pre-registered rules** (`src/synthesis_v2/pilot_report.py`, D67):

- A question is measurable only when every in-cap stratum holds at least 20 pairs whose question text matches between
  the passes.
- A question is **cut** if Opus-against-Sonnet Cohen's kappa is under 0.40 in any stratum, or Opus answers `none` on
  over 75% of episodes, or one answer on over 90%. Declared rare-event detectors (`clm-01` fact corrected, `dis-02`
  pushback on the host) are exempt from the two skew rules and use raw agreement under 0.80 instead of kappa.
- The **project stops** if the bank-mean kappa in the 8–16k stratum is under 0.40, or more than 0.20 below the 2–4k
  stratum's: labeller consistency would then be a function of length, the confound the dataset exists to measure.
- I spot-check about 100 pilot pairs, weighted to the 8–16k stratum and the held-out lineages, against a
  shared blind spot between the two models.
- Evidence position (share of cited lines in the last third) and cost per episode are reported per question and
  stratum; the shortcut probes (bag-of-words on the first 500 words, question-and-options-only baseline,
  argument-only baseline for templates) need more episodes than 120 and run on the first 1,000 production episodes as
  the gate before any arm trains. (Superseded: the probes as run are the ones in "The grid" below, on the frozen split.)

**Cost before measuring** (estimates, to be replaced): a bare `claude -p` call costs about $0.05 before content on
this route (measured once, 2026-10-30); the pilot is about 120 identification calls, 500 to 700 argument calls, and
1,440 labelling calls over the two passes, so some tens of dollars of overhead plus content.

**Results (measured 2026-10-31, 00:25; `data/labelled_data_v2/pilot/report.md` has the per-question table).**

Run: 117 of the 120 pilot episodes (3 had no identifiable host); 37 candidate questions, 13 of them templates whose
argument existed for 94 to 115 episodes; Opus 4,139 labels in 663 calls, Sonnet 4,139 labels in 664 calls (one call
failed to parse and was refilled on resume), seven questions per call, the same grouping and order for both labellers.
Cost as the CLI reports it: Opus $112.86 ($0.965 per episode, $0.170 per call, $0.027 per label), Sonnet $55.31 ($0.473
per episode); every call showed cache reads (the harness prefix), so content tokens were mostly cache creation. Host
identification cost $6.59 and the arguments $16.51, both Sonnet.

Stop rule: **not triggered**. Bank-mean Opus-against-Sonnet kappa by stratum 0.678 (2–4k), 0.709 (4–8k), 0.671 (8–16k):
labeller consistency does not fall with length on this bank. Over the 23 surviving questions the means are 0.762 /
0.761 / 0.687.

| | Count | Questions |
|---|---|---|
| Survivors | 23 | adv-01, adv-02, adv-03 (HO), adv-04, adv-05, arc-05, clm-01, clm-03, clm-04, cmt-02 (HO), dis-02, ent-01, ent-02, ent-03, ord-02 (HO), qa-01, qa-03, seg-01, top-03 (HO), top-04 (HO), top-05, top-06 (HO), top-07 |
| Cut by agreement (kappa under 0.40 in a stratum) | 7 | arc-01 (also 77% `none`), arc-03 (kappa 0.00 at 8–16k; Opus answered `specific` on 99 of 117), cmt-01, dis-01, dis-03, dis-04, per-01 |
| Cut by skew only (over 75% `none` or over 90% one answer, agreement fine) | 6 | per-02 (88% `none`, kappa 0.78), per-04 (97%), qa-02 (88%, kappa 0.71), qa-05 (75%, kappa 0.76), top-01 (93% `discussed`: the descriptions were accurate), top-02 (94% `none`: the sibling topic is almost always absent) |
| Unmeasurable | 1 | ord-01 (47 episodes had a topic pair; under 20 pairs in a stratum) |

What the pilot says about the bank. The questions that pair two places in the episode through a *rare trigger* (a
deferral, a disagreement, a disclosure, a question turned on the host, a lapse of memory) fail on podcasts not because
labellers disagree but because the trigger is absent in 75 to 97% of episodes: podcasts of 2 to 4 speakers rarely argue,
rarely defer, rarely disclose. The questions that survive are those with a trigger present in most episodes (advice,
recommendations, predictions, sources, alternatives, a question answered or not, the episode's shape) and every
parametrised template except the two topic-presence ones, whose argument generators produced near-constant answers.
The templates are also the most consistent (name first speaker kappa 1.00, topic first speaker 0.96, topic personal
0.93, topic advice 0.87). The `arc-03` callback question collapsed because Opus found a specific callback in nearly every
episode while Sonnet did not: the criterion "a specific thing said earlier" is too easily met in conversation and is not
the long-range test it was meant to be.

Evidence position over the survivors: a mean 0.378 (median 0.36) of cited lines fall in the last third of the episode;
the gold answers `none` on 36% of survivor labels. Empty evidence follows `none` answers (0.0 to 0.58 by question).

Held-out survivors: 6 (adv-03, cmt-02, ord-02, top-03, top-04, top-06), against the target of 10.

**Decision pending my review** of the per-question table and a 100-pair spot check: accept 23 trained plus 6
held out as measured; or author a second small round of template-based questions (the pattern the pilot shows to work)
and pilot them on the same 117 episodes (about $170 for both labellers) to reach the 30/10 target; or relax the 75%
`none` rule for the four skew-only cuts whose agreement is high (per-02, qa-02, qa-05, per-04), which is a change to a
pre-registered rule and would be recorded as one.

**Second pilot (measured 2026-10-31, 12:52; `data/labelled_data_v2/pilot/report_r3.md`).** After the first pilot I removed the
13 cut questions and the unmeasurable one from the bank (they stay listed in the bank file as `REMOVED`, with reasons)
and ran two more candidate rounds, each drafted by an Opus analyst against the first pilot's lessons (common triggers,
two-place relations, templates) and rewritten by three independent clarity audits (two Opus, one Fable, each bounding
trigger rates with regex probes over the pilot transcripts). The 18 unpiloted candidates then went through the same
pilot as before on the 114 pilot episodes the identifier classes as conversations: one Opus and one Sonnet pass, seven
questions per call, the pre-registered rules unchanged.

| | Count | Questions |
|---|---|---|
| Survivors | 17 | adv-06 (HO), adv-08, cos-01 (HO), ent-04 (HO), fam-01, hst-01, med-01 (HO), num-01, num-02, org-01 (HO), per-03 (HO), plc-01 (HO), rep-01 (HO), self-01, top-08, top-09, top-10 |
| Cut by skew | 1 | qa-04 term explained (81% `none`, kappa 0.77) |

Bank-mean Opus-against-Sonnet kappa by stratum 0.729 / 0.770 / 0.741: flat with length again. Cost: Opus $61.99 (2,009
labels, $0.54 per episode), Sonnet $31.18. Closest calls: adv-06 at 74.6% `none`, one episode under the cut line; num-02
at kappa 0.46 to 0.55 per stratum. Strongest: ent-04 (0.98) and fam-01 (0.97), the two questions with the most mechanical
criteria. **The bank is now 40 questions, 26 trained and 14 held out**, which meets the target of at least 25 and 10, so
the candidate loop stops; six further trained candidates drafted and audited for a second batch are kept as a reserve and
were not piloted.

## Labelling method change: Claude Code subagents (D69, 2026-10-31)

After the pilot I moved the gold labelling from headless `claude -p` prompts to Opus running as Claude Code subagents:
one subagent per batch of four episodes of one stratum, each reading its episode packages (the numbered transcript
exactly as the models see it, the instantiated questions with criteria and the shared definitions) and writing one
`labels.json` per episode, which `src/synthesis_v2/agent_label.py` validates and converts to records. The reasoning: a
labeller with file tools can check every mention of a name or topic instead of trusting one pass of attention, and the
harness already carries the cached prefix the session pays for. The limitation, as in v1's 2026-09-29 note: a subagent
runs inside this repository and is told to read only its episode directories; it cannot be prevented from reading more.

**First sample (measured 2026-10-31, 10:50):** 12 pilot episodes (4 per in-cap stratum), 501 labels over the 43
candidates, three subagents. Against the pilot's prompt-Opus labels on the same 429 shared pairs: agreement 0.925
(kappa 0.90); against prompt-Sonnet 0.860 (kappa 0.81); the two prompt passes agree with each other on 0.876 of those
pairs. By stratum the harness-against-prompt-Opus agreement is 0.964 / 0.917 / 0.897. The harness cites fewer evidence
lines per positive answer (2.83 against 4.22). Two things the subagents reported: Grep was not available to them, so the
verification the method was chosen for did not happen (they read the transcripts in full), and the shared definition
"all hosts together count as one speaker", meant for the two counting questions, made them answer `monologue` for
two-host chats and `none` for disagreements between co-hosts. Both are fixed before production: the subagent's brief
loads the search tool; the counting rule is removed rather than scoped (a rule that makes two people one speaker is wrong
for every question, counting included); and the identifier now names guests as well as hosts, so the rendering tells
every participant apart (`host_1`, `host_2`, `guest_1`, `guest_2`; advert voices and clips keep their tags) and the
conversation structure survives. The identifier also classes each recording (conversation, scripted, other): of
the 120 pilot episodes it found 114 conversations, three radio or audio dramas and three private calls, which leave the
set, and 12 episodes with one person split across two diarisation tags (recorded as `same_person`, not yet merged). The
host-only identification is kept beside the new one (`data/labelled_data_v2/speakers/sporc.hosts_only.2026-10-31.jsonl`),
the template arguments were rebuilt against the new labels, and the pilot labels, produced under the old rendering, are
not re-used as gold. The review file is `data/labelled_data_v2/agent/sample12/review.md`.

**Speaker identification over the pool (2026-11-01).** All 6,000 in-cap episodes went through the identifier: 419 from
complete SPoRC metadata (host and guest labels covering every speaker with at least 2% of the words, my
decision), the rest by Sonnet; 5,999 identified, 5,901 conversations, 74 other, 24 scripted, 7 conversations without a
host, so **5,891 buildable conversations** (1,945 / 1,961 / 1,985 by stratum). 3,511 have one host and 2,423 two or more;
4,182 have a guest; 10.8% carry a same-person group. Where SPoRC has host labels, Sonnet's host set agrees with them on
374 of 877 episodes, so the metadata-sourced records follow a different labeller from the rest and are to be spot-checked
before production. Cost $325.56 through `claude -p`. The strata were then topped up to at least 2,000 buildable
conversations each (120 more episodes drawn with a new seed under the same filters and podcast cap, identified for $5.77):
**2,004 / 2,004 / 2,002 buildable conversations**, 6,010 of 6,120 in-cap episodes.

Every prompt in the pipeline is a template file under `data/labelled_data_v2/prompts/` (README there), loaded through
`src/prompts.py`; the v1 and transfer prompts moved likewise to `data/labelled_data/prompts/`. The renderings are
byte-identical to the strings they replaced.

## Rendering and strata revised: no preprocessing, four strata (2026-11-01)

I decided to render every v2 transcript with no preprocessing at all: each line is the corpus turn exactly as SPoRC
distributes it, `n: <speaker tag>: <utterance>`, with no merging of same-speaker fragments, no removal of bracketed
non-speech tokens, no collapsing of repetition loops and no splitting of long turns. This replaces the rendering rules
described under "The dataset" above (the builder in `src/synthesis_v2/cases.py` was changed to match; the old rules survive only in its `clean_turns`). The
input this project models is diarised ASR as it comes out of the recogniser; fragments, stray tokens and loops are part
of that distribution, and every cleaning step is a choice the deployed model would not get to make.

With it I replaced the three length strata by four, assigned on that same unprocessed rendering in Gemma 3 tokens:
`0-4k`, `4-8k`, `8-12k`, `12-16k`, keeping about 6,000 episodes in all and re-bucketing the existing pool before drawing
anything new. Two measurements prompted it. On the merged rendering the old `4-8k` stratum was a narrow band at 4k
(p10 / p50 / p90 3,427 / 4,076 / 4,649 tokens, 44% under 4k), because the pool draw filled it from the `2-4k`
candidates (every episode at most 3,333 words) and merging shrank them; and one `8-16k` stratum mixed episodes a factor
of two apart. Re-bucketed on the raw rendering, the 6,010 buildable conversations fall 2,004 / 2,004 / 1,217 / 785
(raw `SPEAKER_NN` tags; median 3,228 / 4,715 / 9,835 / 13,564 tokens, median 66 / 135 / 193 / 297 lines). Still open:
whether the speaker tag is the raw diarisation tag or the identified `host_N` / `guest_N` label, and the per-stratum
counts, since the top stratum is short.

Line format, decided the same day. The transcript the arms are trained and tested on is
`<line_number>. <speaker tag>:<utterance>`, the speaker tag being the identified `host_N` or `guest_N` (other voices keep
their diarisation tag), e.g. `12. host_1:yeah so that's the thing`. The labeller sees the same format, so evidence line
numbers mean the same thing everywhere in v2; this departs from the `n: role: text` rendering v1 used. I size the strata
on `<line_number>. <SPEAKER_NN>:<utterance>`, the corpus's own tags, so that which stratum an episode falls in does not
depend on the speaker identifier. On that form the 6,010 buildable conversations fall **2,028 / 1,996 / 1,209 / 777**
in `0-4k` / `4-8k` / `8-12k` / `12-16k` (median 3,224 / 4,713 / 9,836 / 13,524 tokens, 66 / 137 / 193 / 296 lines,
longest 15,445).

### The selection (2026-11-01)

I fixed 1,500 episodes per stratum (`src/synthesis_v2/strata.py`), chosen so each stratum reproduces its band rather than
whatever the pool happened to hold. A seeded sample of 3,000 eligible SPoRC episodes per stratum, measured exactly on the
sizing rendering, gives the population's distribution; each stratum is cut into cells (1,000-token sub-bins crossed with
tokens-per-word quintiles, since fragment density is what the old `4-8k` draw was biased on), the 1,500 are allocated to
cells by population share, and each cell is filled from already identified episodes first. The top stratum stops at
14,808 sizing tokens: 16,384 less the end token, one token of slack, the widest prompt frame (874 tokens) and a 700-token
answer allowance, so no training example is dropped for length unless an answer exceeds that allowance. 2,467 new
episodes were drawn and identified (two draws, seeds 11 and 12); the identifier rejected 31 of them.

| Stratum | Episodes | Reused / new | Podcasts | Sizing tokens min / p10 / median / p90 / max | Population median | Share per 1k sub-bin, % (selected / population) | Training tokens median / max | Lines median | Words median | Tokens per word (selected / population) | Speakers 2 / 3 / 4 | Audio minutes median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `0-4k` | 1,500 | 1,282 / 218 | 1,384 | 609 / 1,773 / 3,054 / 3,849 / 3,999 | 3,039 | 1/14/33/52 vs 1/14/33/52 | 2,976 / 3,950 | 65 | 1,877 | 1.58 / 1.58 | 806 / 454 / 239 | 11.3 |
| `4-8k` | 1,500 | 579 / 921 | 1,464 | 4,005 / 4,369 / 6,248 / 7,638 / 7,999 | 6,271 | 19/25/27/29 vs 19/24/27/30 | 6,104 / 7,928 | 106 | 4,053 | 1.46 / 1.46 | 603 / 577 / 320 | 23.9 |
| `8-12k` | 1,500 | 1,197 / 303 | 1,473 | 8,000 / 8,372 / 9,808 / 11,448 / 11,995 | 9,839 | 27/27/24/21 vs 27/27/25/21 | 9,606 / 11,899 | 194 | 6,364 | 1.51 / 1.52 | 434 / 619 / 447 | 36.8 |
| `12-16k` (to 14,808) | 1,500 | 646 / 854 | 1,468 | 12,000 / 12,236 / 13,311 / 14,456 / 14,808 | 13,283 | 39/37/24 vs 39/37/24 | 12,995 / 14,744 | 294 | 8,441 | 1.58 / 1.58 | 294 / 649 / 557 | 47.5 |

6,000 episodes, 3,704 of them reused. In `0-4k` one cell (under 1,000 tokens, fourth density quintile) could not
be filled: the population sample holds a single episode there, from a podcast already at its two-episode cap. I filled
it with a spare from the nearest cell (same length sub-bin, next density quintile; a 962-token episode), marked `fills`
in `selection.jsonl`; the other 5,999 choices are unchanged. The `0-4k` row above was measured before that one
substitution. Every stratum matches its population sample within 35 tokens at
the median, one point per sub-bin and 0.01 tokens per word; the `4-8k` median moved from 4,715 to 6,248. Training
tokens are the transcript in the training rendering (`host_N` / `guest_N` labels), always at most the sizing count.

## No per-episode arguments (2026-11-01)

I removed every question that takes a per-episode argument (a name or topic drawn from the episode and written into the
question, such as "Who first mentions this name in the episode? Name: ..."), with the code and data that produced the
arguments. Every question is now asked of every episode in the same words. The argument machinery (name extraction,
Sonnet topic paraphrases, planted-absent negatives from sibling episodes) was the most fragile part of the pipeline: its
records went stale whenever the rendering or the speaker sets changed, and a planted-absent argument fixes the answer
by construction. The cost is the bank: 14 of the 40 surviving questions were templates (eight trained, six held out),
so the approved bank is **26 questions, 18 trained and 8 held out**, below my target of 30 and 10. Their wording and
argument recipes are kept in `removed_argument_templates.jsonl` beside this record. Argument-free replacements will be
drafted as provisional questions (`questions_provisional.jsonl`) and join the bank only after a pilot; the widest prompt,
and so the 14,808-token ceiling, is unchanged.

## Round four: the bank on the verbatim rendering (2026-11-02)

The earlier pilots ran on merged turns; the bank is now asked of the verbatim corpus lines, where 47% of lines are under
four words. So I re-piloted the 26 approved questions, alongside 26 new argument-free candidates in two rounds (each
drafted by one Opus agent, rewritten by three independent clarity audits, merged under the 874-token prompt budget, and
reviewed before the paid pilot). All three passes used the same 120 episodes, 30 per stratum from the 6,000 selected, one
per podcast, with Opus as gold against Sonnet and the cut rules registered before any result.

| Pass | Questions | Survive | Bank-mean kappa 0-4k / 4-8k / 8-12k / 12-16k |
|---|---|---|---|
| Re-pilot of the approved bank | 26 | 19 | 0.669 / 0.637 / 0.674 / 0.691 |
| Round four candidates | 16 | 15 | 0.796 / 0.766 / 0.720 / 0.721 |
| Round five candidates | 10 | 10 | 0.867 / 0.873 / 0.828 / 0.814 |

The stop rule never fired. The re-pilot is a negative result worth stating: seven questions that passed on merged turns
failed on the verbatim rendering, each by agreement in one stratum. Five need a judgement about intent or a relation
between distant turns (adv-01, arc-05, hst-01, qa-03, and the held-out cmt-02), and the two rare-event detectors (clm-01,
dis-02) lost agreement at 12-16k. Round four lost hyp-01 (kappa 0.29 at 0-4k). The new questions that pass best have a
closed, formal trigger (a name, an abbreviation, a stated age, a named platform, a date) and a mechanical outcome. Two
survivors sit close to the line: per-06 (held out, 12-16k kappa 0.41) and trn-01 (`none` on 73%). Per-question tables are
in `data/labelled_data_v2/pilot/report_r4a.md`, `report_r4b.md` and `report_r5.md`; the pilots cost $323.30 as the CLI
reports it.

The approved bank is **44 questions, 32 trained and 12 held out**, meeting my target of 30 and 10; every held-out question
keeps a trained sibling that tests the same skill over different evidence. A further round of eight drafts was prepared
as a buffer and not piloted, since the target was met.

## Production labelling method: one lean call per episode (2026-11-02)

I replaced the subagent method (above) with the cheapest route that leaves the labels unchanged. The pilot's calls sent
every 7-question batch through Claude Code's full frame, with the transcript and the shared definitions written to a
one-hour cache that was never read back: 84% of the cost was those cache writes. The production route asks all 44
questions of an episode in one `claude -p` call, prints the shared definitions once instead of in every question,
replaces Claude Code's system prompt with one sentence, offers no tools and turns prompt caching off. The model stays
Opus at its default effort, and the questions, rules and transcript rendering are unchanged.

I tested it on 60 pilot episodes (15 per stratum) against the pilot's Opus labels, with a second run of 20 episodes to
measure how much Opus disagrees with itself:

| | 0-4k | 4-8k | 8-12k | 12-16k | All |
|---|---|---|---|---|---|
| Answer agreement, new route vs pilot Opus | 0.942 | 0.926 | 0.900 | 0.894 | 0.916 |
| Answer agreement, new route vs itself (20 episodes) | 0.936 | 0.905 | 0.923 | 0.891 | 0.914 |
| Cost per episode, new route (USD, as the CLI reports it) | 0.230 | 0.273 | 0.299 | 0.320 | 0.281 |
| Cost per episode, pilot route | 1.296 | 1.611 | 1.952 | 2.308 | 1.792 |

The new route moves Opus's answers no more than running Opus twice does, at 6.4 times lower cost; for scale, Sonnet
agreed with Opus at 0.864 on the same items. Cited evidence lines vary more than answers in either route (Jaccard 0.55
against the pilot, 0.72 between two runs of the new route). All 6,000 selected episodes, the 120 pilot episodes among
them, are labelled this way (`scripts/label_v2.sh`, output `data/labelled_data_v2/labelled_data.jsonl`). What I did not
test: a lower thinking effort, which could cut up to about a quarter of the remaining cost but might cost accuracy.

## After the pilot

The approved bank is 44 questions (32 trained, 12 held out; see above) and the labelled set the 6,000 selected episodes
above (1,500 per stratum). Production labelling finished on 2026-11-05: 264,000 labels, none missing, $1,718.72 of
usage on the labels as the CLI reports it ($1,719.59 over all 6,132 calls, failed and retried calls included). The pre-registration of the grid was meant to come before production labelling and did
not; it is written below before any arm trains.

## The split (2026-11-05)

I split by episode into 1,150 train, 50 val and 300 benchmark episodes in every band (4,600 / 200 / 1,200). At 300
episodes per band the 95% half-width of an accuracy difference between two arms is about ±0.01 per band on the trained
questions and about ±0.015 to ±0.02 on the held-out ones (*estimate*: it assumes the two arms disagree on a fifth of
answers). Going to 350 per band would narrow that by about 0.001 to 0.002 at the cost of 200 training episodes, and a
bigger benchmark buys little against Opus's own run-to-run disagreement, so compute goes to seeds before benchmark
size. Val only selects checkpoints.

Val and benchmark episodes are drawn only from episodes connected to nothing a model has trained on or the bank was
written against. Episodes are linked into groups by any of: feed id, normalised show title, episode title with near-equal
duration, a shared full host name, a shared iTunes owner or author name, and shared transcript text (sampled 8-word
passages). Every group of more than one selected episode goes to train, and so does every group touching
(a) the 236 episodes the question bank was drafted, probed and cut against, (b) every SPoRC document the earlier
adaptation stages may have read, replayed exactly from their configs and verified against their cached samples (35,050
documents), or (c) v1's 1,209 labelled SPoRC episodes. Of the 6,000, 575 had been read by an adaptation stage and 2,656
sit in a group with such a document or a v1 episode; all are in train. Without this, about a tenth of the first draft's
benchmark had been read during adaptation, and the same episode or show had reached both train and benchmark under
different feed ids. `src/synthesis_v2/split.py` holds the rules. I checked the frozen split with leak audits written
apart from its own code (other title normalisations, RSS and image URLs, descriptions, another passage hash) and found
no val or benchmark episode connected to a trained-on, design or train show.

The benchmark of each band is the best of 300 seeded draws refined by swaps, matched to the eligible pool on category and
length/density cell, with a floor of min(10, pool count // 2) benchmark episodes for every (question, answer) class.
Against the whole band, its category, cell and per-question answer mixes sit within the spread of a random 300 drawn from
the band. Two leans are by construction and stated rather than corrected:

- It holds no show from a network whose owner name has two or more words and few shows with several episodes: those are
  all connected to something in train. Shows of one-word-owner station networks are not linked, and eight sister shows of
  such networks with different hosts sit in val or benchmark.
- The rare-answer floor over-represents the rarest classes, up to about 2.2 times their share of the eligible pool where the floor binds (a class of one or two
  episodes can show a larger ratio by chance); the
  split report lists each class it inflates by 1.25 times or more. Benchmark class rates are not population rates.

| | Episodes | Label pairs |
|---|---|---|
| train | 4,600 | 147,200 (32 trained questions each) |
| val | 200 | 6,400 |
| benchmark | 1,200 | 52,800: 38,400 trained questions, 14,400 held out |

The held-out questions' labels on train and val episodes (57,600 pairs) are not used. `splits.json` (seed 0) and the
three files are in `data/labelled_data_v2/`; `benchmark_summary.json` records the hashes of the question file and of the
three split files and the `splits.json` they were built from, and training and evaluation refuse files that no longer
match.

## The held-out set after a twin audit (2026-11-05)

Before freezing the split I checked that no held-out question is a variation of a trained one, by reading the questions
and by measuring, over all 264,000 labels, how well each trained question's answer predicts each held-out answer on the
same episode. There was one twin: per-03 ("story answered") is a narrower version of trained
per-05 ("storytellers"). Per-05's answer settles per-03's on 71% of episodes (best-mapping accuracy 0.860 against a 0.624
majority baseline). I moved per-03 to training and held out agr-01 ("agreement stated") in its place, the trained question
least predictable from the rest (the other trained questions add 0.009 over its 0.611 baseline) with the steadiest pilot
agreement of the candidates (kappa 0.85 overall, at least 0.75 in every band). No label changed; still 32 trained and 12
held out.

Two held-out questions share a gate with training: per-06 ("story questioned") answers `none` exactly when trained
per-05 does, and nam-02 ("name taken up") is partly settled by whether any speaker is not a host. The evaluator reports a
`cell=unseen_q_ungated` slice without those gated pairs (per-06 only on episodes with a story, nam-02 only on episodes with
a non-host speaker) beside the full held-out cell. The audit also bounds what the zero-shot cell can claim:
every held-out answer format and many of the shared definitions also occur in trained questions, so it tests new
triggers and relations over definitions and formats the model has seen, not unseen formats.

## The grid (pre-registered 2026-11-05, before any arm trained)

### Question and hypotheses

For a long input and a short structured output, does a separate encoder in front of a decoder help, does it help more
than spending the same parameters on a bigger decoder, and does the answer depend on input length? The compliance
results put the capacity in the encoder; v2 tests that on one corpus, one bank and one labeller across four lengths.

- **H1 (encoder in front of the same decoder).** At every length band, each encoder arm beats its own decoder-only
  control: E5-soft-tokens++ arms beat E1++, and E4 arms beat E1. Read first on E5-soft-tokens++ against E1++, the clean comparison: the decoder
  is the same Gemma 3 checkpoint, after the same adaptation stage. E4 against E1 also changes the decoder's weights
  (T5Gemma 2's decoder is not Gemma 3's), so it is supporting evidence.
- **H2 (encoder size).** Within a decoder size, a larger encoder scores higher: 4b > 1b > 270m encoders in front of the
  270M decoder.
- **H3 (same total size).** An encoder arm beats the decoder-only model of about its total size: the 1b-encoder +
  270M-decoder arms against E1 1B, the 4b-encoder + 270M-decoder arms against E1 4B.
- **H4 (length).** The encoder arms' advantage over their control grows with length: the 12-16k gap exceeds the 0-4k gap.

### Arms, in run order (one seed, seed 0)

| # | Run | Exp | Encoder | Decoder | Read against |
|---|---|---|---|---|---|
| 1 | `e1-gemma3-270m-v2` | E1 | — | Gemma 3 270M | (control) |
| 2 | `e1pp-gemma3-270m-v2` | E1++ | — | Gemma 3 270M, adapted | (control) |
| 3 | `e1-gemma3-1b-pt-v2` | E1 | — | Gemma 3 1B | (control, H3) |
| 4 | `e1-gemma3-4b-pt-v2` | E1 | — | Gemma 3 4B | (control, H3) |
| 5 | `e4-t5gemma2-270m-270m-v2` | E4 | 270m | T5Gemma 2 270m | #1 |
| 6 | `e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-270m-v2` | E5-soft-tokens++ | 270m | Gemma 3 270M | #2 |
| 7 | `e4mm-1b-enc-270m-dec-v2` | E4 | 1b | T5Gemma 2 270m | #1, #3 |
| 8 | `e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-270m-v2` | E5-soft-tokens++ | 1b | Gemma 3 270M | #2, #3 |
| 9 | `e4mm-4b-enc-270m-dec-v2` | E4 | 4b | T5Gemma 2 270m | #1, #4 |
| 10 | `e5-soft-tokens-pp-t5gemma2-4b-enc-gemma3-270m-v2` | E5-soft-tokens++ | 4b | Gemma 3 270M | #2, #4 |
| 11 | `e1pp-gemma3-1b-pt-v2` | E1++ | — | Gemma 3 1B, adapted | (control) |
| 12 | `e4-t5gemma2-1b-1b-v2` | E4 | 1b | T5Gemma 2 1b | #3 |
| 13 | `e4mm-270m-enc-1b-dec-v2` | E4 | 270m | T5Gemma 2 1b | #3 |
| 14 | `e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-1b-v2` | E5-soft-tokens++ | 270m | Gemma 3 1B | #11 |
| 15 | `e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-1b-v2` | E5-soft-tokens++ | 1b | Gemma 3 1B | #11 |
| 16 | `e4mm-270m-enc-4b-dec-v2` | E4 | 270m | T5Gemma 2 4b | #4 |

**Scope change (2026-11-05, before any of these arms trained).** The grid now runs the E1 and E4 arms only, in the
order above without rows 2, 6, 8, 10, 11, 14 and 15: nine arms. The E1++ controls and the E5-soft-tokens++ arms are
parked, to run later from the same generator, while a new experiment, E5-merged-attention (a T5Gemma 2 encoder read by
a decoder-only Gemma 3 through T5Gemma 2's merged attention, the interface E4-mix-and-match uses), is built and piloted;
its pilot is pre-registered separately before it runs. H1, H2 and H4 are read on E4 against E1 until the parked arms run,
with the caveat above that E4 against E1 also changes the decoder's weights; H3 is unaffected.

These are every combination that trains on two 32 GB cards. The native 4b-4b, the 4B E1++, and the E4 / E5-soft-tokens++ arms that
pair a 4b encoder with the 1B decoder or a 1b encoder with the 4B decoder need 80 GB cards and are not in this grid.
The E1++ / E5-soft-tokens++ arms start from the existing adaptation-stage exports (no new adaptation); those read SPoRC text
during adaptation, which is why the split keeps every episode and show they read out of val and benchmark.

### Recipe and budget

Each arm copies its compliance config's recipe and model block unchanged (`configs/v2/`, `scripts/make_v2_configs.py`;
queue `scripts/queue_v2.sh`), except that the four E4-mix-and-match arms start from stitches refitted on v2 (below). Each training episode contributes 20 of its 32 trained questions, a seeded choice fixed
per episode (raised from 8 after arm 1; see "Budget deviation" below): 92,000 examples, one epoch of 2,875 steps of 32,
about as many examples and steps as the v1 compliance runs (91,502 examples, 2,858 steps), though about 3.2 times v1's
tokens (250.1M) since v2 transcripts are longer. Measured at 20 (Gemma 3 tokenizer): 795.1M tokens (791.1M prompt,
4.0M answer), longest example 15,646 tokens, none dropped for length; every trained question on 2,814 to 2,955 episodes.
(At 8: 36,800 examples, 318.0M tokens.) Val keeps all 6,400 pairs, of which the
trainer reads a fixed 512 for the val loss. Generation renders the training prompt, never cuts a transcript (the longest
benchmark prompt is 15,428 tokens) and allows a 512-token answer (the longest in the data is 211).

**Budget check on the first arm.** Arm 1 runs alone first. If its val loss at the last val point is more than 2% below
the one before it, the budget is not enough for the control and I raise it for every arm before arm 2; otherwise the
budget stands. (As first written, at 8 questions with val points at steps 920 and 1,150 and a raise to 16; applied, and
overridden, as "Budget deviation" below records. At 20 questions the val points are every 575 steps and the raise rule is
replaced by my decision on arm 1's retrained result, written to the queue's budget file as the number of
questions per episode; a different number than 20 would mean regenerating every config and retraining arm 1 again.) An arm whose own val loss is
still falling by more than 2% over its last interval is reported with that flag, since its gap to a control may be
undertraining.

**Stitches refitted on v2 (2026-11-05, after arm 1, before any E4-mix-and-match arm trained).** Each mix-and-match arm
starts from an affine stitch fitted by ridge regression from its donor encoder's final states onto the native encoder's
(`src/train/fit_stitch.py`). The compliance fits used compliance prompts up to 8k tokens; I refitted all four on the v2
training prompts, one per episode (so the held-out prompts sit on episodes the fit never saw), up to 16,384 tokens,
with the same fit size (3.0M fit tokens, 0.30M held out) and ridge (0.01), written as `checkpoints/stitch/<pair>-v2.pt`.
Explained variance on held-out tokens (each fit's own held-out set, and both stitches scored on the v2 fit's held-out
set of 300,389 tokens from episodes neither fit saw):

| stitch (donor encoder -> native encoder) | compliance fit, compliance held-out | compliance fit, v2 held-out | v2 fit, v2 held-out |
|---|---|---|---|
| 1b -> 270m | 0.644 | 0.542 | 0.612 |
| 4b -> 270m | 0.621 | 0.506 | 0.583 |
| 270m -> 1b | 0.476 | 0.392 | 0.472 |
| 270m -> 4b | 0.435 | 0.318 | 0.401 |

On v2 text the refitted stitch explains 0.07 to 0.08 more of the native encoder's variance than the compliance one, so
the v2 arms start from the refit. The v2 figures are lower than the compliance fits' own, but that comparison does not
show v2 is harder to map: the compliance fits were not one prompt per transcript (about 29 prompts per transcript), so
their held-out tokens sit mostly on transcripts the fit saw, and corpus and length differ as well. The stitch is only the
starting point and trains with the rest.

Reproduction: each fit is `uv run python -m src.train.fit_stitch --source google/t5gemma-2-<donor> --target
google/t5gemma-2-<native> --train data/labelled_data_v2/train.jsonl --one-per-transcript --max-len 16384 --out
checkpoints/stitch/<pair>-v2.pt` (defaults otherwise: 3,000,000 fit tokens, ridge 0.01, seed 0); the middle column is
`uv run python scripts/stitch_cross_ev.py <pair> google/t5gemma-2-<donor> google/t5gemma-2-<native>`. The stitch files
are not in the repository; their SHA-256 prefixes are `cbd8ed6b` (1b -> 270m), `a06d6d4c` (4b -> 270m), `be59bcf7`
(270m -> 1b) and `9adbf48f` (270m -> 4b), and the grid's queue hashes them with its review gate.

### Measures and how they are read

- **Valid-output reading** (added 2026-11-05, before any arm trained at the final budget): every band and cell is also
  reported on the format-valid outputs (`.../valid_only`: one JSON object, an answer among the options, a sorted valid
  evidence list and a summary). An invalid output scores as wrong everywhere else, so a model that loops more often in
  long episodes looks as if it reads them worse; the two readings together separate the two. Each arm is scored on its
  own valid subset, so this reading compares answer quality where each model completed the format, not on identical
  pairs; it is read beside each arm's format-valid rate, never alone. A hypothesis read on the headline is also stated on
  this reading.
- **Headline:** answer macro-F1 per length band, on the trained-question cell and on the held-out cell, each read
  against its control in the same band and against the band's own majority-answer floor
  (`band=<b>/cell=<c>/floor=majority_answer_in_band`; in-sample majorities, as the global floor). Also accuracy and
  evidence F1. The held-out cell is also read as `cell=unseen_q_ungated`.
- **Noise floor:** Opus agreed with itself on 0.914 of answers (0.936 / 0.905 / 0.923 / 0.891 by band), and one seed
  per arm leaves run-to-run variance unmeasured (on ECtHR it exceeded the differences between architectures). So a gap
  under 0.02 macro-F1 in a band is read as no difference; a gap of 0.02 to 0.05 as provisional, to be confirmed by a
  second seed before it enters a conclusion; above 0.05 as a difference.
- **H1, H2, H3** hold in a band if the gaps they predict are at least 0.02 there; each is reported band by band, with
  the number of bands it holds in.
- **H4** holds if an encoder arm's gap over its control at 12-16k exceeds its gap at 0-4k by at least 0.02, and the
  four bands are ordered the same way or within 0.02 of it.
- **What would refute the compliance finding:** E5-soft-tokens++ arms within 0.02 of E1++ in every band, or below it.

### Checks run before any arm trains, and their rules

- **Shortcut probes**, on the frozen split (`src/synthesis_v2/probes.py`): for each question, (a) its majority answer;
  (b) a classifier on the speaker structure alone (number of hosts, guests and other speakers, and the band), which
  reads no transcript content; (c) a bag-of-words classifier on the first 500 words of the transcript, a
  partial-reading baseline. Each classifier is trained on the train episodes, scored on the benchmark episodes per band,
  and compared with the same classifier trained on shuffled labels (mean of five shuffles). A question is
  **shortcut-prone** in a band if the speaker-structure probe beats its null by at least 0.15 macro-F1 there and is at
  least as accurate as the majority answer. Shortcut-prone questions stay in the benchmark; every headline number is also
  reported without them, and a hypothesis that holds only with them is not claimed. The opening-words probe is reported
  but excludes nothing.
- **Evidence-position audit** of the gold: where cited lines fall in the episode (first, middle, last third), per band
  and question. If at 12-16k the middle third holds under half the share of cited lines that the first third holds,
  while at 0-4k it does not, I read that as the labeller under-reading the middle of long episodes, and state it beside
  every 12-16k number.

**Budget deviation (2026-11-05).** Arm 1 ran first at 8 questions per episode (`e1-gemma3-270m-v2`, wandb
tt-decoder `fgyupvvm`; 50 min training, 1,150 steps, 107k tokens/s; generation 9.4 min). Its val loss fell from 0.832 to
0.822 over the last interval (step 920 to 1,150), 1.2%, so the pre-registered 2% rule read "keep". I raised the budget
to 20 questions per episode anyway, overriding the rule, for three measured reasons: the cosine schedule ends at a tenth
of the peak learning rate, so the flattening is partly the schedule; on the benchmark the model scored accuracy 0.443
against the majority answer's 0.549 (macro-F1 0.328 against 0.217); and 6,088 of its 52,800 outputs (11.5%) ran to
the 512-token cap, 5,886 of them enumerating line numbers as evidence without reaching an answer and 202 looping in the
summary after one, rising with length (5%, 8%, 13%, 20% of outputs by band), which would make the length comparison measure looping as much as reading. 20 questions per
episode gives about v1's number of examples and steps. Every arm, arm 1 included, trains at 20; the run at 8 is kept as
a record (`checkpoints/_archive/e1-gemma3-270m-v2-q8/`, its wandb run tagged `superseded-q8`) and is not part of the
grid; results tables filter on the `v2-q20` tag. The decision came after one
control's result and before any encoder arm trained, so it cannot favour an architecture.

**Revision before any arm trained (2026-11-05).** The rule as first written compared the best probe with the
constant majority answer, by macro-F1. A check of the rule ran it on the frozen split and it flagged 138 of the 176
(question, band) pairs. It could not tell a shortcut from an artefact: a constant answer's macro-F1 is capped near one
over the number of options, so a class-balanced classifier clears a 0.15 margin with little information (an uninformed
guesser cleared it on 17 pairs); and the first 500 words are about a quarter of a 0-4k episode, real content rather
than a shortcut. I replaced the comparison with a shuffled-label null and limited the exclusion to the probe that reads
no transcript content, as above; I had seen the old rule's count but no result of the revised rule. The same check
showed the evidence-position rule does not fire (middle third 0.326 of cited lines at 0-4k, 0.312 at 12-16k; first third
0.369 and 0.396), so that outcome was known before this revision and is unchanged by it. Two limits of the revised rule, stated rather than tuned away once its output was seen: the classifier is fitted
once, so a flag within a few hundredths of the 0.15 margin could be fit noise; and the speaker-structure probe counts
the voices the identifier left as diarisation tags, which grows with length, so a flag can reflect the identifier's
behaviour as much as the question. The model reads the same tags, so a flagged pair is still one it could answer
without reading the content.

Results: in the next section, added as each arm was scored.

## Results

Arms are added as they are scored. Headline gold is the Opus labeller's; every number below is from the run's
`eval/benchmark/results.md` and its wandb run.

**`e1-gemma3-270m-v2` at 20 questions per episode** (tt-decoder `rikhj1a8`; 2,875 steps; resumed once from
step 692 after a GPU driver hang). Val loss 2.537 / 0.881 / 0.801 / 0.769 / 0.743 / 0.730 at steps 0 / 575 / 1,150 /
1,725 / 2,300 / 2,875: still falling 1.7% over the last interval, under the 2% flag. On the benchmark (52,800 pairs),
against the same model at 8 questions per episode and the majority answer:

| | at 8 | at 20 | majority answer |
|---|---|---|---|
| format valid | 0.881 | 0.964 | |
| accuracy | 0.443 | 0.580 | 0.549 |
| macro-F1 | 0.328 | 0.394 | 0.217 |
| evidence F1 | 0.145 | 0.302 | 0.260 |
| outputs at the 512-token cap | 11.5% | 3.2% | |

By band (0-4k / 4-8k / 8-12k / 12-16k) at 20: accuracy 0.675 / 0.591 / 0.540 / 0.516 against in-band majority floors
0.652 / 0.581 / 0.531 / 0.534, macro-F1 0.322 / 0.375 / 0.402 / 0.397 against 0.144 / 0.224 / 0.305 / 0.316; capped
outputs 1.3% / 1.8% / 3.6% / 6.0%. Trained questions: accuracy 0.621, macro-F1 0.441. Held-out questions: accuracy 0.473,
macro-F1 0.247 (0.240 at 8), with accuracy under the in-band majority floor in every band (0.640 / 0.497 / 0.391 / 0.363
against 0.714 / 0.565 / 0.502 / 0.502) and macro-F1 above it. On format-valid outputs only: trained 0.644 / 0.453,
held-out 0.485 / 0.249 (accuracy / macro-F1). The extra budget mostly bought format and trained-question performance;
held-out questions barely moved. I kept the
budget at 20 for every arm.

**`e1-gemma3-1b-pt-v2`** (tt-decoder `nk70hf7l`; 2,875 steps, no restart). Val loss 2.060 / 0.697 / 0.625 /
0.588 / 0.561 / 0.552 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875: still falling 1.6% over the last interval,
under the 2% flag. On the benchmark (52,800 pairs), against the 270M decoder and the majority answer:

| | 270M | 1B | majority answer |
|---|---|---|---|
| format valid | 0.964 | 0.994 | |
| accuracy | 0.580 | 0.706 | 0.549 |
| macro-F1 | 0.394 | 0.547 | 0.217 |
| evidence F1 | 0.302 | 0.493 | 0.260 |
| outputs at the 512-token cap | 3.2% | 0.6% | |

By band (0-4k / 4-8k / 8-12k / 12-16k): accuracy 0.781 / 0.711 / 0.674 / 0.656 against in-band majority floors
0.652 / 0.581 / 0.531 / 0.534, macro-F1 0.521 / 0.536 / 0.562 / 0.552 against 0.144 / 0.224 / 0.305 / 0.316; above
both floors in every band. Trained questions: accuracy 0.765, macro-F1 0.638. Held-out questions: accuracy 0.548,
macro-F1 0.297; accuracy is still under the in-band majority floor in every band (0.690 / 0.559 / 0.484 / 0.458
against 0.714 / 0.565 / 0.502 / 0.502), though closer to it than the 270M decoder, and macro-F1 is above it. On
format-valid outputs only: trained 0.770 / 0.641, held-out 0.550 / 0.298 (accuracy / macro-F1). The larger decoder
gains on every slice, most on trained questions; held-out questions remain the weak cell.

**`e1-gemma3-4b-pt-v2`** (tt-decoder `ifk711no`; 2,875 steps, FSDP, no restart). Val loss 1.495 / 0.548 / 0.497 /
0.461 / 0.434 / 0.425 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875: still falling 2.1% over the last interval, just
over the 2% flag, so its gaps to the other arms may include some undertraining. On the benchmark (52,800 pairs), against
the smaller decoders and the majority answer:

| | 270M | 1B | 4B | majority answer |
|---|---|---|---|---|
| format valid | 0.964 | 0.994 | 1.000 | |
| accuracy | 0.580 | 0.706 | 0.775 | 0.549 |
| macro-F1 | 0.394 | 0.547 | 0.644 | 0.217 |
| evidence F1 | 0.302 | 0.493 | 0.627 | 0.260 |
| outputs at the 512-token cap | 3.2% | 0.6% | 0 | |

Format valid is 52,787 of 52,800. By band (0-4k / 4-8k / 8-12k / 12-16k): accuracy 0.834 / 0.787 / 0.743 / 0.735 against
in-band majority floors 0.652 / 0.581 / 0.531 / 0.534, macro-F1 0.623 / 0.646 / 0.654 / 0.653 against 0.144 / 0.224 /
0.305 / 0.316. Trained questions: accuracy 0.839, macro-F1 0.732. Held-out questions: accuracy 0.605, macro-F1 0.383,
and for the first time accuracy is above the in-band majority floor in every band (0.737 / 0.623 / 0.539 / 0.520
against 0.714 / 0.565 / 0.502 / 0.502), though by only 0.02 to 0.06. The valid-output reading equals the headline to three
decimals (trained 0.839 / 0.732, held-out 0.605 / 0.383). Accuracy falls with length (0.834 at 0-4k to 0.735 at 12-16k)
while macro-F1 does not, as for the smaller decoders; the in-band floors fall the same way, so the margin over the floor
is about 0.18 to 0.21 in every band. Scaling the decoder from 270M to 1B to 4B gains on every slice; the 4B's held-out
macro-F1 (0.383) is still about half its trained one (0.732).

**`e4-t5gemma2-270m-270m-v2`** (tt-encdec `dxbnv4sx`; 2,875 steps, no restart). Val loss 2.186 / 0.672 / 0.602 /
0.558 / 0.528 / 0.515 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875: still falling 2.5% over the last interval, over
the 2% flag. Every E1 arm was also still falling (1.6% to 2.1%), so the flag marks a model a little further from flat,
not the only undertrained one. On the benchmark (52,800 pairs):

| | E1 270M | E1 1B | E1 4B | E4 270m-270m | majority answer |
|---|---|---|---|---|---|
| format valid | 0.964 | 0.994 | 1.000 | 0.995 | |
| accuracy | 0.580 | 0.706 | 0.775 | 0.737 | 0.549 |
| macro-F1 | 0.394 | 0.547 | 0.644 | 0.589 | 0.217 |
| evidence F1 | 0.302 | 0.493 | 0.627 | 0.591 | 0.260 |
| outputs at the 512-token cap | 3.2% | 0.6% | 0 | 5 of 52,800 | |

Macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k), trained and held-out cells:

| | trained | held-out |
|---|---|---|
| E1 270M | 0.365 / 0.419 / 0.453 / 0.445 | 0.181 / 0.227 / 0.246 / 0.254 |
| E1 1B | 0.621 / 0.626 / 0.658 / 0.645 | 0.234 / 0.283 / 0.307 / 0.306 |
| E1 4B | 0.735 / 0.740 / 0.740 / 0.740 | 0.278 / 0.368 / 0.394 / 0.401 |
| E4 270m-270m | 0.679 / 0.696 / 0.709 / 0.705 | 0.195 / 0.264 / 0.279 / 0.276 |

Over all bands the 270m-270m scores 0.695 on trained questions and 0.270 on held-out ones (macro-F1).

- **H1 (E4 against E1, same total size class).** On trained questions the native 270m-270m beats E1 270M by 0.314 /
  0.277 / 0.256 / 0.260, a difference in every band; without the shortcut-prone questions the gaps are within 0.01 of
  these. On held-out questions the gap is 0.014 / 0.037 / 0.033 / 0.022: no difference at 0-4k, provisional in the other
  three. Recall the caveat that E4 against E1 changes the decoder's weights as well as adding the encoder.
- **H4 (the advantage grows with length)** does not hold for this pair: the trained-cell gap is largest at 0-4k (0.314)
  and smaller at 12-16k (0.260); on held-out questions it is 0.014 at 0-4k and 0.022 at 12-16k, within the noise rule.
- **Against the larger decoders**, not a pre-registered comparison: the 270m-270m beats E1 1B on trained questions in
  every band (by 0.051 to 0.070) but trails it on held-out ones (by 0.019 to 0.039), and trails E1 4B on both.
- Held-out accuracy is under the in-band majority floor in three bands (0.699 / 0.568 / 0.471 / 0.439 against 0.714 /
  0.565 / 0.502 / 0.502). Format validity is lower on held-out questions (0.981, falling to 0.970 at 12-16k) than on
  trained ones (1.000); on valid outputs only, held-out is 0.554 / 0.277 (accuracy / macro-F1) against 0.544 / 0.270.

Generation through the T5Gemma 2 backend took 3 h 16 min on one GPU (vLLM generation of the E1 arms: under 45 min).

**`e4mm-1b-enc-270m-dec-v2`** (tt-encdec `2l9p1ke7`; 2,875 steps, 19.1 h, no restart; generation 5 h 0 min on
one GPU). Val loss 3.262 / 0.680 / 0.599 / 0.551 / 0.514 / 0.499 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875:
still falling 2.7% over the last interval, over the 2% flag. Overall: format valid 0.999, accuracy 0.768, macro-F1
0.623, evidence F1 0.627 (E1 4B: 0.775 / 0.644 / 0.627); 7 outputs at the cap. Trained 0.837 / 0.732, held-out
0.584 / 0.317 (accuracy / macro-F1).

| macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k) | trained | held-out |
|---|---|---|
| E1 270M | 0.365 / 0.419 / 0.453 / 0.445 | 0.181 / 0.227 / 0.246 / 0.254 |
| E1 1B | 0.621 / 0.626 / 0.658 / 0.645 | 0.234 / 0.283 / 0.307 / 0.306 |
| E1 4B | 0.735 / 0.740 / 0.740 / 0.740 | 0.278 / 0.368 / 0.394 / 0.401 |
| E4 270m-270m | 0.679 / 0.696 / 0.709 / 0.705 | 0.195 / 0.264 / 0.279 / 0.276 |
| E4 1b encoder + 270m decoder | 0.726 / 0.730 / 0.745 / 0.749 | 0.254 / 0.322 / 0.322 / 0.321 |

- **H1 (against E1 270M):** trained gaps 0.361 / 0.311 / 0.292 / 0.304 and held-out gaps 0.073 / 0.095 / 0.076 /
  0.067: a difference in every band on both cells, the first arm whose held-out gain over its control clears 0.05.
- **H2 (1b encoder against the 270m one, same decoder):** trained +0.047 / +0.034 / +0.036 / +0.044, held-out +0.059 /
  +0.058 / +0.043 / +0.045: provisional to a difference, in every band.
- **H3 (against E1 1B, about its total size):** trained +0.105 / +0.104 / +0.087 / +0.104, a difference in every band;
  held-out +0.020 / +0.039 / +0.015 / +0.015: provisional in two bands, no difference in two.
- **H4:** not supported; the trained gap over E1 270M is largest at 0-4k, and the held-out gap is flat across bands.
- Not pre-registered: level with E1 4B on trained questions (-0.009 / -0.010 / +0.005 / +0.009) and behind it on
  held-out ones (by 0.024 to 0.080). Held-out accuracy is above the in-band majority floor in three bands (0.726 /
  0.614 / 0.513 / 0.485 against 0.714 / 0.565 / 0.502 / 0.502). Valid-output reading as the headline (held-out format
  valid 0.995). On held-out questions it still answers `none` on 65% of pairs (gold 50%) and is right on 0.34 of the
  pairs whose gold is not `none` (trained: 0.81); 56 held-out answers use `judged`, a value that is not among that
  question's options.

**`e4mm-4b-enc-270m-dec-v2`** (tt-encdec `h9dcbpk5`; 2,875 steps, 55.1 h, stopped once at step 75 and resumed;
the training processes hung at exit after the export and were stopped by hand; generation 14 h 31 min on one GPU). Val
loss 0.710 / 0.624 / 0.563 / 0.519 / 0.497 at steps 575 / 1,150 / 1,725 / 2,300 / 2,875: still falling 4.1% over the
last interval, the steepest of any arm, so flagged. Overall: format valid 0.987, accuracy 0.772, macro-F1 0.631,
evidence F1 0.627 (E1 4B: 0.775 / 0.644 / 0.627); 16 outputs at the cap. Trained 0.846 / 0.747, held-out 0.575 / 0.318
(accuracy / macro-F1).

| macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k) | trained | held-out |
|---|---|---|
| E1 270M | 0.365 / 0.419 / 0.453 / 0.445 | 0.181 / 0.227 / 0.246 / 0.254 |
| E1 4B | 0.735 / 0.740 / 0.740 / 0.740 | 0.278 / 0.368 / 0.394 / 0.401 |
| E4 270m-270m | 0.679 / 0.696 / 0.709 / 0.705 | 0.195 / 0.264 / 0.279 / 0.276 |
| E4 1b encoder + 270m decoder | 0.726 / 0.730 / 0.745 / 0.749 | 0.254 / 0.322 / 0.322 / 0.321 |
| E4 4b encoder + 270m decoder | 0.747 / 0.744 / 0.760 / 0.761 | 0.270 / 0.307 / 0.326 / 0.321 |

- **H1 (against E1 270M):** trained +0.382 / +0.325 / +0.307 / +0.316, held-out +0.089 / +0.080 / +0.080 / +0.067: a
  difference in every band on both cells.
- **H2 (4b encoder against the 1b one, same decoder):** trained +0.021 / +0.014 / +0.015 / +0.012, held-out +0.016 /
  -0.015 / +0.004 / 0.000: provisional in one band, no difference in seven. The 4b encoder does not score higher than
  the 1b one; H2's 4b > 1b step is not supported (the 1b > 270m step held, `e4mm-1b-enc-270m-dec-v2`). Its flagged loss curve leaves open
  that the 4b arm is the most undertrained.
- **H3 (against E1 4B, about its total size):** trained +0.012 / +0.004 / +0.020 / +0.021, no difference to provisional;
  held-out -0.008 / -0.061 / -0.068 / -0.080, E1 4B ahead by a difference in three bands. Not supported.
- **H4:** not supported; the gap over E1 270M is largest at 0-4k on both cells.
- Held-out format validity falls to 0.953 (`e4mm-1b-enc-270m-dec-v2`: 0.995), almost all of it on one held-out question,
  `v2-adv-06-advice-asked` (format 0.505): 594 of its 1,200 answers use values from trained questions (`not_directed`
  372, `supported` 156, `directed` 66) instead of its own `advised` / `not_advised` / `none`. On valid outputs only,
  held-out is 0.603 / 0.347. Held-out accuracy is at or above the in-band majority floor in three bands and under it at
  12-16k (0.718 / 0.586 / 0.505 / 0.489 against 0.714 / 0.565 / 0.502 / 0.502).


**`e4-t5gemma2-1b-1b-v2`** (tt-encdec `v0fj1p73`; 2,875 steps, 19.6 h, no restart; generation 2 h 54 min on
both GPUs, the first arm generated that way: each GPU decoded every other length-sorted batch, so every batch held the
rows it would hold on one GPU). Val loss 0.566 / 0.513 / 0.473 / 0.445 / 0.432 at steps 575 / 1,150 / 1,725 / 2,300 /
2,875: still falling 3.0% over the last interval, so flagged. Overall: format valid 1.000, accuracy 0.782, macro-F1
0.654, evidence F1 0.646, the highest of any arm so far (E1 4B: 0.775 / 0.644 / 0.627); 2 outputs at the cap. Trained
0.845 / 0.747, held-out 0.613 / 0.394 (accuracy / macro-F1).

| macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k) | trained | held-out |
|---|---|---|
| E1 1B | 0.621 / 0.626 / 0.658 / 0.645 | 0.234 / 0.283 / 0.307 / 0.306 |
| E1 4B | 0.735 / 0.740 / 0.740 / 0.740 | 0.278 / 0.368 / 0.394 / 0.401 |
| E4 1b encoder + 270m decoder | 0.726 / 0.730 / 0.745 / 0.749 | 0.254 / 0.322 / 0.322 / 0.321 |
| E4 4b encoder + 270m decoder | 0.747 / 0.744 / 0.760 / 0.761 | 0.270 / 0.307 / 0.326 / 0.321 |
| E4 1b-1b | 0.744 / 0.753 / 0.760 / 0.756 | 0.324 / 0.383 / 0.418 / 0.389 |

- **H1 (against E1 1B):** trained +0.123 / +0.127 / +0.102 / +0.111, held-out +0.090 / +0.100 / +0.111 / +0.083: a
  difference in every band on both cells.
- **H4:** not supported; the gap over E1 1B is no larger at 12-16k than at 0-4k on either cell.
- **Against E1 4B (not a pre-registered comparison for this arm; read descriptively):** trained +0.009 / +0.013 /
  +0.020 / +0.016, no difference to provisional; held-out +0.046 / +0.015 / +0.024 / -0.012, mixed. This is the first
  encoder arm level with E1 4B on held-out questions; the 270m-decoder arms trailed it there by 0.06 to 0.08.
- **Decoder size, same 1b encoder (against the 1b encoder + 270m decoder):** trained +0.018 / +0.023 / +0.015 / +0.007,
  held-out +0.070 / +0.061 / +0.096 / +0.068. Going from the 270m to the 1b decoder adds little on trained questions and
  a difference in every band on held-out ones, where a 4b encoder in front of the 270m decoder (`e4mm-4b-enc-270m-dec-v2`) added nothing.
  In the 270m-decoder arm the 1b encoder reaches its decoder through a stitch, so the interface changes too: a reading
  across arms, not a controlled test. `e4mm-270m-enc-1b-dec-v2` contradicts the simple reading that transfer follows the decoder's size: a
  270m encoder in front of the same 1b decoder is the weakest encoder arm on held-out questions.
- Held-out format validity 0.999; `v2-adv-06-advice-asked`, where `e4mm-4b-enc-270m-dec-v2` borrowed other questions' values on 594 of 1,200
  answers, is at 1.000. It answers `none` on 58% of held-out pairs (gold 50%) and is right on 0.42 of those whose gold
  is not `none`. Held-out accuracy is above the in-band majority floor in every band (0.736 / 0.626 / 0.564 / 0.527
  against 0.714 / 0.565 / 0.502 / 0.502).

**`e4mm-270m-enc-1b-dec-v2`** (tt-encdec `lmc3p2pa`; 2,875 steps, 11.5 h, no restart; generation 2 h 2 min on both
GPUs). Val loss 2.448 / 0.652 / 0.574 / 0.532 / 0.501 / 0.483 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875: still
falling 3.6% over the last interval, so flagged. Overall: format valid 1.000, accuracy 0.738, macro-F1 0.584, evidence
F1 0.589; 8 outputs at the cap. Trained 0.815 / 0.704, held-out 0.533 / 0.222 (accuracy / macro-F1).

| macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k) | trained | held-out |
|---|---|---|
| E1 1B | 0.621 / 0.626 / 0.658 / 0.645 | 0.234 / 0.283 / 0.307 / 0.306 |
| E4 270m-270m | 0.679 / 0.696 / 0.709 / 0.705 | 0.195 / 0.264 / 0.279 / 0.276 |
| E4 1b-1b | 0.744 / 0.753 / 0.760 / 0.756 | 0.324 / 0.383 / 0.418 / 0.389 |
| E4 270m encoder + 1b decoder | 0.693 / 0.705 / 0.720 / 0.710 | 0.149 / 0.213 / 0.232 / 0.231 |

- **H1 (against E1 1B):** trained +0.072 / +0.079 / +0.062 / +0.065, a difference in every band; held-out -0.085 /
  -0.070 / -0.075 / -0.075, E1 1B ahead by a difference in every band. Supported on trained questions, contradicted on
  held-out ones.
- **H4:** not supported; the trained gap is no larger at 12-16k than at 0-4k.
- **Against E4 270m-270m (same encoder, the 1b decoder through a stitch instead of the native 270m one; descriptive):**
  trained +0.014 / +0.009 / +0.011 / +0.005, no difference to provisional; held-out -0.046 / -0.051 / -0.047 / -0.045,
  behind. Against the native 1b-1b (same decoder, 270m encoder through a stitch instead of the native 1b one): trained
  -0.051 to -0.046, held-out -0.175 to -0.158.
- The cell's pooled macro-F1 understates per-question scores, but the per-question view ranks the arms the same way:
  the mean of the twelve held-out questions' own macro-F1 is 0.349 here, against 0.396 for E1 1B, 0.379 for E4
  270m-270m and 0.494 for E4 1b-1b. The largest single drop against E4 270m-270m is `v2-adv-06-advice-asked` (0.200
  against 0.391).
- It answers `none` on 69% of held-out pairs (gold 50%) and is right on 0.24 of those whose gold is not `none`, the
  strongest `none` bias of any arm. Held-out accuracy is under the in-band majority floor in every band (0.693 / 0.558 /
  0.449 / 0.433 against 0.714 / 0.565 / 0.502 / 0.502).
- **Reading across the four runs from `e4mm-1b-enc-270m-dec-v2` to this one.** Neither a bigger encoder alone (`e4mm-4b-enc-270m-dec-v2`) nor a bigger decoder alone (this arm) moved
  held-out scores much; only the native 1b-1b, larger on both sides, did. Both single-sided arms are stitched pairings
  and the native one is not, so the interface is confounded with the sizes. One seed throughout.

**`e4mm-270m-enc-4b-dec-v2`** (tt-encdec `b23jf15j`; 2,875 steps, 23.1 h, no restart; generation 6 h 54 min on
both GPUs). Val loss 2.625 / 0.652 / 0.574 / 0.525 / 0.482 / 0.462 at steps 0 / 575 / 1,150 / 1,725 / 2,300 / 2,875:
still falling 4.0% over the last interval, so flagged. Overall: format valid 1.000, accuracy 0.743, macro-F1 0.588,
evidence F1 0.597. Trained 0.819 / 0.710, held-out 0.541 / 0.237 (accuracy / macro-F1).

| macro-F1 by band (0-4k / 4-8k / 8-12k / 12-16k) | trained | held-out |
|---|---|---|
| E1 4B | 0.735 / 0.740 / 0.740 / 0.740 | 0.278 / 0.368 / 0.394 / 0.401 |
| E4 270m-270m | 0.679 / 0.696 / 0.709 / 0.705 | 0.195 / 0.264 / 0.279 / 0.276 |
| E4 270m encoder + 1b decoder | 0.693 / 0.705 / 0.720 / 0.710 | 0.149 / 0.213 / 0.232 / 0.231 |
| E4 270m encoder + 4b decoder | 0.709 / 0.710 / 0.720 / 0.721 | 0.183 / 0.234 / 0.244 / 0.240 |

- **H1 (against E1 4B):** trained -0.026 / -0.030 / -0.020 / -0.019, E1 4B ahead, provisional in every band; held-out
  -0.095 / -0.134 / -0.150 / -0.161, E1 4B ahead by a difference in every band. Contradicted on both cells: the only
  encoder arm that trails its decoder-only control on trained questions.
- **H4:** not supported; the held-out gap widens with length, against the arm (-0.095 at 0-4k, -0.161 at 12-16k).
- **Decoder size, same 270m encoder (descriptive):** against the 1b decoder (`e4mm-270m-enc-1b-dec-v2`), trained +0.016 / +0.005 / 0.000 /
  +0.011 and held-out +0.034 / +0.021 / +0.012 / +0.009, no difference to provisional; against the native 270m-270m,
  trained +0.030 / +0.014 / +0.011 / +0.016 and held-out -0.012 / -0.030 / -0.035 / -0.036. Quadrupling the decoder
  behind a stitched 270m encoder buys almost nothing.
- Mean of the twelve held-out questions' own macro-F1: 0.360, against 0.475 for E1 4B, 0.379 for E4 270m-270m and
  0.349 for `e4mm-270m-enc-1b-dec-v2`.
- It answers `none` on 67% of held-out pairs (gold 50%; E1 4B 64%) and is right on 0.27 of those whose gold is not
  `none` (E1 4B 0.38). Held-out accuracy is under the in-band majority floor in three bands and level in one (0.701 /
  0.564 / 0.461 / 0.437 against 0.714 / 0.565 / 0.502 / 0.502).
- **Reading across the grid.** A small encoder in front of a large decoder is the weakest way to spend the parameters
  here: the 270m encoder caps the arm whatever decoder sits behind it, on trained questions as well as held-out ones.
  The encoder-heavy pairing (4b encoder + 270m decoder, `e4mm-4b-enc-270m-dec-v2`) reached E1 4B's trained score at a fraction of the
  decoder size; the native 1b-1b was the only encoder arm level with E1 4B held-out. The stitched pairings confound
  the interface with the sizes, the last three arms ended with validation loss still falling, and there is one seed.
