#!/usr/bin/env bash
# The labelled-data-v1 queue: trains, generates and scores encoder runs on the v1 (compliance-style) split, one config
# after another. Every GPU stage, and the scoring step, is preceded by the review gate, which refuses unless the current
# tree (src/, configs/, tests/, the prompt folders, pyproject.toml, uv.lock, this script, and every stitch file and every
# file of a local base export a given config starts from) is an approved hash; a stage that fails aborts the queue;
# nothing is scored unless every benchmark pair was generated exactly once in every variant its record carries.
# Resumable: a run already scored and logged is skipped, a trained run is not retrained, an interrupted run resumes from
# its last checkpoint if that was written by the same config. Stopping the queue during a training stage does not stop
# torchrun: stop it too (`pkill -f src.train.train`) before relaunching, or two trainers write one run directory.
#
#   scripts/queue_v1.sh run configs/e5-merged-attention/t5gemma2-1b-enc-gemma3-1b-fitted.yaml [more configs ...]
#   scripts/queue_v1.sh gate-args [<config.yaml>...]   # print the gate's argument list for `run` of these configs
#
# The stages mirror scripts/queue_v2.sh's for one run. What differs is the data: the v1 benchmark is pinned by the hash
# of its files (v1's benchmark_summary.json records none), checked when the queue starts and again before each run's
# training, generation and scoring; both transcript variants are generated (clean and messy; a record without a clean transcript has
# the messy one only); and there is no shortcut-probe report. Generation renders the prompt the run trained on and never
# cuts a transcript. The answer budget is the 512 tokens every v1 run was generated under; 116 of the 20,700 gold
# answers are longer (the longest 1,573 tokens, measured 2026-12-08), so every run is capped on those alike. Only the
# training-environment backends are served (hf_encdec, stitched, soft, merged); a decoder-only run needs the vLLM path,
# which this queue does not have.
set -euo pipefail
cd "$(dirname "$0")/.."
GATE="python3 .claude/skills/pre-run-review/scripts/gate.py"
SELF=scripts/queue_v1.sh
LOG=checkpoints/queue_v1.log
CAP=16384
MAX_TOKENS=512
VARIANTS=clean,messy
DATA=data/labelled_data
SPLIT=$DATA/benchmark.jsonl
# the v1 build every reported v1 number was scored on (measured 2026-12-08): 20,700 pairs, 3,860 of them on the 51
# held-out questions, 38,220 outputs over the two variants, and the hash of each file the run reads
EXPECT_RECORDS=20700
EXPECT_UNSEEN=3860
EXPECT_UNSEEN_QUESTIONS=51
EXPECT_OUTPUTS=38220
declare -A EXPECT_SHA1=(
    [benchmark.jsonl]=1c86bc5772e8ddc136be0eaafd396be0d7a07f3d
    [train.jsonl]=c855db9b4a88c9383a454113255baee83f0c5f71
    [val.jsonl]=da664b3246165e87b44c5ea4f431c4b9f8b0c320
    [questions.jsonl]=1a86541ed3c2914ff151adc3f2df7ea43e6e637e
)

mkdir -p checkpoints
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
# What a given config starts from, beyond the tree: its stitch file, and every file of its base when that is a local
# export (an adaptation stage's final/: the weights, the stitch inside them, the tokenizer, its training config).
# checkpoints/ is outside the gate's roots, so these files are hashed with the queue, and a refitted stitch or a re-run
# or overwritten export refuses the launch until it is reviewed. A missing file, or a config the reader cannot read,
# stops the queue here. Only stdout becomes the list.
CONFIG_ARGS=()
if [[ "${1:-}" == run || "${1:-}" == gate-args ]]; then CONFIG_ARGS=("${@:2}"); fi
PINNED_ERR=$(mktemp)
PINNED_OUT=$(uv run --no-sync python -c "
import sys, yaml
from pathlib import Path
out = set()
for c in sys.argv[1:]:
    m = yaml.safe_load(Path(c).read_text())['model']
    s = m.get('stitch')
    if s:
        if not Path(s).is_file():
            sys.exit(f'{c}: stitch {s} does not exist')
        out.add(s)
    base = Path(str(m.get('base', '')))
    if base.parts and (base.is_absolute() or base.parts[0] == '..' or (base.parts[0] != 'checkpoints' and base.is_dir())):
        sys.exit(f'{c}: a local base must be written as a path under checkpoints/, not {base}')
    if base.parts and base.parts[0] == 'checkpoints':
        files = sorted(str(p) for p in base.rglob('*') if p.is_file())
        if not (base / 'train_config.json').is_file():
            sys.exit(f'{c}: base export {base} is missing or incomplete')
        out.update(files)
print('\n'.join(sorted(out)))" "${CONFIG_ARGS[@]}" 2>"$PINNED_ERR") || {
    log "cannot read what the configs start from: $(tail -3 "$PINNED_ERR"); stopping"; rm -f "$PINNED_ERR"; exit 1; }
rm -f "$PINNED_ERR"
PINNED=()
[[ -n $PINNED_OUT ]] && mapfile -t PINNED <<< "$PINNED_OUT"
gate() { $GATE check "$SELF" "${PINNED[@]}" >/dev/null 2>&1 || {
    log "review gate refused before $1; stopping"; $GATE check "$SELF" "${PINNED[@]}" 2>&1 | tee -a "$LOG"; exit 1; }; }

# name arch base encoder_base wandb_project, read through the config loader so defaults apply
cfg_fields() { uv run --no-sync python -c "
import sys; from pathlib import Path; from src.train.config import load_config
c = load_config(Path(sys.argv[1])); print(c.name, c.model.arch, c.model.base, c.model.encoder_base or '-', c.wandb_project)" "$1"; }

# the config is a v1 fine-tune: it trains and validates on the v1 split files and is not an adaptation stage. A base
# that is a local export (an adaptation stage's final/) must be complete before anything starts from it.
v1_config() {  # $1 config
    uv run --no-sync python -c "
import sys
from pathlib import Path
from src.train.config import load_config
c = load_config(Path(sys.argv[1])); d = Path(sys.argv[2])
bad = []
if c.adapt is not None: bad.append('an adaptation config')
if Path(c.data.train) != d / 'train.jsonl' or Path(c.data.val) != d / 'val.jsonl':
    bad.append(f'trains on {c.data.train} / {c.data.val}, not the v1 split')
base = Path(c.model.base)
if base.parts[0] == 'checkpoints' and not (base / 'train_config.json').is_file():
    bad.append(f'its base export {base} is missing or incomplete')
print(f'{sys.argv[1]}: ' + ('a v1 fine-tune' if not bad else '; '.join(bad)))
sys.exit(1 if bad else 0)" "$1" "$DATA"
}

# the generation command for a checkpoint directory, by architecture, into GEN_CMD. A 4B donor on either side of a
# stitch needs the small batch budget (the 4B decoder's cross-attention cache overflowed the 160k budget on this data).
gen_cmd() {  # $1 model_dir $2 arch $3 base $4 encoder_base $5 out
    local common="$1 $SPLIT $5 --variants $VARIANTS --max-tokens $MAX_TOKENS"
    case "$2" in
        hf_encdec) GEN_CMD="uv run --no-sync python -m src.train.generate $common --backend hf_encdec" ;;
        stitched|soft|merged)
            local bt=160000; [[ "$3" == *4b* || "$4" == *4b* ]] && bt=40000
            GEN_CMD="uv run --no-sync python -m src.train.generate $common --backend $2 --batch-tokens $bt" ;;
        *) log "no generation backend for arch $2 ($1) in this queue; stopping"; exit 1 ;;
    esac
}

# the files on disk are the pinned v1 build: each hash, the record count, the unseen cell and its questions, and the
# number of outputs the two variants give
check_build() {
    local f have
    for f in "${!EXPECT_SHA1[@]}"; do
        have=$(sha1sum "$DATA/$f" | cut -d' ' -f1)
        [[ "$have" == "${EXPECT_SHA1[$f]}" ]] || { echo "$DATA/$f: sha1 $have, expected ${EXPECT_SHA1[$f]}"; return 1; }
    done
    uv run --no-sync python -c "
import json, sys
n = n_unseen = n_out = 0; unseen = set(); want = sys.argv[6].split(',')
for line in open(sys.argv[1]):
    r = json.loads(line); n += 1
    have = {v['kind'] for v in r['transcript']['variants']}
    n_out += sum(v in have for v in want)
    if r['cell'] == 'unseen_q':
        n_unseen += 1; unseen.add(r['question']['id'])
got = (n, n_unseen, len(unseen), n_out); exp = tuple(int(x) for x in sys.argv[2:6])
print(f'{n} records, {n_unseen} unseen_q over {len(unseen)} questions, {n_out} outputs over {want} (expected {exp})')
sys.exit(0 if got == exp else 1)" "$SPLIT" "$EXPECT_RECORDS" "$EXPECT_UNSEEN" "$EXPECT_UNSEEN_QUESTIONS" "$EXPECT_OUTPUTS" "$VARIANTS"
}

# a step-* checkpoint about to be resumed was written by this very config (name, data, recipe), not by an earlier one
resume_matches() {  # $1 config $2 run_dir
    uv run --no-sync python -c "
import json, sys
from pathlib import Path
from src.train.config import load_config
import re
steps = sorted((p for p in Path(sys.argv[2]).glob('step-*') if re.fullmatch(r'step-\d+', p.name)),
               key=lambda p: int(p.name.split('-')[1]))  # a step-N.tmp left by an interrupted save is not a checkpoint
if not steps: sys.exit(0)
saved = json.loads((steps[-1] / 'state.json').read_text())['config']
now = load_config(Path(sys.argv[1])).model_dump(mode='json')
diff = sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
print(f'{steps[-1]}: config ' + ('matches' if not diff else 'differs in ' + ', '.join(diff)))
sys.exit(1 if diff else 0)" "$1" "$2"
}

# every (id, variant) the split expects (each requested variant the record carries, as generate.load_pairs renders
# them) present exactly once in the outputs, and nothing else
complete() {  # $1 outputs
    uv run --no-sync python -c "
import json, sys, collections
want = sys.argv[3].split(','); expected = set()
for line in open(sys.argv[1]):
    r = json.loads(line)
    have = {v['kind'] for v in r['transcript']['variants']}
    expected.update((r['id'], v) for v in want if v in have)
got = collections.Counter((json.loads(l)['id'], json.loads(l)['variant']) for l in open(sys.argv[2]))
missing = expected - set(got); extra = set(got) - expected; dup = [k for k, n in got.items() if n > 1]
print(f'{len(expected)} expected, {len(got)} outputs, {len(missing)} missing, {len(extra)} unexpected, {len(dup)} duplicated')
sys.exit(1 if missing or extra or dup or len(expected) != int(sys.argv[4]) else 0)" "$SPLIT" "$1" "$VARIANTS" "$EXPECT_OUTPUTS"
}

stage() {  # $1 label, rest: the command
    local label=$1; shift
    log "START $label"
    if "$@" >> "$LOG.$(echo "$label" | tr ' /' '__')" 2>&1; then log "END $label rc=0"; else local rc=$?; log "END $label rc=$rc; queue aborted"; exit $rc; fi
}

# a run's final export is complete: train_config.json is the last file every export path writes
trained() { [[ -f $1/final/train_config.json ]]; }

# the finished export was trained by this very config: a changed config must not be skipped as done or reused for
# generation; delete the run directory to retrain it under the new config
final_matches() {  # $1 config $2 run_dir
    uv run --no-sync python -c "
import json, sys
from pathlib import Path
from src.train.config import load_config
saved = json.loads((Path(sys.argv[2]) / 'final' / 'train_config.json').read_text())
now = load_config(Path(sys.argv[1])).model_dump(mode='json')
diff = sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
print(f'{sys.argv[2]}/final: config ' + ('matches' if not diff else 'differs in ' + ', '.join(diff)))
sys.exit(1 if diff else 0)" "$1" "$2"
}

# what a generation was made from: the export (its training config and the name, size and modification time of every
# file in final/, so a re-export under the same config differs), the pinned benchmark hash, and the variants and answer
# budget it was generated under. Outputs are reused only when all are unchanged.
gen_stamp() {  # $1 run_dir
    uv run --no-sync python -c "
import hashlib, sys
from pathlib import Path
final = Path(sys.argv[1]) / 'final'
h = hashlib.sha1((final / 'train_config.json').read_bytes())
for p in sorted(final.rglob('*')):
    if p.is_file():
        st = p.stat(); h.update(f'{p.relative_to(final)}|{st.st_size}|{st.st_mtime_ns}'.encode())
h.update('|'.join(sys.argv[2:]).encode())
print(h.hexdigest())" "$1" "${EXPECT_SHA1[benchmark.jsonl]}" "$VARIANTS" "$MAX_TOKENS"
}

# Generation runs one process per GPU (generate.py --shard k/2): every process plans the same length-sorted batches and
# decodes every other one, into <out>.shard<k>of2, so each batch holds the rows it would unsharded. When one process
# fails the other is stopped; the shard files stay for a resume (generate.py skips every row already in <out> or any
# shard file). Once both succeed the shard files are merged into <out>, which is all the rest of the queue reads.
GEN_GPUS=2
gen_sharded() {  # $1 outputs, rest: the generation command
    local out=$1; shift
    local k pid failed=0 pids=() left=() done_pid
    for ((k = 0; k < GEN_GPUS; k++)); do
        # its own process group, so stopping it reaches the Python under `uv run` too
        CUDA_VISIBLE_DEVICES=$k setsid "$@" --shard "$k/$GEN_GPUS" >> "$out.gpu$k.log" 2>&1 &
        pids+=($!)
    done
    echo "generation on $GEN_GPUS GPUs: pids ${pids[*]}, logs $out.gpu*.log"
    # the shards are in their own sessions, so a Ctrl-C or a TERM to the queue would not reach them: forward it, or a
    # relaunch would run a second writer on each GPU and shard file. A SIGKILL cannot be forwarded; after one, stop
    # them with `pkill -f src.train.generate` before relaunching.
    # shellcheck disable=SC2064
    trap "kill -TERM -- ${pids[*]/#/-} 2>/dev/null; exit 143" INT TERM HUP
    left=("${pids[@]}")
    while ((${#left[@]})); do  # wait for whichever finishes first; a failure stops the rest at once
        done_pid=
        if ! wait -n -p done_pid "${left[@]}"; then failed=1; break; fi
        local rest=()
        for pid in "${left[@]}"; do [[ $pid == "$done_pid" ]] || rest+=("$pid"); done
        left=("${rest[@]}")
    done
    if ((failed)); then
        for pid in "${left[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
        for pid in "${left[@]}"; do wait "$pid" 2>/dev/null || true; done
        tail -n 5 "$out".gpu*.log
        trap - INT TERM HUP
        echo "a generation shard failed; the other was stopped"; return 1
    fi
    trap - INT TERM HUP
    uv run --no-sync python -c "import sys; from pathlib import Path; from src.train.generate import merge_shards; merge_shards(Path(sys.argv[1]))" "$out"
}

# a generation killed mid-write can leave a partial last line, which generate.py's resume cannot parse: drop it
repair_tail() {  # $1 outputs
    uv run --no-sync python -c "
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); data = p.read_bytes()
if not data or data.endswith(b'\\n'):
    sys.exit(0)
head, _, last = data.rpartition(b'\\n')
try:
    json.loads(last); p.write_bytes(data + b'\\n')
except json.JSONDecodeError:
    p.write_bytes(head + b'\\n' if head else b''); print(f'{p}: dropped a partial last line')" "$1"
}

run() {  # $1 config
    local cfg=$1 name arch base enc proj dir
    stage "v1 config $cfg" v1_config "$cfg"
    read -r name arch base enc proj < <(cfg_fields "$cfg") || { log "cannot read config $cfg; stopping"; exit 1; }
    dir=checkpoints/$name
    if trained "$dir"; then
        stage "final config $name" final_matches "$cfg" "$dir"  # aborts the queue if the export came from another config
    fi
    # scored and logged from outputs of this export and benchmark: score.stamp is written only after the evaluator
    # succeeded (and so after wandb.json), and names exactly what was scored
    if trained "$dir" && [[ -f $dir/eval/benchmark/score.stamp ]] \
        && [[ "$(cat "$dir/eval/benchmark/score.stamp")" == "$(gen_stamp "$dir")" ]]; then
        log "skip $name: already scored and logged"; return
    fi
    if ! trained "$dir"; then
        stage "check build before train $name" check_build  # a queue runs for days: the files are still the pinned build
        gate "train $name"
        # expandable_segments: the CUDA caching allocator grows segments instead of fragmenting them; the 4B FSDP runs
        # sit within 0.5 GB of the 32 GB cards. A memory-layout setting only; it does not change the arithmetic.
        local alloc=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        # the smoke trains on the longest examples: peak memory, which the first records in file order would not reach
        stage "smoke $name" env WANDB_MODE=disabled $alloc uv run --no-sync torchrun --nproc_per_node 2 -m src.train.train "$cfg" --smoke 3 --smoke-longest
        stage "resume check $name" resume_matches "$cfg" "$dir"
        stage "train $name" env WANDB_MODE=online $alloc uv run --no-sync torchrun --nproc_per_node 2 -m src.train.train "$cfg" --resume
        trained "$dir" || { log "$name: training ended without a final export; stopping"; exit 1; }
    else log "train $name: final export exists, not retraining"; fi
    [[ -s $dir/wandb_id ]] || { log "$name: no wandb_id in $dir, so the scores could not reach the run; stopping"; exit 1; }
    local gen=$dir/eval/gen_benchmark.jsonl stamp
    stamp=$(gen_stamp "$dir")
    # the stamp is written before generation starts, so an interrupted generation of this export resumes; outputs with
    # another stamp (or none) came from another export, benchmark or generation setting and are discarded
    local shards=("$gen".shard*of*)  # shard files left by an interrupted two-GPU generation count as outputs too
    [[ -e ${shards[0]} ]] || shards=()
    if [[ ( -f $gen || ${#shards[@]} -gt 0 ) && "$(cat "$gen.stamp" 2>/dev/null || true)" != "$stamp" ]]; then
        log "gen $name: outputs were made from another export, benchmark or setting; regenerating"
        rm -f "$gen" "$gen".shard*of* "$gen.settings.json" "$dir/eval/benchmark/score.stamp" "$dir/eval/benchmark/wandb.json"
    fi
    [[ -f $gen ]] && stage "repair $name" repair_tail "$gen"
    if [[ ! -f $gen ]] || ! complete "$gen" >/dev/null 2>&1; then
        stage "check build before gen $name" check_build  # also when training was skipped: never generate from another file
        gate "gen $name"
        gen_cmd "$dir/final" "$arch" "$base" "$enc" "$gen"
        mkdir -p "$(dirname "$gen")"; echo "$stamp" > "$gen.stamp"
        # shellcheck disable=SC2086
        stage "gen $name" gen_sharded "$gen" $GEN_CMD
    fi
    stage "check build before score $name" check_build
    gate "score $name"
    stage "complete $name" complete "$gen"
    rm -f "$dir/eval/benchmark/score.stamp"
    stage "score $name" env WANDB_MODE=online uv run --no-sync python -m src.train.evaluate "$SPLIT" "$gen" "$dir/eval/benchmark" \
        --cap-tokens $((CAP - MAX_TOKENS)) --tokenizer "$dir/final" \
        --wandb-run "$(cat "$dir/wandb_id")" --wandb-project "$proj"
    echo "$stamp" > "$dir/eval/benchmark/score.stamp"
}

case "${1:-}" in
    run) shift; [[ $# -gt 0 ]] || { echo "usage: $SELF run <config.yaml>..."; exit 2; }
         stage "check build" check_build; for c in "$@"; do run "$c"; done; log "QUEUE DONE ($#)" ;;
    gate-args) printf '%s\n' "$SELF" "${PINNED[@]}" ;;  # the gate's argument list for `run` of the configs given, in order
    *) echo "usage: $SELF run <config.yaml>... | gate-args [<config.yaml>...]"; exit 2 ;;
esac
