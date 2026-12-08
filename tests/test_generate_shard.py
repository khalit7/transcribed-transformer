"""Sharded generation (src/train/generate.py --shard): the batch split, the resume keys and the merge."""

import json
import random
from pathlib import Path

import pytest

from src.train.generate import (
    drop_partial_tail,
    merge_shards,
    mine,
    read_keys,
    shard_files,
    shard_path,
)


def plan(lens: list[int], pairs: list, skip: frozenset, shard: tuple[int, int], batch: int = 16, cap: int = 160_000):
    """The batch loop of the hand-written backends (generate_hf_encdec's sizing), returning the batches decoded."""
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    bi = n_batches = 0
    got = []
    while bi < len(order):
        longest = lens[order[min(bi + batch, len(order)) - 1]]
        bs = max(1, min(batch, cap // longest))
        idx = order[bi:bi + bs]
        bi += bs
        n_batches += 1
        idx = mine(idx, n_batches, pairs, skip, shard)
        if not idx:
            continue
        got.append(idx)
    return got


@pytest.fixture
def pairs_lens():
    rng = random.Random(0)
    lens = [rng.randint(200, 16_000) for _ in range(997)]
    pairs = [(f"r{i}", "messy", "p") for i in range(len(lens))]
    return pairs, lens


@pytest.mark.parametrize("n", [2, 3])
def test_shards_decode_exactly_the_unsharded_batches(pairs_lens, n):
    pairs, lens = pairs_lens
    whole = plan(lens, pairs, frozenset(), (0, 1))
    parts = [plan(lens, pairs, frozenset(), (k, n)) for k in range(n)]
    assert sorted(map(tuple, (b for p in parts for b in p))) == sorted(map(tuple, whole))
    rows = [i for p in parts for b in p for i in b]
    assert len(rows) == len(set(rows)) == len(pairs)
    assert abs(len(parts[0]) - len(parts[-1])) <= 1  # alternating batches: balanced counts


def test_skip_drops_written_rows_and_never_reassigns(pairs_lens):
    pairs, lens = pairs_lens
    first = plan(lens, pairs, frozenset(), (0, 2))
    skip = frozenset((pairs[i][0], pairs[i][1]) for b in first[:5] for i in b)
    again = plan(lens, pairs, skip, (0, 2))
    assert {i for b in again for i in b} == {i for b in first[5:] for i in b}
    other = plan(lens, pairs, skip, (1, 2))  # shard 1's plan is untouched by shard 0's rows
    assert other == plan(lens, pairs, frozenset(), (1, 2))


def row(i: int) -> str:
    return json.dumps({"id": f"r{i}", "variant": "messy", "text": "x"})


def test_shard_path():
    out = Path("/x/gen.jsonl")
    assert shard_path(out, (0, 1)) == out
    assert shard_path(out, (1, 2)) == Path("/x/gen.jsonl.shard1of2")


def test_read_keys_and_partial_tail(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(row(0) + "\n" + row(1) + "\n" + '{"id": "r2", "vari')
    assert read_keys(p, partial_tail_ok=True) == {("r0", "messy"), ("r1", "messy")}
    with pytest.raises(SystemExit):
        read_keys(p, partial_tail_ok=False)
    drop_partial_tail(p)
    assert p.read_text() == row(0) + "\n" + row(1) + "\n"
    q = tmp_path / "b.jsonl"
    q.write_text(row(0) + "\n" + row(1))  # a complete last line without its newline keeps the row
    drop_partial_tail(q)
    assert q.read_text() == row(0) + "\n" + row(1) + "\n"
    bad = tmp_path / "c.jsonl"
    bad.write_text(row(0) + "\nnot json\n" + row(1) + "\n")
    with pytest.raises(SystemExit):
        read_keys(bad, partial_tail_ok=True)  # a bad line before the end is corruption, not a writer mid-line
    assert read_keys(tmp_path / "missing.jsonl", partial_tail_ok=False) == set()


def test_merge_appends_once_and_deletes(tmp_path):
    out = tmp_path / "gen.jsonl"
    out.write_text(row(0) + "\n")
    (tmp_path / "gen.jsonl.shard0of2").write_text(row(1) + "\n" + row(3) + "\n")
    (tmp_path / "gen.jsonl.shard1of2").write_text(row(2) + "\n" + row(0) + "\n")  # r0 already in out
    (tmp_path / "other.jsonl.shard0of2").write_text(row(9) + "\n")  # another output's shard: untouched
    merge_shards(out)
    ids = [json.loads(line)["id"] for line in out.read_text().splitlines()]
    assert sorted(ids) == ["r0", "r1", "r2", "r3"]
    assert shard_files(out) == []
    assert (tmp_path / "other.jsonl.shard0of2").exists()
    merge_shards(out)  # nothing left to merge: a rerun is a no-op
    assert len(out.read_text().splitlines()) == 4


def test_merge_rerun_after_interrupt_does_not_duplicate(tmp_path):
    out = tmp_path / "gen.jsonl"
    s0 = tmp_path / "gen.jsonl.shard0of2"
    s0.write_text(row(1) + "\n" + row(2) + "\n")
    out.write_text(row(1) + "\n" + row(2) + "\n")  # appended, then killed before the shard file was deleted
    merge_shards(out)
    assert len(out.read_text().splitlines()) == 2 and not s0.exists()


def test_merge_repairs_a_leftover_partial_tail(tmp_path):
    out = tmp_path / "gen.jsonl"
    (tmp_path / "gen.jsonl.shard2of3").write_text(row(1) + "\n" + '{"id": "r2", "va')  # writer killed mid-line
    merge_shards(out)
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["r1"]


def test_main_end_to_end_with_kill_and_resume(tmp_path, monkeypatch):
    """main() as the queue runs it, two shards, a stub backend that plans batches like the real ones; shard 0 is killed
    after two batches and resumed; the merge then holds every pair exactly once."""
    import sys

    import src.train.generate as g

    n_pairs = 300
    pairs = [(f"r{i}", "messy", "p" * (1 + (i * 37) % 500)) for i in range(n_pairs)]
    monkeypatch.setattr(g, "load_pairs", lambda *a, **k: pairs)

    class Killed(Exception):
        pass

    def stub(model_dir, pairs_, out, max_tokens, batch, batch_tokens, *, skip, shard, die_after=None):
        lens = [len(p) for _, _, p in pairs_]
        order = sorted(range(len(lens)), key=lambda i: lens[i])
        bi = n_batches = done = 0
        while bi < len(order):
            bs = max(1, min(batch, 2000 // lens[order[min(bi + batch, len(order)) - 1]]))
            idx = order[bi:bi + bs]
            bi += bs
            n_batches += 1
            idx = mine(idx, n_batches, pairs_, skip, shard)
            if not idx:
                continue
            for i in idx:
                out.write(json.dumps({"id": pairs_[i][0], "variant": pairs_[i][1], "text": "x"}) + "\n")
            out.flush()
            done += 1
            if die_after and done == die_after:
                out.write('{"id": "torn')  # killed mid-write
                raise Killed

    out = tmp_path / "gen.jsonl"

    def run(k, die_after=None):
        monkeypatch.setattr(g, "generate_stitched", lambda *a, **kw: stub(*a, **kw, die_after=die_after))
        monkeypatch.setattr(sys, "argv", ["generate", "m", str(tmp_path / "split.jsonl"), str(out), "--backend", "stitched",
                                          "--variants", "messy", "--shard", f"{k}/2"])
        g.main()

    with pytest.raises(Killed):
        run(0, die_after=2)
    run(1)
    run(0)  # resumes: repairs its torn tail, skips its written rows
    merge_shards(out)
    keys = [(json.loads(line)["id"], json.loads(line)["variant"]) for line in out.read_text().splitlines()]
    assert len(keys) == len(set(keys)) == n_pairs
    assert shard_files(out) == []
    run(0)  # nothing left: a rerun writes nothing
    assert shard_files(out) == []
