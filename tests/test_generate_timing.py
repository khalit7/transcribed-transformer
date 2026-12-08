"""The hf backend's --sorted-batches plan: the same batching as generate_hf_encdec."""


def test_sorted_batches_sort_by_length_and_respect_the_budget():
    from src.train.generate import sorted_batches
    lengths = [50, 10, 40, 30, 20, 60, 5]
    plan = sorted_batches(lengths, batch=3, budget=100)
    flat = [i for b in plan for i in b]
    assert sorted(flat) == list(range(len(lengths)))  # every prompt exactly once
    assert [lengths[i] for i in flat] == sorted(lengths)  # shortest first
    assert all(len(b) <= 3 and len(b) * max(lengths[i] for i in b) <= 100 for b in plan)
    assert plan == [[6, 1, 4], [3, 2], [0], [5]]


def test_sorted_batches_keep_one_prompt_longer_than_the_budget():
    from src.train.generate import sorted_batches
    assert sorted_batches([500, 10], batch=4, budget=100) == [[1], [0]]
    assert sorted_batches([], batch=4, budget=100) == []


def test_sorted_batches_match_the_encoder_decoder_backend_rule():
    """generate_hf_encdec's loop: bs = max(1, min(batch, 160_000 // longest)), longest being the last prompt that a full
    batch would take."""
    import random

    from src.train.generate import sorted_batches
    rng = random.Random(0)
    lengths = [rng.randint(1, 16_000) for _ in range(500)]
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    ref, bi = [], 0
    while bi < len(order):
        longest = lengths[order[min(bi + 16, len(order)) - 1]]
        bs = max(1, min(16, 160_000 // longest))
        ref.append(order[bi:bi + bs])
        bi += bs
    assert sorted_batches(lengths, 16, 160_000) == ref
