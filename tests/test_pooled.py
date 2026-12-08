"""E4-pooled: line spans and pool marks from a v2 prompt, the pooling op, and the pooled loss and generation paths."""

import pytest

torch = pytest.importorskip("torch")


def _prompt(lines: list[str]) -> str:
    from src import prompts
    from src.synthesis_v2 import numbered
    from src.train.data import PROMPT_TEMPLATES, SEP
    return prompts.render(PROMPT_TEMPLATES["podcast"], speakers="host_1, guest_1", transcript=numbered(lines),
                          question="Was a name given?", context="", options="- yes: it was\n- no: it was not",
                          tags_rule="", values="yes | no", tag_field="") + SEP


LINES = ["host_1: Hello and welcome.", "guest_1: Thanks, 2. glad to be here", "host_1: [MUSIC", "host_1: ] >> Well"]


def test_spans_cover_each_line_after_its_number_including_the_newline():
    from src.train.data import pooled_line_spans
    p = _prompt(LINES)
    spans = pooled_line_spans(p)
    assert len(spans) == len(LINES)
    assert [p[s:e] for s, e in spans] == [" host_1:Hello and welcome.\n", " guest_1:Thanks, 2. glad to be here\n",
                                          " host_1:[MUSIC\n", " host_1:] >> Well"]
    # the numbers themselves are outside every span
    assert all(p[s - 2:s] in ("1.", "2.", "3.", "4.") for s, _ in spans)


def test_a_newline_inside_an_utterance_stays_in_its_line_even_before_a_number():
    from src.train.data import pooled_line_spans
    p = _prompt(["host_1: one\n7. not a line", "guest_1: two"])
    spans = pooled_line_spans(p)
    assert [p[s:e] for s, e in spans] == [" host_1:one\n7. not a line\n", " guest_1:two"]


def test_spans_refuse_a_prompt_without_a_transcript_block():
    from src.train.data import pooled_line_spans
    with pytest.raises(ValueError):
        pooled_line_spans("no transcript here\n\nQUESTION: x")


def test_marks_group_tokens_wholly_inside_a_span_and_keep_the_rest():
    from src.train.data import pool_marks
    spans = [(10, 20), (22, 30)]
    offsets = [(0, 0), (0, 5), (5, 10), (10, 13), (13, 20), (20, 22), (22, 25), (24, 31), (25, 30), (31, 33)]
    # bos, frame, frame, line-1 open, line-1 cont, number, line-2 open, straddles the edge (kept), line-2 again, frame
    assert pool_marks(spans, offsets).tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]


def test_marks_from_the_gemma_tokenizer_give_one_group_per_line_and_keep_numbers():
    from src.train.data import pooled_line_spans, prompt_pool_marks
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("google/t5gemma-2-1b-1b", local_files_only=True)
    except OSError:
        pytest.skip("T5Gemma 2 tokenizer not in the local cache")
    p = _prompt(LINES)
    ids, marks = prompt_pool_marks(tok, [p])
    ids, mk = ids[0], marks[0]
    assert ids == tok(p)["input_ids"] and len(mk) == len(ids)
    enc = tok(p, return_offsets_mapping=True)["offset_mapping"]
    spans = pooled_line_spans(p)
    # each line's tokens open exactly one group; tokens marked as continuing lie inside a span
    for s, e in spans:
        inside = [t for t, (a, b) in enumerate(enc) if b > a and s <= a and b <= e]
        assert inside and mk[inside[0]] == 0 and all(mk[t] == 1 for t in inside[1:])
    assert all(any(s <= enc[t][0] and enc[t][1] <= e for s, e in spans) for t in range(len(mk)) if mk[t])
    assert len(mk) - int(mk.sum()) < len(ids)  # the memory is shorter than the prompt


def test_pool_lines_means_each_group_in_order_and_masks_padding():
    from src.train.data import encoder_pad_len
    from src.train.pooled import pool_lines
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2, 7, 5, generator=g, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]])
    cont = torch.tensor([[0, 0, 1, 1, 0, 0, 1], [0, 1, 0, 0, 0, 0, 0]])
    mem, mm = pool_lines(h, mask, cont)
    assert mem.shape == (2, encoder_pad_len(4), 5) and mm.dtype == mask.dtype
    assert mm[0].tolist()[:5] == [1, 1, 1, 1, 0] and mm[1].tolist()[:4] == [1, 1, 1, 0]
    torch.testing.assert_close(mem[0, :4], torch.stack([h[0, 0], h[0, 1:4].mean(0), h[0, 4], h[0, 5:7].mean(0)]))
    torch.testing.assert_close(mem[1, :3], torch.stack([h[1, 0:2].mean(0), h[1, 2], h[1, 3]]))
    assert float(mem[0, 4:].abs().sum()) == 0 and float(mem[1, 3:].abs().sum()) == 0
    mem[mm.bool()].sum().backward()
    assert float(h.grad[1, 4:].abs().sum()) == 0 and float(h.grad[0].abs().min()) > 0  # padding gets no gradient
    with pytest.raises(ValueError):
        pool_lines(h.detach(), mask, torch.tensor([[0] * 7, [0, 0, 0, 0, 1, 0, 0]]))


def _tiny_t5gemma2():
    from transformers.models.t5gemma2.configuration_t5gemma2 import (
        T5Gemma2Config,
        T5Gemma2DecoderConfig,
        T5Gemma2EncoderConfig,
    )
    from transformers.models.t5gemma2.modeling_t5gemma2 import (
        T5Gemma2ForConditionalGeneration,
    )
    common = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2, "num_attention_heads": 2,
              "num_key_value_heads": 1, "head_dim": 16, "sliding_window": 4, "layer_types": ["sliding_attention", "full_attention"],
              "query_pre_attn_scalar": 16, "dropout_rate": 0.0, "attention_dropout": 0.0}
    cfg = T5Gemma2Config(encoder=T5Gemma2EncoderConfig(text_config=common), decoder=T5Gemma2DecoderConfig(**common),
                         attn_implementation="sdpa")
    torch.manual_seed(0)
    return T5Gemma2ForConditionalGeneration(cfg).eval()


def _batch(cont):
    enc_ids = torch.tensor([[2, 5, 6, 7, 8, 9, 10, 11, 12], [2, 13, 14, 15, 16, 17, 0, 0, 0]])
    enc_mask = (enc_ids != 0).long()
    dec_ids = torch.tensor([[2, 20, 21, 22], [2, 23, 24, 0]])
    dec_mask = (dec_ids != 0).long()
    labels = torch.tensor([[20, 21, 22, 1], [23, 24, 1, -100]])
    return {"enc_ids": enc_ids, "enc_mask": enc_mask, "enc_cont": torch.tensor(cont), "dec_ids": dec_ids,
            "dec_mask": dec_mask, "labels": labels}


def test_pooling_nothing_gives_the_native_forward_exactly():
    from src.train.train import hf_task_loss
    m = _tiny_t5gemma2()
    b = _batch([[0] * 9, [0] * 9])
    with torch.no_grad():
        pooled, n1 = hf_task_loss(m, b, torch.device("cpu"), None)
        native, n2 = hf_task_loss(m, {k: v for k, v in b.items() if k != "enc_cont"}, torch.device("cpu"), None)
    assert n1 == n2 == 7
    torch.testing.assert_close(pooled, native)


def test_pooled_loss_reads_the_pooled_memory_and_trains_the_encoder():
    from transformers.modeling_outputs import BaseModelOutput

    from src.train.pooled import pool_lines
    from src.train.train import hf_task_loss
    m = _tiny_t5gemma2()
    b = _batch([[0, 0, 1, 1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0, 0, 0, 0]])
    with torch.no_grad():
        loss, _ = hf_task_loss(m, b, torch.device("cpu"), None)
        states = m.get_encoder()(input_ids=b["enc_ids"], attention_mask=b["enc_mask"]).last_hidden_state
        mem, mm = pool_lines(states, b["enc_mask"], b["enc_cont"])
        assert mm.sum(1).tolist() == [5, 4]
        out = m.model(encoder_outputs=BaseModelOutput(last_hidden_state=mem), attention_mask=mm, decoder_input_ids=b["dec_ids"],
                      decoder_attention_mask=b["dec_mask"]).last_hidden_state
        lab = b["labels"]
        ref = torch.nn.functional.cross_entropy(m.lm_head(out[lab != -100]).float(), lab[lab != -100], reduction="sum")
        native, _ = hf_task_loss(m, {k: v for k, v in b.items() if k != "enc_cont"}, torch.device("cpu"), None)
    torch.testing.assert_close(loss.float(), ref, rtol=1e-4, atol=1e-4)
    assert abs(float(loss) - float(native)) > 1e-4  # pooling changed what the decoder read
    m.train()
    loss, _ = hf_task_loss(m, b, torch.device("cpu"), None)
    loss.backward()
    enc_q = next(p for n, p in m.named_parameters() if "encoder" in n and "q_proj" in n)
    assert enc_q.grad is not None and float(enc_q.grad.abs().sum()) > 0


def test_generation_from_pooled_memory_follows_the_trained_forward():
    from src.train.pooled import pooled_memory
    m = _tiny_t5gemma2()
    b = _batch([[0, 0, 1, 1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0, 0, 0, 0]])
    with torch.no_grad():
        enc_out, mm = pooled_memory(m, b["enc_ids"], b["enc_mask"], b["enc_cont"])
        gen = m.generate(encoder_outputs=enc_out, attention_mask=mm, max_new_tokens=6, do_sample=False, num_beams=1,
                         decoder_start_token_id=2, eos_token_id=63, pad_token_id=0)
        # teacher-forcing the generated tokens through the training forward picks the same next tokens
        out = m.model(encoder_outputs=enc_out, attention_mask=mm, decoder_input_ids=gen[:, :-1]).last_hidden_state
    assert torch.equal(m.lm_head(out).argmax(-1), gen[:, 1:])


def test_collate_carries_marks_aligned_with_the_encoder_side_and_the_cache_keeps_them(tmp_path):
    import numpy as np

    from src.train.data import Example, _load_cache, _save_cache, collate_encdec
    ex = [Example("a", "messy", np.arange(2, 12, dtype=np.int32), 7, np.array([0, 0, 1, 1, 0, 1, 0], dtype=np.int8)),
          Example("b", "messy", np.arange(2, 8, dtype=np.int32), 4, np.array([0, 1, 1, 0], dtype=np.int8))]
    b = collate_encdec(ex, [0, 1], 0, 2)
    assert b["enc_cont"].tolist() == [[0, 0, 1, 1, 0, 1, 0], [0, 1, 1, 0, 0, 0, 0]]
    assert b["enc_mask"].tolist()[1] == [1, 1, 1, 1, 0, 0, 0]
    _save_cache(tmp_path / "c.pt", ex, {})
    back, _ = _load_cache(tmp_path / "c.pt")
    assert [e.pool_cont.tolist() for e in back] == [e.pool_cont.tolist() for e in ex]
    assert "enc_cont" not in collate_encdec([Example("c", "messy", np.arange(2, 8, dtype=np.int32), 4)], [0], 0, 2)
    with pytest.raises(ValueError):
        collate_encdec([ex[0], Example("c", "messy", np.arange(2, 8, dtype=np.int32), 4)], [0, 1], 0, 2)


def test_span_check_catches_a_newline_followed_by_the_next_number_inside_an_utterance():
    from src.train.data import pooled_line_spans, pooled_spans_match
    lines = ["host_1: one\n2. fake", "guest_1: two"]
    p = _prompt(lines)
    assert len(pooled_line_spans(p)) == len(lines)  # counting alone is fooled
    assert not pooled_spans_match(p, lines)
    assert pooled_spans_match(_prompt(LINES), LINES)


def test_pool_lines_refuses_a_row_that_opens_mid_group():
    from src.train.pooled import pool_lines
    with pytest.raises(ValueError):
        pool_lines(torch.zeros(1, 3, 2), torch.ones(1, 3, dtype=torch.long), torch.tensor([[1, 0, 0]]))


def test_pool_lines_is_refused_on_any_arch_but_the_native_pair():
    from src.train.config import TrainConfig
    from src.train.train import load_model
    cfg = TrainConfig.model_validate({"experiment": "e5-merged-attention", "name": "x", "data": {},
                                      "model": {"base": "google/t5gemma-2-1b-1b", "arch": "merged", "pool_lines": True}})
    try:
        with pytest.raises(SystemExit, match="pool_lines"):
            load_model(cfg, torch.device("cpu"))
    except OSError:
        pytest.skip("T5Gemma 2 tokenizer not in the local cache")


def test_v1_lines_pool_after_their_number_and_colon():
    from src import prompts
    from src.synthesis.label import numbered
    from src.train.data import (
        PROMPT_DEFAULT,
        SEP,
        pooled_line_spans,
        pooled_spans_match,
    )
    lines = ["agent: Hello, how can I help?", "customer: I want to: cancel", "agent: Sure"]
    p = prompts.render(PROMPT_DEFAULT, speakers="agent, customer", transcript=numbered(lines), question="Was it resolved?",
                       context="", options="- yes: it was\n- no: it was not", tags_rule="", values="yes | no",
                       tag_field="") + SEP
    spans = pooled_line_spans(p)
    assert [p[s:e] for s, e in spans] == [" agent: Hello, how can I help?\n", " customer: I want to: cancel\n", " agent: Sure"]
    assert pooled_spans_match(p, lines, "general_qa") and not pooled_spans_match(p, lines, "podcast")
    assert pooled_spans_match(_prompt(LINES), LINES, "podcast") and not pooled_spans_match(_prompt(LINES), LINES, "general_qa")
