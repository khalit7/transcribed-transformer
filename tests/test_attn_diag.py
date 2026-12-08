"""The attention diagnostic (src/train/attn_diag.py): what it records is the encoder share it claims to be."""

import pytest

torch = pytest.importorskip("torch")

from tests.test_merged import LAYER_TYPES, _tiny


def _one():
    enc = (torch.tensor([[2, 5, 6, 7, 8, 9, 0, 0]]), torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]]))  # padded, as evaluation pads
    dec = (torch.tensor([[2, 11, 12, 13, 14]]), torch.ones((1, 5), dtype=torch.long))
    return enc, dec


def _brute(m, enc, dec) -> list[float]:
    """Each layer's encoder share computed from scratch in float64: its own q/k projections, norms and rotary on the
    decoder side, k_proj/k_norm on the stitched states, causal (windowed in sliding layers) over decoder keys, open over
    real encoder positions."""
    from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb
    (ei, em), (di, _) = enc, dec
    inputs = {}
    hooks = [layer.self_attn.register_forward_pre_hook(lambda mod, a, kw, i=i: inputs.__setitem__(i, kw["hidden_states"] if "hidden_states" in kw else a[0]), with_kwargs=True)
             for i, layer in enumerate(m.decoder.layers)]
    with torch.no_grad():
        m(ei, em, di, torch.ones_like(di))
    for h in hooks:
        h.remove()
    states = m.encode(ei, em)
    t, s = di.shape[1], ei.shape[1]
    pos = torch.arange(t)[None]
    out = []
    for i, layer in enumerate(m.decoder.layers):
        a = layer.self_attn
        x = inputs[i]
        hd = a.head_dim
        q = a.q_norm(a.q_proj(x).view(1, t, -1, hd).transpose(1, 2))
        k = a.k_norm(a.k_proj(x).view(1, t, -1, hd).transpose(1, 2))
        cos, sin = m.decoder.rotary_emb(x, pos, LAYER_TYPES[i])
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        ck = a.k_norm(a.k_proj(states).view(1, s, -1, hd).transpose(1, 2))
        keys = torch.cat([k, ck], 2).double().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        sc = (q.double() @ keys.transpose(-1, -2)) * a.scaling
        qi, ki = torch.arange(t)[:, None], torch.arange(t)[None, :]
        allowed_dec = ki <= qi
        if LAYER_TYPES[i] == "sliding_attention":
            allowed_dec = allowed_dec & (qi - ki < m.config.sliding_window)
        allowed = torch.cat([allowed_dec, em.bool().expand(t, s)], 1)
        w = torch.softmax(sc.masked_fill(~allowed, float("-inf")), -1)
        out.append(float(w[..., t:].sum(-1).mean().detach()))
    return out


def test_recorded_share_matches_a_brute_force_computation():
    from src.train.attn_diag import recording
    m = _tiny()
    enc, dec = _one()
    store: dict = {i: [] for i in range(3)}
    with torch.no_grad(), recording(store):
        m(enc[0], enc[1], dec[0], dec[1])
    got = [store[i][0] for i in range(3)]
    want = _brute(m, enc, dec)
    assert all(0.0 <= g <= 1.0 for g in got)
    assert max(abs(g - w) for g, w in zip(got, want)) < 1e-4, (got, want)
    assert 0.0 < min(got) and max(got) < 1.0  # both sides take mass in this toy


def test_wrapper_leaves_outputs_unchanged_and_is_removed():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from src.train.attn_diag import recording
    m = _tiny()
    enc, dec = _one()
    before_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
    with torch.no_grad():
        plain = m(enc[0], enc[1], dec[0], dec[1])
        store: dict = {i: [] for i in range(3)}
        with recording(store):
            assert ALL_ATTENTION_FUNCTIONS["sdpa"] is not before_fn
            seen = m(enc[0], enc[1], dec[0], dec[1])
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is before_fn and "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping
    torch.testing.assert_close(seen, plain, rtol=0, atol=0)
    with pytest.raises(RuntimeError), recording({}):  # restored on an exception too
        raise RuntimeError
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is before_fn


def test_t5gemma2_decoder_records_the_same_shares_with_the_same_weights():
    """T5Gemma 2's own decoder, given the merged model's weights and its stitched states as encoder output, records the
    same per-layer shares: the T5Gemma 2 path (its own mask builder) is measured the same way. The encoder self-attention
    calls the same SDPA entry and must not be recorded."""
    from transformers.models.t5gemma2.configuration_t5gemma2 import (
        T5Gemma2DecoderConfig,
    )
    from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2Decoder

    from src.train.attn_diag import recording
    m = _tiny()
    g = m.decoder.config
    rcfg = T5Gemma2DecoderConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2,
                                 num_key_value_heads=1, head_dim=16, sliding_window=3, layer_types=LAYER_TYPES,
                                 query_pre_attn_scalar=16, attn_implementation="sdpa", dropout_rate=0.0, attention_dropout=0.0,
                                 rope_parameters=g.rope_parameters, rms_norm_eps=g.rms_norm_eps,
                                 attn_logit_softcapping=g.attn_logit_softcapping, hidden_activation=g.hidden_activation)
    ref = T5Gemma2Decoder(rcfg).eval()
    rename = {"input_layernorm": "pre_self_attn_layernorm", "post_attention_layernorm": "post_self_attn_layernorm"}
    sd = {}
    for k, v in m.decoder.state_dict().items():
        for a, b in rename.items():
            k = k.replace(a, b)
        sd[k] = v
    ref.load_state_dict(sd, strict=False)
    enc, dec = _one()
    ours: dict = {i: [] for i in range(3)}
    theirs: dict = {i: [] for i in range(3)}
    with torch.no_grad():
        with recording(ours):  # the merged model's encoder runs under the wrapper too: only decoder layers may record
            m(enc[0], enc[1], dec[0], dec[1])
        states = m.encode(enc[0], enc[1])
        with recording(theirs):
            ref(input_ids=dec[0], attention_mask=dec[1], encoder_hidden_states=states, encoder_attention_mask=enc[1])
    assert all(len(ours[i]) == len(theirs[i]) == 1 for i in range(3))
    for i in range(3):
        assert abs(ours[i][0] - theirs[i][0]) < 1e-4, (i, ours, theirs)


def test_summary_layer_means():
    from src.train.attn_diag import summarise
    rows = [("0-4k", {0: 0.2, 1: 0.6, 2: 0.4}), ("4-8k", {0: 0.4, 1: 0.8, 2: 0.6})]
    s = summarise(rows, LAYER_TYPES)
    assert s["all"]["per_layer"] == [0.3, 0.7, 0.5] and s["all"]["local_mean"] == 0.4 and s["all"]["global_mean"] == 0.7
    assert s["0-4k"]["n"] == 1 and "8-12k" not in s
