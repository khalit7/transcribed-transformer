"""E4-pooled: a native T5Gemma 2 encoder-decoder whose decoder reads one vector per transcript line.

The encoder reads the whole prompt exactly as in E4. Its output states are then pooled before the decoder sees them:
the tokens of each transcript line's content (everything after the line's `<n>.` on v2 or `<n>:` on v1: the speaker tag, the utterance and the
newline that ends it, which the last line does not have) are averaged into one vector, and every other prompt token keeps its own state (the frame and
instructions, the question, its options, and each line's number, so the evidence line numbers stay readable token by
token). The decoder then reads that shorter memory through its own merged attention, unchanged. No new weights.

Which tokens pool together is decided from the prompt's text (data.pooled_line_spans, data.pool_marks) and carried as
`enc_cont`: 1 where a token continues the pooled group of the token before it, 0 where it opens a new memory position.
"""

import torch

from src.train.data import encoder_pad_len


def pool_lines(h: torch.Tensor, mask: torch.Tensor, cont: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of the encoder states over each pooled group, in prompt order.

    h: (B, N, D) encoder states; mask: (B, N) 1 at real tokens; cont: (B, N) 1 where a token continues the group of the
    token before it. Returns the memory (B, M, D) in h's dtype (sums taken in fp32) and its mask (B, M). M is padded
    with encoder_pad_len, so every row, the longest included, ends in at least one masked position (BUG-2: the eval-mode
    SDPA kernels go wrong on some unpadded shapes; see data.encoder_pad_len). Padding tokens go to a discarded slot.
    """
    b, n, d = h.shape
    real = mask.bool()
    opens = real & ~cont.bool()
    if bool((cont.bool() & ~real).any()):
        raise ValueError("pool_lines: a padding position is marked as continuing a group")
    slot = opens.long().cumsum(1) - 1  # the memory position each real token falls in
    if bool((real & (slot < 0)).any()):
        raise ValueError("pool_lines: a row's first real token is marked as continuing a group")
    n_slots = opens.sum(1)
    m = encoder_pad_len(int(n_slots.max()))
    slot = torch.where(real, slot, torch.full_like(slot, m))  # padding: the extra slot m, dropped below
    flat = (slot + torch.arange(b, device=h.device).unsqueeze(1) * (m + 1)).reshape(-1)
    sums = torch.zeros(b * (m + 1), d, device=h.device, dtype=torch.float32).index_add_(0, flat, h.reshape(b * n, d).float())
    count = torch.zeros(b * (m + 1), device=h.device, dtype=torch.float32).index_add_(0, flat, real.reshape(-1).float())
    sums, count = sums.view(b, m + 1, d)[:, :m], count.view(b, m + 1)[:, :m]
    pooled = (sums / count.clamp(min=1).unsqueeze(-1)).to(h.dtype)
    pmask = (torch.arange(m, device=h.device).unsqueeze(0) < n_slots.unsqueeze(1)).to(mask.dtype)
    return pooled, pmask


def pooled_memory(hf, enc_ids: torch.Tensor, enc_mask: torch.Tensor, enc_cont: torch.Tensor):
    """The T5Gemma 2 encoder over the full prompt, then pool_lines: (encoder outputs for the decoder, memory mask)."""
    from transformers.modeling_outputs import BaseModelOutput

    states = hf.get_encoder()(input_ids=enc_ids, attention_mask=enc_mask, return_dict=True).last_hidden_state
    mem, mmask = pool_lines(states, enc_mask, enc_cont)
    return BaseModelOutput(last_hidden_state=mem), mmask
