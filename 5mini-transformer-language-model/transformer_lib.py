"""
transformer_lib.py
-------------------
Reusable helper module for a from-scratch mini-Transformer: manually
implemented scaled dot-product / multi-head attention (used for self-attention
in an encoder, causal self-attention in a decoder, and cross-attention between
the two), sinusoidal positional encoding, encoder/decoder blocks, two full
models (a decoder-only causal language model, and a small encoder-decoder
sequence-to-sequence model), masking utilities, training loops, and
autoregressive generation/decoding.

Two tasks live on top of this module (see the notebook):
  1. Character-level language modeling on real text (decoder-only `MiniGPT`),
     exercising causal masking and open-ended generation.
  2. A tiny synthetic sequence-to-sequence task (`Seq2SeqTransformer`),
     exercising padding masking, cross-attention, and encoder-decoder
     generation -- the parts of the Week 5 topic list a decoder-only model
     alone cannot demonstrate.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 0) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Scaled dot-product attention, implemented manually
# ---------------------------------------------------------------------------

def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, computed directly
    from the definition (no `torch.nn.functional.scaled_dot_product_attention`
    or `nn.MultiheadAttention`).

    Shapes: q, k, v are (batch, heads, seq_len_q_or_kv, d_k). `mask`, if
    given, is broadcastable to (batch, heads, seq_len_q, seq_len_kv) and is
    1/True where attention is *allowed*, 0/False where it must be blocked
    (padding positions, or -- for causal masking -- future positions).

    Returns the attended output and the attention-weight matrix itself
    (kept, rather than discarded, so it can be inspected/visualized -- the
    weights *are* "attention as a weighted average" made concrete).
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    output = torch.matmul(weights, v)
    return output, weights


class MultiHeadAttention(nn.Module):
    """Multi-head attention built directly on `scaled_dot_product_attention`.

    A single instance serves three different roles depending on what it is
    called with: encoder self-attention (query=key=value=encoder input),
    causal decoder self-attention (query=key=value=decoder input, with a
    causal mask), and cross-attention (query=decoder state, key=value=encoder
    output) -- the mechanism is identical in all three; only the inputs and
    mask differ.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.last_attn_weights: torch.Tensor | None = None  # cached for visualization

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (batch, heads, seq_len, d_k)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq_len, d_k = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, heads * d_k)

    def forward(
        self, query_input: torch.Tensor, key_input: torch.Tensor, value_input: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._split_heads(self.w_q(query_input))
        k = self._split_heads(self.w_k(key_input))
        v = self._split_heads(self.w_v(value_input))

        attended, weights = scaled_dot_product_attention(q, k, v, mask=mask)
        self.last_attn_weights = weights.detach()

        merged = self._merge_heads(attended)
        return self.dropout(self.w_o(merged))


# ---------------------------------------------------------------------------
# Sinusoidal positional encoding
# ---------------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    """The original Transformer's fixed (non-learned) positional encoding:

        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Precomputed once up to `max_len` and simply added to the token
    embeddings -- this is what lets an otherwise permutation-invariant
    self-attention mechanism tell positions apart.
    """

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model), not a trained parameter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


# ---------------------------------------------------------------------------
# Feed-forward block
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Encoder / decoder blocks (pre-norm: LayerNorm before each sub-layer, the
# modern, more training-stable variant used from GPT-2 onward; the original
# Transformer paper used post-norm instead)
# ---------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.self_attn(normed, normed, normed, mask=src_mask)
        x = x + self.ff(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    """Causal self-attention, then (optionally) cross-attention over encoder
    output, then a feed-forward layer -- all pre-norm, all residual.
    `encoder_output=None` degrades this to a decoder-only block (no
    cross-attention sub-layer applied), which is exactly what `MiniGPT` uses.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1, use_cross_attn: bool = True):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.use_cross_attn = use_cross_attn
        if use_cross_attn:
            self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
            self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, causal_mask: torch.Tensor,
        encoder_output: torch.Tensor | None = None, cross_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.self_attn(normed, normed, normed, mask=causal_mask)
        if self.use_cross_attn and encoder_output is not None:
            normed = self.norm2(x)
            x = x + self.cross_attn(normed, encoder_output, encoder_output, mask=cross_mask)
        x = x + self.ff(self.norm3(x))
        return x


# ---------------------------------------------------------------------------
# Masking utilities
# ---------------------------------------------------------------------------

def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """Lower-triangular boolean mask, shape (1, 1, seq_len, seq_len):
    position i may attend to positions <= i only. Broadcasts over batch and
    heads inside `scaled_dot_product_attention`.
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
    return mask.unsqueeze(0).unsqueeze(0)


def padding_mask_from_lengths(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Boolean mask, shape (batch, 1, 1, max_len): True at real-token
    positions, False at padding -- broadcasts over the query dimension so
    every query position is blocked from attending to *key* padding.
    Every sequence needs at least one real token: with nothing to attend to,
    the softmax would return NaN.
    """
    if (lengths < 1).any():
        raise ValueError("every sequence must contain at least one token")
    device = lengths.device
    positions = torch.arange(max_len, device=device).unsqueeze(0)
    mask = positions < lengths.unsqueeze(1)
    return mask.unsqueeze(1).unsqueeze(1)


def combine_causal_and_padding(causal: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
    """Both must hold: allowed only if not-in-the-future AND not-padding."""
    return causal & padding


# ---------------------------------------------------------------------------
# Weight initialization
# ---------------------------------------------------------------------------

def _init_weights(module: nn.Module) -> None:
    """Standard small-Transformer initialization (as popularized by GPT-2):
    weights ~ N(0, 0.02), biases zeroed. PyTorch's own default init for
    `nn.Embedding` is N(0, 1) -- fine on its own, but here the embedding
    weight is *tied* to the final output projection (see `MiniGPT` /
    `Seq2SeqTransformer`), so an untamed N(0,1) embedding scale directly
    inflates the initial logits' magnitude, producing an over-confident,
    badly-calibrated softmax and a much larger (and slower to descend)
    initial loss than a ~log(vocab_size) random baseline.
    """
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


# ---------------------------------------------------------------------------
# MiniGPT: decoder-only causal language model
# ---------------------------------------------------------------------------

class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, num_heads: int = 4, num_layers: int = 4,
                 d_ff: int = 512, max_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_model, num_heads, d_ff, dropout, use_cross_attn=False) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # weight tying (embedding <-> output projection)
        self.d_model = d_model
        self.apply(_init_weights)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.size(1)
        x = self.token_embedding(token_ids) * math.sqrt(self.d_model)
        x = self.dropout(self.pos_encoding(x))
        mask = causal_mask(seq_len, device=token_ids.device)
        for block in self.blocks:
            x = block(x, causal_mask=mask)
        x = self.final_norm(x)
        return self.lm_head(x)  # (batch, seq_len, vocab_size)


@torch.no_grad()
def generate(model: MiniGPT, prompt_ids: list[int], max_new_tokens: int, device,
             temperature: float = 1.0, top_k: int | None = None) -> list[int]:
    """Autoregressive generation: repeatedly feed the sequence so far back
    through the model (recomputing the full forward pass each step -- no KV
    caching, an intentional simplification appropriate for a "mini" model;
    KV caching is a Week 6 efficient-inference topic), take the next-token
    distribution at the last position, and sample from it.
    """
    model.eval()
    ids = list(prompt_ids)
    max_len = model.pos_encoding.pe.size(1)
    for _ in range(max_new_tokens):
        context = ids[-max_len:]
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(x)[0, -1, :] / max(temperature, 1e-6)
        if top_k is not None:
            top_vals, top_idx = torch.topk(logits, top_k)
            probs = torch.zeros_like(logits).scatter_(0, top_idx, F.softmax(top_vals, dim=-1))
        else:
            probs = F.softmax(logits, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1).item())
        ids.append(next_id)
    return ids


# ---------------------------------------------------------------------------
# Seq2SeqTransformer: small encoder-decoder model (for the toy task)
# ---------------------------------------------------------------------------

class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, num_heads: int = 4, num_layers: int = 2,
                 d_ff: int = 128, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout)
        self.encoder_blocks = nn.ModuleList([EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_blocks = nn.ModuleList(
            [DecoderBlock(d_model, num_heads, d_ff, dropout, use_cross_attn=True) for _ in range(num_layers)]
        )
        # pre-norm blocks leave their output unnormalized, so both stacks need a
        # final LayerNorm: the encoder's output feeds every cross-attention layer
        self.encoder_norm = nn.LayerNorm(d_model)
        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.output_proj.weight = self.embedding.weight
        self.d_model = d_model
        self.apply(_init_weights)

    def encode(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(src_ids) * math.sqrt(self.d_model)
        x = self.dropout(self.pos_encoding(x))
        for block in self.encoder_blocks:
            x = block(x, src_mask=src_mask)
        return self.encoder_norm(x)

    def decode(self, tgt_ids: torch.Tensor, encoder_output: torch.Tensor,
               tgt_causal_mask: torch.Tensor, cross_mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tgt_ids) * math.sqrt(self.d_model)
        x = self.dropout(self.pos_encoding(x))
        for block in self.decoder_blocks:
            x = block(x, causal_mask=tgt_causal_mask, encoder_output=encoder_output, cross_mask=cross_mask)
        x = self.final_norm(x)
        return self.output_proj(x)

    def forward(self, src_ids, src_lengths, tgt_ids, src_max_len) -> torch.Tensor:
        src_pad_mask = padding_mask_from_lengths(src_lengths, src_max_len)
        encoder_output = self.encode(src_ids, src_mask=src_pad_mask)

        tgt_len = tgt_ids.size(1)
        # targets may be padded at the end: the causal mask already keeps real
        # positions from seeing that padding, and the loss ignores it
        tgt_mask = causal_mask(tgt_len, device=tgt_ids.device)
        return self.decode(tgt_ids, encoder_output, tgt_causal_mask=tgt_mask, cross_mask=src_pad_mask)


@torch.no_grad()
def generate_seq2seq(model: Seq2SeqTransformer, src_ids: list[int],
                      sos_idx: int, eos_idx: int, max_len: int, device) -> list[int]:
    """Generate from a single, already-unpadded source sequence. Unlike
    training (which batches multiple sequences and so needs `src_max_len`
    padding plus a matching padding mask), a single sequence at inference
    time has no padding at all -- its padding mask is trivially all-True,
    sized to its own actual length, not to some other batch's max length.
    """
    model.eval()
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_lengths = torch.tensor([len(src_ids)], device=device)
    src_pad_mask = padding_mask_from_lengths(src_lengths, max_len=len(src_ids))
    encoder_output = model.encode(src, src_mask=src_pad_mask)

    tgt_ids = [sos_idx]
    for _ in range(max_len):
        tgt = torch.tensor([tgt_ids], dtype=torch.long, device=device)
        tgt_mask = causal_mask(len(tgt_ids), device=device)
        logits = model.decode(tgt, encoder_output, tgt_causal_mask=tgt_mask, cross_mask=src_pad_mask)
        next_id = int(logits[0, -1, :].argmax().item())
        tgt_ids.append(next_id)
        if next_id == eos_idx:
            break
    return tgt_ids[1:]  # drop the leading <sos>


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------

def train_lm_epoch(model: MiniGPT, loader, optimizer, device) -> float:
    """One pass over `loader`; returns the loss averaged over all tokens."""
    model.train()
    total_loss, n_tokens = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * y.numel()
        n_tokens += y.numel()
    return total_loss / n_tokens


@torch.no_grad()
def evaluate_lm(model: MiniGPT, loader, device) -> float:
    """Loss averaged over all tokens, without training."""
    model.eval()
    total_loss, n_tokens = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += loss.item() * y.numel()
        n_tokens += y.numel()
    return total_loss / n_tokens


def train_seq2seq_epoch(model: Seq2SeqTransformer, loader, optimizer, device, src_max_len: int, pad_idx: int) -> float:
    """One pass over `loader`; returns the loss averaged over all non-padding tokens."""
    model.train()
    total_loss, n_tokens = 0.0, 0
    for src, src_len, tgt_in, tgt_out in loader:
        src, src_len, tgt_in, tgt_out = src.to(device), src_len.to(device), tgt_in.to(device), tgt_out.to(device)
        logits = model(src, src_len, tgt_in, src_max_len=src_max_len)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=pad_idx)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        n_real = (tgt_out != pad_idx).sum().item()
        total_loss += loss.item() * n_real
        n_tokens += n_real
    return total_loss / n_tokens


@torch.no_grad()
def evaluate_seq2seq(model: Seq2SeqTransformer, loader, device, src_max_len: int, pad_idx: int) -> float:
    """Loss averaged over all non-padding tokens, without training."""
    model.eval()
    total_loss, n_tokens = 0.0, 0
    for src, src_len, tgt_in, tgt_out in loader:
        src, src_len, tgt_in, tgt_out = src.to(device), src_len.to(device), tgt_in.to(device), tgt_out.to(device)
        logits = model(src, src_len, tgt_in, src_max_len=src_max_len)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=pad_idx)
        n_real = (tgt_out != pad_idx).sum().item()
        total_loss += loss.item() * n_real
        n_tokens += n_real
    return total_loss / n_tokens
