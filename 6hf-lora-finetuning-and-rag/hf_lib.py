"""
hf_lib.py
---------
Reusable helper module for a Hugging Face-based project with two parts:

  Part A - LoRA (PEFT) fine-tuning of a small causal language model
           (DistilGPT2) for domain adaptation to a specific text corpus,
           with perplexity evaluation, inference, and a decoding-strategy
           comparison.
  Part B - A retrieval-augmented generation (RAG) pipeline: dense retrieval
           over chunked passages of the same corpus (sentence-transformers
           embeddings + cosine similarity) feeding a separate instruction-
           tuned sequence-to-sequence model (FLAN-T5-small) as the generator.

Every model-building block here is an off-the-shelf Hugging Face component
(`transformers`, `peft`, `sentence-transformers`) -- this project is about
composing and evaluating them correctly, not reimplementing them, which is
the opposite emphasis from the from-scratch attention/RNN projects earlier
in this series.
"""

from __future__ import annotations

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 0) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data loading and chunking for causal-LM fine-tuning
# ---------------------------------------------------------------------------

def load_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def group_into_blocks(text: str, tokenizer, block_size: int) -> list[list[int]]:
    """Standard "group texts" preprocessing for causal-LM fine-tuning
    (the same approach used by Hugging Face's own `run_clm.py` example):
    tokenize the whole corpus once, then slice the resulting token stream
    into contiguous, non-overlapping blocks of exactly `block_size` tokens.
    Unlike padding each short example separately, this wastes no tokens and
    keeps every training example the same length.
    """
    ids = tokenizer(text)["input_ids"]
    n_blocks = len(ids) // block_size
    ids = ids[: n_blocks * block_size]
    return [ids[i : i + block_size] for i in range(0, len(ids), block_size)]


class BlockDataset(torch.utils.data.Dataset):
    def __init__(self, blocks: list[list[int]]):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict:
        ids = torch.tensor(self.blocks[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


# ---------------------------------------------------------------------------
# LoRA (PEFT) setup
# ---------------------------------------------------------------------------

def build_lora_causal_lm(base_model_name: str, r: int = 8, alpha: int = 16, dropout: float = 0.05):
    """Load a base causal LM and wrap it with a LoRA adapter via `peft`.

    `target_modules=["c_attn"]` targets GPT-2's fused query/key/value
    projection (GPT-2's attention block does not separate them into
    distinct `q_proj`/`k_proj`/`v_proj` linear layers the way many newer
    architectures do). Every other parameter in the base model is frozen;
    only the small low-rank LoRA matrices injected into `c_attn` are trained.
    `fan_in_fan_out=True` tells `peft` that GPT-2 stores this projection as a
    `Conv1D`, whose weight matrix is transposed compared with a linear layer.
    """
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
    lora_config = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        target_modules=["c_attn"], fan_in_fan_out=True, task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    return model


def trainable_param_summary(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total, "trainable_pct": 100 * trainable / total}


# ---------------------------------------------------------------------------
# Perplexity evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_perplexity(model, blocks: list[list[int]], device, batch_size: int = 8) -> float:
    if not blocks:
        raise ValueError("no blocks to evaluate: the text is shorter than one block")
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, len(blocks), batch_size):
        batch = blocks[i : i + batch_size]
        ids = torch.tensor(batch, dtype=torch.long, device=device)
        out = model(input_ids=ids, labels=ids)
        # cross-entropy loss returned by the model is already averaged over
        # (batch * (seq_len - 1)) predicted tokens; recover the token count
        # so multiple batches of possibly different sizes average correctly.
        n_tokens = ids.numel() - ids.size(0)  # each sequence loses 1 token to the shift
        total_loss += out.loss.item() * n_tokens
        total_tokens += n_tokens
    avg_loss = total_loss / total_tokens
    return float(np.exp(avg_loss))


# ---------------------------------------------------------------------------
# Decoding-strategy comparison
# ---------------------------------------------------------------------------

def decode_with_strategies(model, tokenizer, prompt: str, device, max_new_tokens: int = 60) -> dict[str, str]:
    """Generate the same prompt's continuation under several standard
    decoding strategies, returning {strategy_name: generated_text}.

    Beam search is run both plain and with repeated word pairs forbidden
    (`no_repeat_ngram_size=2`), because that rule alone removes the repetition
    that `distinct_n` measures."""
    model.eval()  # dropout would make even greedy decoding random
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    strategies = {
        "greedy": dict(do_sample=False, num_beams=1),
        "beam_search (beams=4)": dict(do_sample=False, num_beams=4),
        "beam_search (beams=4, no repeats)": dict(do_sample=False, num_beams=4, no_repeat_ngram_size=2),
        "top_k (k=50, temp=1.0)": dict(do_sample=True, top_k=50, temperature=1.0),
        "top_p (p=0.9, temp=1.0)": dict(do_sample=True, top_p=0.9, top_k=0, temperature=1.0),
        "top_p (p=0.9, temp=0.6)": dict(do_sample=True, top_p=0.9, top_k=0, temperature=0.6),
    }
    outputs = {}
    for name, kwargs in strategies.items():
        set_seed(0)
        gen_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id, **kwargs
        )
        text = tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        outputs[name] = text
    return outputs


def distinct_n(text: str, n: int) -> float:
    """Distinct-n: the fraction of n-grams in `text` that are unique -- a
    standard, simple proxy for how repetitive vs. diverse a piece of
    generated text is (higher = less repetitive). NaN if the text has fewer
    than `n` words, since there is nothing to measure."""
    tokens = text.split()
    if len(tokens) < n:
        return float("nan")
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


# ---------------------------------------------------------------------------
# RAG: chunking, dense retrieval, prompt construction
# ---------------------------------------------------------------------------

def chunk_for_retrieval(text: str, chunk_size_words: int = 120, overlap_words: int = 20) -> list[str]:
    """Split text into overlapping, word-count-based passages suitable for
    embedding and retrieval. Overlap avoids a fact landing awkwardly split
    right across a chunk boundary in every single chunk that contains it.
    Every word ends up in at least one passage; the last one may be shorter.
    """
    if not 0 <= overlap_words < chunk_size_words:
        raise ValueError(f"overlap_words must be between 0 and {chunk_size_words - 1}, got {overlap_words}")
    words = text.split()
    step = chunk_size_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_size_words]))
        if start + chunk_size_words >= len(words):
            break
    return chunks


def embed_passages(embedder, passages: list[str]) -> np.ndarray:
    return embedder.encode(passages, normalize_embeddings=True, show_progress_bar=False)


def retrieve(query: str, embedder, passage_embeddings: np.ndarray, passages: list[str], top_k: int = 3):
    query_emb = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    scores = passage_embeddings @ query_emb  # cosine similarity, since both sides are L2-normalized
    top_idx = np.argsort(-scores)[:top_k]
    return [(passages[i], float(scores[i])) for i in top_idx]


def build_rag_prompt(question: str, retrieved: list[tuple[str, float]], tokenizer=None, max_tokens: int = 512) -> str:
    """Put the retrieved passages and the question into one prompt.

    If a `tokenizer` is given, the prompt is kept within `max_tokens` by
    shortening the end of the context (the lowest-ranked passage). Leaving
    this to the tokenizer's own truncation would cut the end of the prompt
    instead, which is where the question is.
    """
    def prompt_with(context: str) -> str:
        return f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    words = "\n\n".join(passage for passage, _score in retrieved).split(" ")
    if tokenizer is not None:
        while words and (excess := len(tokenizer(prompt_with(" ".join(words)))["input_ids"]) - max_tokens) > 0:
            # words average well under 3 tokens, so this closes in on the limit without overshooting
            del words[-max(1, excess // 3):]
    return prompt_with(" ".join(words))


@torch.no_grad()
def answer_question(seq2seq_model, seq2seq_tokenizer, question: str, device,
                     embedder=None, passage_embeddings=None, passages=None,
                     use_retrieval: bool = True, top_k: int = 3, max_new_tokens: int = 30):
    """Answer `question` either closed-book (use_retrieval=False, the model
    answers from its own parametric knowledge alone) or RAG-style
    (use_retrieval=True, the model answers conditioned on retrieved
    passages) -- the same generator model either way, so any difference in
    answer quality is attributable to the retrieved context, not a
    different underlying model.
    """
    if use_retrieval:
        retrieved = retrieve(question, embedder, passage_embeddings, passages, top_k=top_k)
        prompt = build_rag_prompt(question, retrieved, tokenizer=seq2seq_tokenizer, max_tokens=512)
    else:
        retrieved = []
        prompt = f"Question: {question}\n\nAnswer:"

    inputs = seq2seq_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    out_ids = seq2seq_model.generate(**inputs, max_new_tokens=max_new_tokens)
    answer = seq2seq_tokenizer.decode(out_ids[0], skip_special_tokens=True)
    return answer, retrieved
