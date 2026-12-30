"""
rnn_lib.py
----------
Reusable helper module for a PyTorch sequence-classification project built
around recurrent architectures: data loading and tokenization, a from-scratch
custom RNN cell/layer with explicit masking of padded timesteps, LSTM/GRU
classifiers built on `torch.nn.LSTM` / `torch.nn.GRU` with PyTorch's
`pack_padded_sequence` / `pad_packed_sequence` utilities, a shared training
loop, and evaluation metrics (via scikit-learn where a suitable metric exists).

Task: binary sentiment classification (many-to-one) on short, independent
review sentences. Unlike the time series projects, there is no temporal order
between examples here, so an ordinary stratified random train/val/test split
is the *correct* choice, not a walk-forward split -- walk-forward validation
matters specifically when examples are chronologically dependent, which these
sentences are not.
"""

from __future__ import annotations

import random
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

PAD_IDX = 0
UNK_IDX = 1


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data loading and tokenization
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def load_sentiment_sentences(paths: list[str]) -> tuple[list[str], list[int], list[str]]:
    """Load the UCI sentiment-labelled-sentences files (tab-separated
    `sentence<TAB>label`). Returns parallel lists of raw text, integer
    label (0/1), and a `source` tag (the file's base name) so the source
    website can be inspected as a metadata column if needed.
    """
    texts, labels, sources = [], [], []
    for path in paths:
        source = path.split("/")[-1].split("\\")[-1].replace("_labelled.txt", "")
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                sentence, _, label = line.rpartition("\t")
                texts.append(sentence)
                labels.append(int(label))
                sources.append(source)
    return texts, labels, sources


class Vocabulary:
    """A minimal word-to-index vocabulary, fit on a token stream.

    Deliberately fit on the *training split only* -- fitting a vocabulary
    (or any other statistic) on the full dataset before splitting would leak
    information about validation/test examples' exact wording into what the
    model's input representation can even encode.
    """

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: dict[str, int] = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}

    def fit(self, tokenized_texts: list[list[str]]) -> "Vocabulary":
        counts = Counter(tok for toks in tokenized_texts for tok in toks)
        for word, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if count >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = len(self.word2idx)
        return self

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.word2idx.get(tok, UNK_IDX) for tok in tokens]

    def __len__(self) -> int:
        return len(self.word2idx)


# ---------------------------------------------------------------------------
# Dataset / collate (padding -> the raw material for masking)
# ---------------------------------------------------------------------------

class SentenceDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: Vocabulary, max_len: int = 40):
        # a text with no recognizable tokens becomes a single <unk>, because
        # `pack_padded_sequence` does not accept empty sequences
        self.encoded = [vocab.encode(tokenize(t))[:max_len] or [UNK_IDX] for t in texts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        ids = self.encoded[idx]
        return torch.tensor(ids, dtype=torch.long), len(ids), torch.tensor(self.labels[idx], dtype=torch.float32)


def collate_batch(batch):
    """Pad a batch of variable-length token-id sequences to the batch's own
    max length. Returns the padded ids, the true (pre-padding) length of
    each sequence, and the labels. `lengths` is what every model below uses
    to mask out (custom RNN) or skip entirely (packed LSTM/GRU) the padded
    positions. The order of the examples is kept, so predictions from an
    unshuffled loader line up with the dataset.
    """
    ids, lengths, labels = zip(*batch)
    padded = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=PAD_IDX)
    return padded, torch.tensor(lengths, dtype=torch.long), torch.stack(labels)


# ---------------------------------------------------------------------------
# Custom RNN cell and layer, built from scratch
# ---------------------------------------------------------------------------

class CustomRNNCell(nn.Module):
    """A single vanilla-RNN recurrence step, implemented directly from the
    defining equation rather than via `nn.RNNCell`:

        h_t = tanh(W_x x_t + W_h h_{t-1} + b)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_to_hidden = nn.Linear(input_size, hidden_size)
        self.hidden_to_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.input_to_hidden(x_t) + self.hidden_to_hidden(h_prev))


class CustomRNN(nn.Module):
    """Runs `CustomRNNCell` over a padded batch of sequences, explicitly
    masking out padded timesteps: at any timestep past a given sequence's
    true length, that sequence's hidden state is simply held at its last
    real value rather than updated with the (meaningless) padding input.
    Without this masking, the final hidden state returned for a short
    sequence in a batch padded to a longer max length would silently be
    corrupted by however many extra padding steps it was run through.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = CustomRNNCell(input_size, hidden_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        lengths = lengths.to(x.device)
        h_t = x.new_zeros(batch_size, self.hidden_size)
        for t in range(seq_len):
            h_new = self.cell(x[:, t, :], h_t)
            active = (lengths > t).float().unsqueeze(1)  # 1 for real tokens, 0 for padding
            h_t = active * h_new + (1 - active) * h_t
        return h_t  # final hidden state, correctly frozen at each sequence's true last step


class CustomRNNClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int, num_classes: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.rnn = CustomRNN(embed_dim, hidden_size)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(ids)
        h_final = self.rnn(embedded, lengths)
        return self.classifier(h_final).squeeze(-1)


# ---------------------------------------------------------------------------
# LSTM / GRU classifiers (off-the-shelf nn.LSTM / nn.GRU + packed sequences)
# ---------------------------------------------------------------------------

class _PackedRecurrentClassifier(nn.Module):
    """Shared scaffolding for the LSTM and GRU classifiers: embed, run the
    recurrent layer over a `pack_padded_sequence`-wrapped batch (so PyTorch
    itself skips computation on padded steps and returns exactly each
    sequence's true final hidden state -- an off-the-shelf alternative to
    `CustomRNN`'s manual masking loop), then classify from that final state.
    """

    recurrent_cls: type

    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int, num_classes: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.rnn = self.recurrent_cls(embed_dim, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self._run_rnn(packed)
        h_final = h_n[-1]  # last layer's final hidden state, shape (batch, hidden_size)
        return self.classifier(h_final).squeeze(-1)

    def _run_rnn(self, packed):
        raise NotImplementedError


class LSTMClassifier(_PackedRecurrentClassifier):
    recurrent_cls = nn.LSTM

    def _run_rnn(self, packed):
        _, (h_n, _c_n) = self.rnn(packed)
        return None, h_n


class GRUClassifier(_PackedRecurrentClassifier):
    recurrent_cls = nn.GRU

    def _run_rnn(self, packed):
        _, h_n = self.rnn(packed)
        return None, h_n


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, device, optimizer=None) -> dict:
    """One pass over `loader`. If `optimizer` is given, trains (backward +
    step); otherwise runs in eval mode with no gradient tracking. Returns
    the loss averaged over examples (`criterion` must average within a
    batch) and, when training, the average `first_token_gradient_ratio`
    over batches, which shows how much learning signal reaches the start of
    a sentence.
    """
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n_examples, ratios = 0.0, 0, []

    for ids, lengths, labels in loader:
        ids, lengths, labels = ids.to(device), lengths.to(device), labels.to(device)
        with torch.set_grad_enabled(is_train):
            if is_train:
                optimizer.zero_grad()
                loss, ratio = backward_with_gradient_ratio(model, ids, lengths, labels, criterion)
                ratios.append(ratio)
                optimizer.step()
            else:
                loss = criterion(model(ids, lengths), labels)
        total_loss += loss.item() * len(labels)
        n_examples += len(labels)

    return {"loss": total_loss / n_examples, "grad_ratio": float(np.nanmean(ratios)) if ratios else float("nan")}


def backward_with_gradient_ratio(model, ids, lengths, labels, criterion) -> tuple[torch.Tensor, float]:
    """Forward and backward pass that also returns `first_token_gradient_ratio`.
    Gradients accumulate on the model's parameters as usual.
    """
    captured = []

    def keep_grad(_module, _inputs, output):
        output.retain_grad()
        captured.append(output)

    handle = model.embedding.register_forward_hook(keep_grad)
    try:
        loss = criterion(model(ids, lengths), labels)
    finally:
        handle.remove()
    loss.backward()
    return loss.detach(), first_token_gradient_ratio(captured[0].grad, lengths)


def first_token_gradient_ratio(embedded_grad: torch.Tensor, lengths: torch.Tensor, min_len: int = 5) -> float:
    """How much of the learning signal survives the trip back to the first
    token: the gradient norm at each sequence's first token divided by the
    norm at its last token (median over sequences of at least `min_len`
    tokens; NaN if there are none).

    The gradient has to travel back through every timestep to reach the first
    token, so a ratio shrinking towards zero as sequences get longer *is* the
    vanishing-gradient problem. The gradient of the embedding weights would
    not show this: it sums over all tokens, and the last ones dominate.
    """
    norms = embedded_grad.norm(dim=2)
    last = norms.gather(1, (lengths.to(norms.device) - 1).unsqueeze(1)).squeeze(1)
    keep = (lengths.to(norms.device) >= min_len) & (last > 0)
    if not keep.any():
        return float("nan")
    return float((norms[keep, 0] / last[keep]).median().item())


@torch.no_grad()
def collect_predictions(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Predicted probabilities and true labels, in the loader's order."""
    model.eval()
    all_probs, all_labels = [], []
    for ids, lengths, labels in loader:
        ids, lengths = ids.to(device), lengths.to(device)
        logits = model(ids, lengths)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


# ---------------------------------------------------------------------------
# Evaluation metrics (off-the-shelf: sklearn.metrics)
# ---------------------------------------------------------------------------

def evaluate_classifier(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "auroc": roc_auc_score(labels, probs),
    }
