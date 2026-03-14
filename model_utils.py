"""
model_utils.py — Vocabulary, LSTM Language Model, and text-generation helpers.

Architecture
------------
* Vocabulary  : word-level tokenizer + encode/decode
* LSTMLanguageModel : 2-layer LSTM → linear head over vocab
* generate_response : top-k sampling with temperature
* load_model / save_model : persistence helpers
"""

import os
import re
import pickle
import json
import random
import logging
from collections import Counter
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Vocabulary
# ─────────────────────────────────────────────────────────────────────────────

class Vocabulary:
    """
    Word-level vocabulary with special tokens.

    Special indices
    ---------------
    0  <PAD>  – padding
    1  <UNK>  – unknown word
    2  <SOS>  – start-of-sequence (reserved)
    3  <EOS>  – end-of-sequence  (reserved)
    """

    SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<SOS>", "<EOS>"]

    def __init__(self, max_size: int = config.MAX_VOCAB_SIZE):
        self.max_size   = max_size
        self.word2idx   = {t: i for i, t in enumerate(self.SPECIAL_TOKENS)}
        self.idx2word   = {i: t for t, i in self.word2idx.items()}
        self.word_count: Counter = Counter()

    # ── Building ──────────────────────────────────────────────────────────

    def build_from_text(self, text: str) -> None:
        """Count words and keep the top-max_size most frequent ones."""
        tokens = self._tokenize(text)
        self.word_count.update(tokens)
        reserved = len(self.SPECIAL_TOKENS)
        most_common = self.word_count.most_common(self.max_size - reserved)
        for word, _ in most_common:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx]  = word

    # ── Core helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Lower-case, keep alphanumeric + basic punctuation, split on spaces."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s.,!?'-]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip().split()

    def encode(self, text: str) -> List[int]:
        tokens = self._tokenize(text)
        return [self.word2idx.get(w, 1) for w in tokens]  # 1 = UNK

    def decode(self, indices: List[int]) -> str:
        words = [self.idx2word.get(i, "<UNK>") for i in indices]
        # filter special tokens from output
        words = [w for w in words if w not in self.SPECIAL_TOKENS]
        return " ".join(words)

    def __len__(self) -> int:
        return len(self.word2idx)

    def __repr__(self) -> str:
        return f"<Vocabulary size={len(self)}>"


# ─────────────────────────────────────────────────────────────────────────────
# LSTM Language Model
# ─────────────────────────────────────────────────────────────────────────────

class LSTMLanguageModel(nn.Module):
    """
    Stacked LSTM language model.

    Input  : (batch, seq_len)  – token indices
    Output : (batch, seq_len, vocab_size) logits
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = config.EMBEDDING_DIM,
        hidden_dim: int    = config.HIDDEN_DIM,
        num_layers: int    = config.NUM_LAYERS,
        dropout: float     = config.DROPOUT,
    ):
        super().__init__()
        self.vocab_size    = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim    = hidden_dim
        self.num_layers    = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        nn.init.zeros_(self.fc.bias)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        embedded        = self.dropout(self.embedding(x))
        output, hidden  = self.lstm(embedded, hidden)
        output          = self.dropout(output)
        logits          = self.fc(output)
        return logits, hidden

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device),
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────────────────────────────────────

def _top_k_sample(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    """Sample from the top-k tokens using temperature scaling."""
    logits = logits / max(temperature, 1e-8)
    if top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        min_val    = values[-1]
        logits     = logits.masked_fill(logits < min_val, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()


def generate_response(
    model: LSTMLanguageModel,
    vocab: Vocabulary,
    seed_text: str,
    max_tokens: int    = config.DEFAULT_MAX_TOKENS,
    temperature: float = config.DEFAULT_TEMPERATURE,
    top_k: int         = config.TOP_K,
    device: torch.device = torch.device("cpu"),
) -> str:
    """
    Generate a text response using the LSTM model.

    Strategy
    --------
    1. Encode the seed text as token indices.
    2. Feed the seed through the model to warm up the hidden state.
    3. Sample new tokens one-by-one using top-k + temperature.
    4. Decode and return the generated continuation.
    """
    model.eval()
    with torch.no_grad():
        tokens = vocab.encode(seed_text)
        if not tokens:
            tokens = [random.randint(4, len(vocab) - 1)]

        # ── warm-up pass ────────────────────────────────────────────────
        x      = torch.tensor([tokens], dtype=torch.long, device=device)
        hidden = model.init_hidden(1, device)
        _, hidden = model(x, hidden)

        # ── generation loop ─────────────────────────────────────────────
        generated = []
        current_token = tokens[-1]

        for _ in range(max_tokens):
            x      = torch.tensor([[current_token]], dtype=torch.long, device=device)
            logits, hidden = model(x, hidden)
            next_token = _top_k_sample(logits[0, 0], temperature, top_k)

            # skip special tokens (indices 0-3)
            if next_token < 4:
                continue

            generated.append(next_token)
            current_token = next_token

    return vocab.decode(generated)


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval-augmented context helper
# ─────────────────────────────────────────────────────────────────────────────

def find_relevant_context(user_query: str, corpus_file: str, top_n: int = 3) -> str:
    """
    Simple TF-IDF-style keyword retrieval from the saved corpus.
    Returns the most relevant paragraphs to use as context for the seed.
    """
    if not os.path.exists(corpus_file):
        return user_query

    query_words = set(Vocabulary._tokenize(user_query))
    if not query_words:
        return user_query

    try:
        with open(corpus_file, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return user_query

    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 80]
    if not paragraphs:
        return user_query

    scores = []
    for para in paragraphs:
        para_words = set(Vocabulary._tokenize(para))
        overlap    = len(query_words & para_words)
        scores.append((overlap, para))

    scores.sort(key=lambda x: x[0], reverse=True)
    best = [p for _, p in scores[:top_n] if _ > 0]

    if best:
        # Return the beginning of the best matching paragraph as seed
        seed = best[0][:200]
        return seed
    return user_query


# ─────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_model(
    model: LSTMLanguageModel,
    vocab: Vocabulary,
    epoch: int,
    loss: float,
) -> None:
    """Save model weights, vocabulary, and metadata to disk."""
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    # model weights
    torch.save(model.state_dict(), config.MODEL_PATH)

    # vocabulary
    with open(config.VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)

    # metadata
    meta = {
        "vocab_size":    len(vocab),
        "embedding_dim": model.embedding_dim,
        "hidden_dim":    model.hidden_dim,
        "num_layers":    model.num_layers,
        "epoch":         epoch,
        "loss":          round(loss, 4),
    }
    with open(config.META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Model saved — epoch %d, loss %.4f", epoch, loss)


def load_model(
    device: torch.device = torch.device("cpu"),
) -> Tuple[Optional[LSTMLanguageModel], Optional[Vocabulary], Optional[dict]]:
    """
    Load model + vocab from disk.
    Returns (None, None, None) if no saved model exists.
    """
    if not (
        os.path.exists(config.MODEL_PATH)
        and os.path.exists(config.VOCAB_PATH)
        and os.path.exists(config.META_PATH)
    ):
        return None, None, None

    try:
        with open(config.META_PATH, "r") as f:
            meta = json.load(f)

        with open(config.VOCAB_PATH, "rb") as f:
            vocab = pickle.load(f)

        model = LSTMLanguageModel(
            vocab_size    = meta["vocab_size"],
            embedding_dim = meta["embedding_dim"],
            hidden_dim    = meta["hidden_dim"],
            num_layers    = meta["num_layers"],
        )
        model.load_state_dict(torch.load(config.MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()

        logger.info(
            "Model loaded — vocab=%d, epoch=%d, loss=%.4f",
            meta["vocab_size"], meta["epoch"], meta["loss"],
        )
        return model, vocab, meta

    except Exception as e:
        logger.error("Failed to load model: %s", e)
        return None, None, None
