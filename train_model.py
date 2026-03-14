"""
train_model.py — Full training pipeline for the LSTM Language Model.

Usage (standalone)
------------------
    python train_model.py

Usage (from code / background thread)
--------------------------------------
    from train_model import Trainer
    trainer = Trainer(status_dict)
    trainer.run()
"""

import os
import math
import time
import logging
from typing import Dict, Any, Optional, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import config
from model_utils import Vocabulary, LSTMLanguageModel, save_model

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class TextDataset(Dataset):
    """
    Sliding-window dataset over a sequence of token indices.

    Each sample is (input_window, target_window) where target is
    input shifted one position to the right (standard LM objective).
    """

    def __init__(self, token_ids: List[int], seq_len: int = config.SEQUENCE_LENGTH):
        self.seq_len   = seq_len
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self) -> int:
        # -1 because we need one extra token as the target
        return max(0, len(self.token_ids) - self.seq_len - 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.token_ids[idx:idx + self.seq_len]
        y = self.token_ids[idx + 1:idx + self.seq_len + 1]
        return x, y


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Trains the LSTM language model on the downloaded Wikipedia corpus.

    Parameters
    ----------
    status : shared dict updated in-place (for live progress reporting)
              keys: is_training, progress, loss, epochs_done,
                    total_epochs, message, logs
    """

    def __init__(self, status: Optional[Dict[str, Any]] = None):
        self.status = status or {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Helpers ───────────────────────────────────────────────────────────

    def _log(self, msg: str, progress: int = -1):
        logger.info(msg)
        self.status["message"] = msg
        if progress >= 0:
            self.status["progress"] = progress
        self.status.setdefault("logs", []).append(
            f"[{time.strftime('%H:%M:%S')}] {msg}"
        )
        # Keep log buffer bounded
        if len(self.status["logs"]) > 200:
            self.status["logs"] = self.status["logs"][-200:]

    def _read_corpus(self) -> str:
        if not os.path.exists(config.CORPUS_FILE):
            raise FileNotFoundError(
                f"Corpus not found at {config.CORPUS_FILE}. "
                "Please download Wikipedia data first (Admin → Download Data)."
            )
        with open(config.CORPUS_FILE, "r", encoding="utf-8") as f:
            text = f.read()
        if len(text) < 1000:
            raise ValueError("Corpus is too small to train on. Download more data.")
        return text

    # ── Main training loop ────────────────────────────────────────────────

    def run(self) -> None:
        """Full training pipeline: corpus → vocab → dataset → train → save."""
        self.status.update({
            "is_training":  True,
            "progress":     0,
            "loss":         None,
            "epochs_done":  0,
            "total_epochs": config.NUM_EPOCHS,
            "message":      "Starting training...",
            "logs":         [],
        })

        try:
            # ── 1. Read corpus ───────────────────────────────────────────
            self._log("Reading corpus...", 2)
            text = self._read_corpus()
            word_count = len(text.split())
            self._log(f"Corpus loaded: {word_count:,} words", 5)

            # ── 2. Build vocabulary ──────────────────────────────────────
            self._log("Building vocabulary...", 8)
            vocab = Vocabulary(max_size=config.MAX_VOCAB_SIZE)
            vocab.build_from_text(text)
            self._log(f"Vocabulary built: {len(vocab):,} tokens", 12)

            # ── 3. Encode corpus ─────────────────────────────────────────
            self._log("Encoding corpus...", 15)
            token_ids = vocab.encode(text)
            self._log(f"Corpus encoded: {len(token_ids):,} tokens", 18)

            # ── 4. Create dataset / dataloader ───────────────────────────
            self._log("Creating dataset...", 20)
            dataset    = TextDataset(token_ids, seq_len=config.SEQUENCE_LENGTH)
            dataloader = DataLoader(
                dataset,
                batch_size=config.BATCH_SIZE,
                shuffle=True,
                num_workers=0,
                pin_memory=(self.device.type == "cuda"),
                drop_last=True,
            )
            self._log(
                f"Dataset: {len(dataset):,} samples, "
                f"{len(dataloader):,} batches/epoch",
                22,
            )

            # ── 5. Build model ───────────────────────────────────────────
            self._log("Building model...", 24)
            model = LSTMLanguageModel(
                vocab_size    = len(vocab),
                embedding_dim = config.EMBEDDING_DIM,
                hidden_dim    = config.HIDDEN_DIM,
                num_layers    = config.NUM_LAYERS,
                dropout       = config.DROPOUT,
            ).to(self.device)

            total_params = sum(p.numel() for p in model.parameters())
            self._log(f"Model: {total_params:,} parameters on {self.device}", 26)

            # ── 6. Optimizer / scheduler ─────────────────────────────────
            optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=2, factor=0.5
            )
            criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore PAD

            # ── 7. Training epochs ───────────────────────────────────────
            best_loss   = float("inf")
            epoch_range = range(1, config.NUM_EPOCHS + 1)

            # progress range: 28 → 95 for training
            train_prog_start = 28
            train_prog_range = 95 - train_prog_start

            for epoch in epoch_range:
                model.train()
                epoch_loss  = 0.0
                num_batches = len(dataloader)

                for batch_idx, (x, y) in enumerate(dataloader, 1):
                    x = x.to(self.device)
                    y = y.to(self.device)

                    optimizer.zero_grad()

                    logits, _ = model(x)
                    # reshape: (batch*seq, vocab) vs (batch*seq)
                    loss = criterion(
                        logits.reshape(-1, len(vocab)),
                        y.reshape(-1),
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), config.CLIP_GRAD)
                    optimizer.step()

                    epoch_loss += loss.item()

                    # update progress every 10 batches
                    if batch_idx % 10 == 0 or batch_idx == num_batches:
                        epoch_frac = (epoch - 1 + batch_idx / num_batches) / config.NUM_EPOCHS
                        prog = int(train_prog_start + epoch_frac * train_prog_range)
                        self.status["progress"] = prog

                avg_loss = epoch_loss / num_batches
                perplexity = math.exp(min(avg_loss, 20))
                lr_now     = optimizer.param_groups[0]["lr"]

                self.status["loss"]        = round(avg_loss, 4)
                self.status["epochs_done"] = epoch

                self._log(
                    f"Epoch {epoch}/{config.NUM_EPOCHS} — "
                    f"Loss: {avg_loss:.4f}, PPL: {perplexity:.1f}, LR: {lr_now:.6f}",
                    int(train_prog_start + (epoch / config.NUM_EPOCHS) * train_prog_range),
                )

                scheduler.step(avg_loss)

                # Save best checkpoint
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    save_model(model, vocab, epoch, avg_loss)
                    self._log(f"  ✓ Best model saved (loss={avg_loss:.4f})")

            # ── 8. Final save ────────────────────────────────────────────
            save_model(model, vocab, config.NUM_EPOCHS, best_loss)
            self._log(
                f"Training complete! Best loss: {best_loss:.4f}  "
                f"(PPL: {math.exp(min(best_loss, 20)):.1f})",
                100,
            )

        except Exception as e:
            logger.exception("Training failed")
            self._log(f"ERROR: {e}", self.status.get("progress", 0))
        finally:
            self.status["is_training"] = False


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s %(levelname)s %(message)s",
    )
    status: Dict[str, Any] = {}
    trainer = Trainer(status)
    trainer.run()
    print("\nFinal status:", status.get("message", ""))
