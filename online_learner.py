"""
online_learner.py — Safe online learning from live user interactions.

How it works
────────────
1.  Every AI response is checked by safety_filter.is_safe_pair().
2.  If both the user message and AI response pass, the text is added
    to a JSON buffer on disk (capped at ONLINE_BUFFER_SIZE).
3.  A background thread wakes up every ONLINE_MIN_INTERVAL_S seconds.
4.  If the buffer is full enough, it runs a few gradient steps on the
    buffered text with a very small learning rate.
5.  The updated model is saved (overwriting the checkpoint).
6.  The buffer is cleared so the same examples are not re-used.

Safety guarantees
─────────────────
- Nothing enters the buffer without passing the safety filter.
- The online LR (0.0001) is 10× smaller than the initial training LR,
  so a few bad examples cannot significantly shift the model.
- Maximum ONLINE_STEPS_PER_BATCH gradient steps per update.
- A 10-minute cooldown prevents update flooding.
- All buffer writes are atomic (write-then-rename).
"""

import os
import json
import time
import logging
import threading
import tempfile
from typing import Optional, List

import torch
import torch.nn as nn

import config
from safety_filter import is_safe_pair

logger = logging.getLogger(__name__)


class OnlineLearner:
    """
    Manages the live-learning buffer and background update loop.

    Parameters
    ----------
    model_state : the shared dict from app.py  {"model": ..., "vocab": ..., ...}
    """

    def __init__(self, model_state: dict):
        self._model_state = model_state
        self._lock        = threading.Lock()
        self._last_update = 0.0
        os.makedirs(config.DATASET_DIR, exist_ok=True)
        self._start_background_loop()

    # ── Buffer helpers ────────────────────────────────────────────────────

    def _load_buffer(self) -> List[dict]:
        if not os.path.exists(config.LEARN_BUFFER):
            return []
        try:
            with open(config.LEARN_BUFFER, "r") as f:
                return json.load(f)
        except Exception:
            return []

    def _save_buffer(self, buf: List[dict]) -> None:
        """Atomic write to avoid corrupting the buffer on crash."""
        dir_ = os.path.dirname(config.LEARN_BUFFER)
        try:
            fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(buf, f)
            os.replace(tmp, config.LEARN_BUFFER)
        except Exception as e:
            logger.warning("Buffer save failed: %s", e)

    # ── Public API ────────────────────────────────────────────────────────

    def add_exchange(self, user_msg: str, ai_response: str) -> bool:
        """
        Attempt to add a user↔AI exchange to the learning buffer.

        Returns True if the example was accepted (passed safety filter).
        """
        ok, reason = is_safe_pair(user_msg, ai_response)
        if not ok:
            logger.debug("Online learning: rejected example (%s)", reason)
            return False

        with self._lock:
            buf = self._load_buffer()
            buf.append({
                "user": user_msg,
                "ai":   ai_response,
                "ts":   time.time(),
            })
            # Keep buffer bounded
            if len(buf) > config.ONLINE_BUFFER_SIZE * 2:
                buf = buf[-config.ONLINE_BUFFER_SIZE:]
            self._save_buffer(buf)

        logger.debug("Online learning: buffered example (buffer size=%d)", len(buf))
        return True

    def buffer_size(self) -> int:
        return len(self._load_buffer())

    # ── Background loop ───────────────────────────────────────────────────

    def _start_background_loop(self):
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()

    def _loop(self):
        while True:
            time.sleep(60)   # check every minute
            try:
                self._maybe_update()
            except Exception as e:
                logger.error("Online learning loop error: %s", e)

    def _maybe_update(self):
        now     = time.time()
        elapsed = now - self._last_update
        if elapsed < config.ONLINE_MIN_INTERVAL_S:
            return

        with self._lock:
            buf = self._load_buffer()
            if len(buf) < config.ONLINE_BUFFER_SIZE:
                return

            model  = self._model_state.get("model")
            vocab  = self._model_state.get("vocab")
            device = self._model_state.get("device") or torch.device("cpu")

            if model is None or vocab is None:
                return

            logger.info("Online learning: starting update on %d examples", len(buf))
            self._run_update(model, vocab, device, buf)
            self._save_buffer([])   # clear buffer after update
            self._last_update = time.time()

    def _run_update(self, model, vocab, device, buf: List[dict]):
        """Run a few gradient steps on the buffered text."""
        from model_utils import save_model

        # Build a small corpus from the buffer
        texts = [f"{ex['user']} {ex['ai']}" for ex in buf]
        combined = " ".join(texts)
        token_ids = vocab.encode(combined)

        if len(token_ids) < config.SEQUENCE_LENGTH + 2:
            logger.warning("Online learning: token sequence too short, skipping")
            return

        from train_model import TextDataset
        from torch.utils.data import DataLoader

        dataset    = TextDataset(token_ids, seq_len=config.SEQUENCE_LENGTH)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True,
                                drop_last=True, num_workers=0)
        if len(dataloader) == 0:
            return

        criterion = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=config.ONLINE_LEARNING_RATE)
        model.train()
        total_loss = 0.0
        steps      = 0

        for x, y in dataloader:
            if steps >= config.ONLINE_STEPS_PER_BATCH:
                break
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, len(vocab)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.CLIP_GRAD)
            optimizer.step()
            total_loss += loss.item()
            steps      += 1

        model.eval()
        avg_loss = total_loss / max(steps, 1)
        logger.info("Online learning: %d steps, avg loss=%.4f", steps, avg_loss)

        # Load current meta and save updated model
        import json as _json, pickle as _pickle
        try:
            with open(config.META_PATH, "r") as f:
                meta = _json.load(f)
            epoch = meta.get("epoch", 0)
        except Exception:
            epoch = 0

        save_model(model, vocab, epoch, avg_loss)
        logger.info("Online learning: model checkpoint updated")
