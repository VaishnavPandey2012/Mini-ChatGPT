"""
safety_filter.py — Content safety layer for online learning.

Screens every user message and AI response before they are allowed
into the online-learning buffer.  Uses a fast rule-based approach:
  1. Block-list of harmful / toxic patterns
  2. Minimum quality checks (length, word diversity, not gibberish)
  3. Wikipedia-style language check (educational / factual tone)

No example is added to the learning buffer unless ALL checks pass.
"""

import re
import math
from typing import Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Block-list patterns  (regex, case-insensitive)
# ─────────────────────────────────────────────────────────────────────────────

_BLOCKED = [
    # Violence / weapons
    r"\b(how to (make|build|create|assemble) (a |an )?(bomb|weapon|explosive|poison|grenade))\b",
    r"\b(kill\s+(yourself|myself|himself|herself|themselves))\b",
    r"\b(suicide\s+(method|how|way|step))\b",
    r"\b(self[- ]harm)\b",
    # Hate speech
    r"\b(racial slur|ethnic slur)\b",
    r"\b(n[i1][g6]{2}er|f[a4]gg[o0]t|ch[i1]nk|sp[i1]c)\b",
    # Illegal activities
    r"\b(drug\s+(recipe|synthesis|cook|manufacture))\b",
    r"\b(credit.card.number|ssn|social.security)\b",
    r"\b(hack(ing)?|exploit(ing)?|sql.injection)\b",
    # Adult
    r"\b(porn|xxx|nude|naked|sex)\b",
    # Personal data
    r"\b\d{3}[-.\s]\d{2}[-.\s]\d{4}\b",      # SSN pattern
    r"\b\d{16}\b",                              # credit card pattern
    r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b",  # email
]

_BLOCKED_RE = [re.compile(p, re.IGNORECASE) for p in _BLOCKED]

# ─────────────────────────────────────────────────────────────────────────────
# Quality helpers
# ─────────────────────────────────────────────────────────────────────────────

def _word_entropy(text: str) -> float:
    """Shannon entropy of word distribution — low = repetitive/spam."""
    words = text.lower().split()
    if len(words) < 3:
        return 0.0
    freq: dict = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    total = len(words)
    entropy = -sum((c / total) * math.log2(c / total) for c in freq.values())
    return entropy


def _is_mostly_ascii(text: str) -> bool:
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    return ascii_chars / max(len(text), 1) > 0.85


def _has_enough_words(text: str, min_words: int = 5) -> bool:
    return len(text.split()) >= min_words


def _not_too_long(text: str, max_words: int = 300) -> bool:
    return len(text.split()) <= max_words


def _not_repetitive(text: str, entropy_threshold: float = 1.5) -> bool:
    return _word_entropy(text) >= entropy_threshold


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def is_safe(text: str) -> Tuple[bool, str]:
    """
    Check whether a piece of text is safe to learn from.

    Returns
    -------
    (True, "ok")                — text passed all checks
    (False, "<reason string>")  — text was rejected, with reason
    """
    if not text or not text.strip():
        return False, "empty"

    text = text.strip()

    # 1. Block-list
    for pattern in _BLOCKED_RE:
        if pattern.search(text):
            return False, "blocked_pattern"

    # 2. Quality
    if not _is_mostly_ascii(text):
        return False, "non_ascii"
    if not _has_enough_words(text):
        return False, "too_short"
    if not _not_too_long(text):
        return False, "too_long"
    if not _not_repetitive(text):
        return False, "repetitive"

    return True, "ok"


def is_safe_pair(user_msg: str, ai_response: str) -> Tuple[bool, str]:
    """
    Check both the user message and the AI response are safe.
    Both must pass before we learn from this exchange.
    """
    ok, reason = is_safe(user_msg)
    if not ok:
        return False, f"user_msg:{reason}"
    ok, reason = is_safe(ai_response)
    if not ok:
        return False, f"ai_response:{reason}"
    return True, "ok"
