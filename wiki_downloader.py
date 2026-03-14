"""
wiki_downloader.py — Download and clean Wikipedia articles for training.

Usage (standalone)
------------------
    python wiki_downloader.py

Usage (from code)
-----------------
    from wiki_downloader import WikiDownloader
    downloader = WikiDownloader()
    downloader.download_topics(["Artificial intelligence", "Machine learning"])
"""

import os
import re
import logging
import time
from typing import List, Optional, Callable

import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Try to import the wikipedia package
# ─────────────────────────────────────────────────────────────────────────────

try:
    import wikipedia  # type: ignore
    WIKIPEDIA_AVAILABLE = True
except ImportError:
    WIKIPEDIA_AVAILABLE = False
    logger.warning("'wikipedia' package not found. Install with: pip install wikipedia-api")


# ─────────────────────────────────────────────────────────────────────────────
# Text cleaner
# ─────────────────────────────────────────────────────────────────────────────

class TextCleaner:
    """Clean raw Wikipedia article text."""

    # Patterns to remove
    _CITATION_RE   = re.compile(r"\[\d+\]")
    _SECTION_RE    = re.compile(r"==+\s.*?\s==+")
    _TEMPLATE_RE   = re.compile(r"\{\{.*?\}\}", re.DOTALL)
    _URL_RE        = re.compile(r"https?://\S+")
    _MULTI_NL_RE   = re.compile(r"\n{3,}")
    _MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
    _SPECIAL_RE    = re.compile(r"[^\x00-\x7F]+")  # non-ASCII

    @classmethod
    def clean(cls, text: str) -> str:
        """Apply all cleaning steps and return clean text."""
        if not text:
            return ""
        text = cls._CITATION_RE.sub("", text)
        text = cls._TEMPLATE_RE.sub("", text)
        text = cls._URL_RE.sub("", text)
        text = cls._SECTION_RE.sub("", text)
        text = cls._SPECIAL_RE.sub("", text)
        text = cls._MULTI_SPACE_RE.sub(" ", text)
        text = cls._MULTI_NL_RE.sub("\n\n", text)
        # Remove very short lines (usually residual markup)
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 40]
        return "\n\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Downloader
# ─────────────────────────────────────────────────────────────────────────────

class WikiDownloader:
    """
    Download Wikipedia articles by topic and save a clean corpus.

    Parameters
    ----------
    dataset_dir : directory where corpus.txt will be saved
    lang        : Wikipedia language code (default "en")
    """

    def __init__(
        self,
        dataset_dir: str = config.DATASET_DIR,
        lang: str        = "en",
    ):
        self.dataset_dir = dataset_dir
        self.corpus_path = config.CORPUS_FILE
        self.cleaner     = TextCleaner()
        os.makedirs(dataset_dir, exist_ok=True)

        if WIKIPEDIA_AVAILABLE:
            wikipedia.set_lang(lang)

    # ── Public API ────────────────────────────────────────────────────────

    def download_topics(
        self,
        topics: Optional[List[str]]             = None,
        max_articles_per_topic: int             = config.MAX_ARTICLES_PER_TOPIC,
        progress_callback: Optional[Callable]   = None,
    ) -> dict:
        """
        Download Wikipedia articles for each topic.

        Parameters
        ----------
        topics                 : list of search queries
        max_articles_per_topic : how many articles per topic
        progress_callback      : optional fn(message: str, percent: int)

        Returns
        -------
        dict with 'articles_downloaded', 'total_chars', 'corpus_path'
        """
        if not WIKIPEDIA_AVAILABLE:
            msg = (
                "The 'wikipedia' package is not installed.\n"
                "Run:  pip install wikipedia\n"
                "then try again."
            )
            if progress_callback:
                progress_callback(msg, 0)
            return {"error": msg}

        if topics is None:
            topics = config.DEFAULT_TOPICS

        all_text        = []
        articles_done   = 0
        total_articles  = len(topics) * max_articles_per_topic

        def _cb(msg: str, pct: int):
            if progress_callback:
                progress_callback(msg, pct)
            logger.info("[%d%%] %s", pct, msg)

        for topic_idx, topic in enumerate(topics):
            _cb(f"Searching Wikipedia for: '{topic}'...", int(topic_idx / len(topics) * 90))

            try:
                results = wikipedia.search(topic, results=max_articles_per_topic)
            except Exception as e:
                _cb(f"Search error for '{topic}': {e}", -1)
                continue

            for title in results[:max_articles_per_topic]:
                try:
                    _cb(f"  Downloading: {title}", int(articles_done / total_articles * 90))
                    page   = wikipedia.page(title, auto_suggest=False)
                    clean  = self.cleaner.clean(page.content)
                    if len(clean) > 500:
                        all_text.append(f"# {page.title}\n\n{clean}\n\n")
                        articles_done += 1
                    time.sleep(0.3)          # be a polite API citizen
                except wikipedia.exceptions.DisambiguationError as e:
                    # Pick the first alternative
                    try:
                        page  = wikipedia.page(e.options[0], auto_suggest=False)
                        clean = self.cleaner.clean(page.content)
                        if len(clean) > 500:
                            all_text.append(f"# {page.title}\n\n{clean}\n\n")
                            articles_done += 1
                    except Exception:
                        pass
                except wikipedia.exceptions.PageError:
                    _cb(f"  Page not found: {title}", -1)
                except Exception as ex:
                    _cb(f"  Error downloading '{title}': {ex}", -1)

        corpus = "\n\n".join(all_text)
        with open(self.corpus_path, "w", encoding="utf-8") as f:
            f.write(corpus)

        total_chars = len(corpus)
        total_words = len(corpus.split())
        _cb(
            f"Done! {articles_done} articles downloaded. "
            f"{total_words:,} words saved to {self.corpus_path}",
            100,
        )

        return {
            "articles_downloaded": articles_done,
            "total_chars":         total_chars,
            "total_words":         total_words,
            "corpus_path":         self.corpus_path,
        }

    def get_dataset_stats(self) -> dict:
        """Return statistics about the current saved corpus."""
        if not os.path.exists(self.corpus_path):
            return {"exists": False, "words": 0, "size_kb": 0}
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            text = f.read()
        return {
            "exists":   True,
            "words":    len(text.split()),
            "chars":    len(text),
            "size_kb":  round(os.path.getsize(self.corpus_path) / 1024, 1),
            "path":     self.corpus_path,
        }


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Download Wikipedia articles for training.")
    parser.add_argument(
        "--topics", nargs="+", default=None,
        help="Space-separated list of topics (default: use config.DEFAULT_TOPICS)",
    )
    parser.add_argument(
        "--max-per-topic", type=int, default=config.MAX_ARTICLES_PER_TOPIC,
        help="Max articles per topic",
    )
    args = parser.parse_args()

    downloader = WikiDownloader()
    stats = downloader.download_topics(
        topics=args.topics,
        max_articles_per_topic=args.max_per_topic,
        progress_callback=lambda msg, pct: print(f"[{pct:3d}%] {msg}"),
    )

    if "error" not in stats:
        print(f"\n✓ Corpus saved to: {stats['corpus_path']}")
        print(f"  Articles : {stats['articles_downloaded']}")
        print(f"  Words    : {stats['total_words']:,}")
