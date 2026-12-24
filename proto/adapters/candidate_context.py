"""Character n-gram context for reranking Chinese composition candidates.

The first-letter ``ContextModel`` answers "which letter starts the next
character"; it cannot separate homophones that share the same syllable.  This
adapter stores a compact character n-gram table learned from the same modern
Chinese corpus:

* ``unigram``: global character frequency, used as the backoff distribution;
* ``uni``: next character counts after the previous character;
* ``bi``: next character counts after the previous two characters;
* ``start``: character counts at the start of a sentence;
* ``lex``: word-level transition hints distilled from the local RIME
  vocabulary, candidate prior and built-in TV phrases.

Counts are pruned to a small top-K per context, so the shipped asset stays
small and lookups are sub-millisecond.  The model only provides scores; it
never filters candidates, and the static candidate prior remains the main
ordering signal whenever the context is unknown.  Besides corpus n-grams,
local dictionary transitions help proper nouns and number/date sequences
without consulting the evaluation corpus.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import threading
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "proto" / "data" / "candidate_context.json.gz"

SENTENCE_END = "。！？!?…\n\r.;"

# Rows with fewer observations are noisy and fall back to the lower order.
MIN_UNI_TOTAL = 4
MIN_BI_TOTAL = 12

# Interpolation weights.  The highest-order row gets most of the mass, but is
# always pulled back toward the lower orders so an unusual continuation never
# gets a zero probability.
W_BI = 0.62
W_UNI = 0.28
W_GLOBAL = 0.10
W_UNI_BACKOFF = 0.78
W_GLOBAL_BACKOFF = 0.22
# Sentence openings are a useful weak signal, not as strong as mid-sentence
# character context.
W_START = 0.55
W_START_GLOBAL = 0.45

# Local dictionary transitions.  A candidate that completes a known word
# gets a small bonus; longer/frequent words add a little more up to a cap.
LEX_BONUS = 1.5
LEX_WEIGHT = 0.35
LEX_WEIGHT_CAP = 12.0

# Numeric/date continuation.  Chinese numerals, dates and units form strong
# local sequences (二〇二六年十二月, 三百五十九块).  When the previous
# character is already part of such a sequence, numeric followers get a
# modest boost; the standard zero glyph for the surrounding style gets a
# stronger tie-break because corpora rarely contain ``二〇二六``.
NUMERIC_BONUS = 1.5
ZERO_FORM_BONUS = 8.0
NUMERAL_CHARS = frozenset("〇零一二三四五六七八九十百千万亿两几")
UNIT_CHARS = frozenset("年月日号点分秒元块角毛斤米度岁")
NUMERIC_TRIGGERS = NUMERAL_CHARS | UNIT_CHARS | frozenset("第")
NUMERIC_CANDIDATES = NUMERAL_CHARS | UNIT_CHARS
DIGIT_CHARS = frozenset("〇零一二三四五六七八九")
POWER_CHARS = frozenset("百千万亿")


def is_cjk(ch: str) -> bool:
    """BMP ideographs plus extensions B-F and the ideographic zero ``〇``."""
    return (
        "\u3400" <= ch <= "\u9fff"
        or ch == "\u3007"
        or "\uf900" <= ch <= "\ufaff"
        or "\U00020000" <= ch <= "\U0002fa1f"
    )


class CandidateContext:
    """``P(next character | previous 1-2 characters)`` from compact counts."""

    def __init__(
        self,
        *,
        unigram: dict[str, int] | None = None,
        start: dict[str, int] | None = None,
        uni: dict[str, dict[str, int]] | None = None,
        bi: dict[str, dict[str, int]] | None = None,
        uni_total: dict[str, int] | None = None,
        bi_total: dict[str, int] | None = None,
        lex: dict[str, dict[str, float]] | None = None,
        path: Optional[Path] = None,
    ) -> None:
        self.unigram = unigram or {}
        self.start = start or {}
        self.uni = uni or {}
        self.bi = bi or {}
        # Row totals before top-K pruning.  They normalize a row honestly even
        # though the table only keeps its most frequent followers.
        self.uni_total = uni_total or {}
        self.bi_total = bi_total or {}
        self.lex = lex or {}
        self.path = path
        self._unigram_total = sum(self.unigram.values())
        self._start_total = sum(self.start.values())
        self._cache: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "CandidateContext":
        path = Path(path)
        if not path.exists():
            return cls(path=path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(
            unigram=payload.get("unigram", {}),
            start=payload.get("start", {}),
            uni=payload.get("uni", {}),
            bi=payload.get("bi", {}),
            uni_total=payload.get("uni_total", {}),
            bi_total=payload.get("bi_total", {}),
            lex=payload.get("lex", {}),
            path=path,
        )

    @classmethod
    def shared(cls, path: Path = DEFAULT_PATH) -> "CandidateContext":
        """Process-wide cached model; disabled with ``BORCIM_CANDIDATE_CONTEXT=0``."""
        return shared(path)

    def save(self, path: Path = DEFAULT_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "unigram": self.unigram,
            "start": self.start,
            "uni": self.uni,
            "bi": self.bi,
            "uni_total": self.uni_total,
            "bi_total": self.bi_total,
            "lex": self.lex,
        }
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        return path

    @property
    def ready(self) -> bool:
        return bool(self.unigram or self.uni or self.bi)

    def __len__(self) -> int:
        return len(self.uni) + len(self.bi)

    # ------------------------------------------------------------------
    # scoring
    # ------------------------------------------------------------------

    def _tail(self, before: str) -> str:
        """Last one or two CJK characters relevant to the next character."""
        if not before:
            return ""
        raw = before[-8:]
        if raw[-1] in SENTENCE_END:
            return ""
        text = raw.rstrip()
        if not text or text[-1] in SENTENCE_END:
            return ""
        return "".join(ch for ch in text if is_cjk(ch))[-2:]

    def active(self, before: str) -> bool:
        """Whether ``before`` carries CJK context usable for the next character."""
        return bool(self._tail(before))

    def _prob(self, ch: str, tail: str) -> float:
        global_p = (
            self.unigram.get(ch, 0) / self._unigram_total
            if self._unigram_total
            else 0.0
        )
        if not tail:
            if self._start_total:
                start_p = self.start.get(ch, 0) / self._start_total
                if start_p > 0.0:
                    return W_START * start_p + W_START_GLOBAL * global_p
            return global_p

        prev = tail[-1]
        uni_total = self.uni_total.get(prev, 0)
        uni_row = self.uni.get(prev, {})
        seen_uni = ch in uni_row
        uni_p = uni_row[ch] / uni_total if uni_total >= MIN_UNI_TOTAL and seen_uni else 0.0

        if len(tail) >= 2:
            pair = tail[-2:]
            bi_total = self.bi_total.get(pair, 0)
            bi_row = self.bi.get(pair, {})
            if (
                bi_total >= MIN_BI_TOTAL
                and uni_total >= MIN_UNI_TOTAL
                and ch in bi_row
            ):
                bi_p = bi_row[ch] / bi_total
                # Rows are pruned to their top followers, so a missing lower
                # order entry is estimated by the global distribution rather
                # than treated as a zero probability.  The interpolation
                # weights still sum to one, which keeps a candidate with no
                # context evidence at its global probability (neutral).
                uni_eff = uni_p if seen_uni else global_p
                return W_BI * bi_p + W_UNI * uni_eff + W_GLOBAL * global_p

        if uni_total >= MIN_UNI_TOTAL and seen_uni:
            return W_UNI_BACKOFF * uni_p + W_GLOBAL_BACKOFF * global_p
        return global_p

    def _global_prob(self, ch: str) -> float:
        if not self._unigram_total:
            return 0.0
        return self.unigram.get(ch, 0) / self._unigram_total

    def log_probability(self, text: str, before: str = "") -> Optional[float]:
        """Log P(text | before), or ``None`` if the text has no CJK signal."""
        if not text or not self.ready or not all(is_cjk(ch) for ch in text):
            return None
        key = (text, self._tail(before))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        tail = key[1]
        total = 0.0
        for ch in text:
            p = self._prob(ch, tail)
            if p <= 0.0:
                # An unseen character still gets the static prior; stop using
                # context rather than inventing an infinitely bad score.
                self._cache[key] = -math.inf
                return -math.inf
            total += math.log(p)
            tail = (tail + ch)[-2:]
        if len(self._cache) >= 8192:
            self._cache.clear()
        self._cache[key] = total
        return total

    def global_log_probability(self, text: str) -> Optional[float]:
        if not text or not self._unigram_total or not all(is_cjk(ch) for ch in text):
            return None
        total = 0.0
        for ch in text:
            p = self._global_prob(ch)
            if p <= 0.0:
                return None
            total += math.log(p)
        return total

    def lexical_boost(self, text: str, before: str = "") -> float:
        """Bonus for a single character completing a known local word."""
        if len(text) != 1 or not is_cjk(text):
            return 0.0
        tail = self._tail(before)
        if not tail:
            return 0.0
        weight = self.lex.get(tail[-1], {}).get(text, 0.0)
        if weight <= 0.0:
            return 0.0
        return LEX_BONUS + LEX_WEIGHT * min(float(weight), LEX_WEIGHT_CAP)

    def numeric_boost(self, text: str, before: str = "") -> float:
        """Prior for continuing numeric/date/unit sequences."""
        if len(text) != 1 or text not in NUMERIC_CANDIDATES:
            return 0.0
        tail = self._tail(before)
        if not tail:
            return 0.0
        previous = tail[-1]
        if previous not in NUMERIC_TRIGGERS:
            return 0.0
        bonus = NUMERIC_BONUS
        if text == "〇" and previous in DIGIT_CHARS:
            bonus += ZERO_FORM_BONUS
        elif text == "零" and previous in POWER_CHARS:
            bonus += ZERO_FORM_BONUS
        return bonus

    def boost(self, text: str, before: str = "") -> float:
        """Log-likelihood ratio over the unigram baseline (0 = no signal)."""
        log_ctx = self.log_probability(text, before)
        log_global = self.global_log_probability(text)
        if log_ctx is None or log_global is None:
            return 0.0
        if math.isinf(log_ctx):
            return 0.0
        return log_ctx - log_global


_shared: Optional[CandidateContext] = None
_shared_lock = threading.Lock()


def shared(path: Path = DEFAULT_PATH) -> CandidateContext:
    """Process-wide cached model; disabled with ``BORCIM_CANDIDATE_CONTEXT=0``."""
    global _shared
    if os.environ.get("BORCIM_CANDIDATE_CONTEXT", "1") in {"0", "false", "off"}:
        return CandidateContext()
    override = os.environ.get("BORCIM_CANDIDATE_CONTEXT_MODEL")
    if override:
        path = Path(override)
    with _shared_lock:
        if _shared is None:
            _shared = CandidateContext.load(path)
        return _shared
