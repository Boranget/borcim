"""Character-level pinyin letter model built from the Luna Pinyin dictionary.

Given the raw preedit (e.g. ``"nih"``) we want a probability distribution over
the next typed letter. The luna_pinyin dictionary already contains ~70k
``text <tab> code`` rows, so instead of shipping a separate corpus we count
transitions over all codes:

    for code in codes:
        for i, ch in enumerate(code):
            counts[code[:i]][ch] += weight

The result is a compact prefix trie of counts. It captures the fact that after
``n`` an ``i`` is likely, after ``ni`` an ``h``/``a``/``u`` is likely, and so on.

This is intentionally not a language model. It is only a positional prior for
the bubble grid: it decides which letters are worth putting near the focus.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_DICT = Path(__file__).resolve().parents[2] / "rime" / "data" / "luna_pinyin.dict.yaml"

# Pseudo transition that means "the word can end here". Word endings contribute
# no letters, so without an explicit stop event a prefix that is already a
# complete word looks like it always continues: after ``zhonghua`` every code
# in the dictionary happens to continue with ``n`` (zhonghuan ...), which made
# the next-letter model promise 93% for a letter the user did not want.
STOP = "\x00"

# Dictionary rows are not usage weighted (中华 and 中环 are one row each), so a
# plain P(end) = endings / (endings + continuations) underrates stopping.
# A modest prior makes a fully segmented word win over a speculative letter,
# which is what Enter should mean after the user finishes typing.
STOP_WEIGHT = 3.5

# English fallback: roughly the letter frequencies of everyday English text.
_ENGLISH = {
    "e": 12.7, "t": 9.1, "a": 8.2, "o": 7.5, "i": 7.0, "n": 6.7,
    "s": 6.3, "h": 6.1, "r": 6.0, "d": 4.3, "l": 4.0, "c": 2.8,
    "u": 2.8, "m": 2.4, "w": 2.4, "f": 2.2, "g": 2.0, "y": 2.0,
    "p": 1.9, "b": 1.5, "v": 1.0, "k": 0.8, "j": 0.15, "x": 0.15,
    "q": 0.10, "z": 0.07,
}


def _smooth(dist: dict[str, float], base: dict[str, float], weight: float = 0.08) -> dict[str, float]:
    """Blend a sparse empirical distribution with a base distribution."""
    total = sum(dist.values())
    if total <= 0:
        return dict(base)
    return {k: dist.get(k, 0.0) / total * (1 - weight) + base.get(k, 0.0) * weight for k in base}


@dataclass
class PinyinLetterModel:
    """Prefix -> next-letter distribution, trained from a Rime dictionary."""

    counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    syllables: set[str] = field(default_factory=set)
    max_depth: int = 0
    # First letter of a word/syllable.  This is the distribution the keyboard
    # needs after a commit, when the preedit is empty; ``next_probs("")`` used
    # to fall back to English letter frequencies, which ranked w/m/t/x far
    # from the focus even though they are common pinyin initials.
    starts: Counter[str] = field(default_factory=Counter)
    # Character -> pinyin initial, for turning RIME's word predictions into a
    # context-aware first-letter boost.
    initials: dict[str, str] = field(default_factory=dict)
    # Character -> pronunciation probability of ``initials[ch]``, so a rare
    # reading listed first (我 e 0%) never wins over the common one (我 wo 100%).
    initial_weight: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, path: Path = DEFAULT_DICT) -> "PinyinLetterModel":
        model = cls()
        if not path.exists():
            return model

        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw or raw.startswith("#") or "\t" not in raw:
                continue
            parts = raw.split("\t")
            if len(parts) < 2:
                continue
            text = parts[0].strip()
            code = parts[1].strip()
            if not code:
                continue
            # Third column is the pronunciation probability ("99.93%").
            weight = 1.0
            if len(parts) >= 3:
                token = parts[2].strip().rstrip("%")
                try:
                    weight = max(float(token) / 100.0, 0.01)
                except ValueError:
                    weight = 1.0

            tokens = code.replace("'", " ").split()
            model.syllables.update(t for t in tokens if t.isalpha())
            if tokens and tokens[0].isalpha():
                initial = tokens[0][0].lower()
                model.starts[initial] += weight
                if text:
                    ch = text[0]
                    if len(text) == 1:
                        # A single character may list several readings with
                        # their probabilities; keep the dominant one.
                        if weight > model.initial_weight.get(ch, -1.0):
                            model.initial_weight[ch] = weight
                            model.initials[ch] = initial
                    else:
                        # Phrase rows are all "100%" and their weights are not
                        # comparable with the readings above, so they only fill
                        # characters that have no single-character row.
                        model.initials.setdefault(ch, initial)
            joined = "".join(tokens)
            model.max_depth = max(model.max_depth, len(joined))
            for i, ch in enumerate(joined):
                if ch.isalpha():
                    model.counts[joined[:i]][ch.lower()] += weight
            # A syllable boundary is a place where a word may end, so add a
            # stop event for every token boundary (including the final one).
            pos = 0
            for token in tokens:
                pos += len(token)
                model.counts[joined[:pos]][STOP] += weight * STOP_WEIGHT

        return model

    def _counter(self, prefix: str) -> Optional[Counter[str]]:
        prefix = "".join(ch for ch in prefix.lower() if ch.isalpha())
        counter = self.counts.get(prefix)
        if not counter:
            # Back off to the longest known suffix, so a typo does not flatten
            # the whole keyboard.
            for cut in range(1, min(len(prefix), self.max_depth) + 1):
                counter = self.counts.get(prefix[cut:])
                if counter:
                    break
        return counter

    def next_probs(self, prefix: str) -> dict[str, float]:
        """Distribution over ``a``..``z`` after ``prefix``."""
        base = {ch: v / 100.0 for ch, v in _ENGLISH.items()}
        counter = self._counter(prefix)
        if not counter:
            return _smooth(base, base, 0.0)

        total = sum(v for k, v in counter.items() if k != STOP)
        if total <= 0:
            return _smooth(base, base, 0.0)
        empirical = {ch: counter.get(ch, 0) / total for ch in base}
        return _smooth(empirical, base)

    def start_probs(self) -> dict[str, float]:
        """Distribution over the first letter of a new word."""
        base = {ch: v / 100.0 for ch, v in _ENGLISH.items()}
        total = sum(self.starts.values())
        if total <= 0:
            return dict(base)
        empirical = {ch: self.starts.get(ch, 0) / total for ch in base}
        return _smooth(empirical, base, 0.04)

    def initial_of(self, text: str) -> Optional[str]:
        """Pinyin initial of the first character, or None if unknown."""
        if not text:
            return None
        return self.initials.get(text[0])

    def stop_prob(self, prefix: str) -> float:
        """Probability that the word ends with ``prefix`` instead of continuing."""
        counter = self._counter(prefix)
        if not counter:
            return 0.0
        letters = sum(counter.get(ch, 0.0) for ch in _ENGLISH)
        stop = counter.get(STOP, 0.0)
        if letters + stop <= 0:
            return 0.0
        return stop / (letters + stop)

    def is_complete_syllable(self, prefix: str) -> bool:
        return prefix.lower() in self.syllables

    def syllable_prefix(self, prefix: str) -> bool:
        """True if ``prefix`` is the start of at least one known syllable."""
        prefix = prefix.lower()
        if not prefix:
            return True
        return any(s.startswith(prefix) for s in self.syllables)

    def log_prob(self, prefix: str, ch: str) -> float:
        return math.log(max(self.next_probs(prefix).get(ch, 0.0), 1e-9))
