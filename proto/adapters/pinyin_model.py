"""Character-level pinyin letter model built from a Rime dictionary and lexicon.

Given the raw preedit (e.g. ``"nih"``) we want a probability distribution over
the next typed letter.  Two local sources are counted:

* ``luna_pinyin.dict.yaml`` covers every syllable and its continuations;
* ``proto/data/vocab.json.gz`` adds modern weighted words (including words the
  dictionary lacks, such as 这个/你好/中国), so a complete syllable can also
  predict the first letter of the next syllable instead of only extending
  itself.

Counts are keyed by the typed letter prefix.  A token boundary keeps its own
``follows`` table so ``zhe`` can offer both ``n`` (zhen) and the next-syllable
initials of 这个/这样/这里.  This is intentionally not a language model: it is
only a positional prior for the bubble grid.

    for each word's code tokens:
        within-syllable transitions -> counts[prefix][next]
        token boundaries             -> follows[prefix][next] and STOP
"""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

DEFAULT_DICT = Path(__file__).resolve().parents[2] / "rime" / "data" / "luna_pinyin.dict.yaml"
DEFAULT_VOCAB = Path(__file__).resolve().parents[1] / "data" / "vocab.json.gz"
# Only modern high-frequency words are needed for letter transitions; the
# full lexicon has 200k weight-1 domain names that would mostly add noise.
VOCAB_LIMIT = 60000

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

# When only a few phrase rows continue after a boundary, trust the global
# next-syllable initial prior until the local counts have this much weight.
FOLLOW_SMOOTH = 25.0

# At a complete syllable, the next key can either continue that syllable
# (zhe -> n for zhen) or start the next syllable of a word (zhe -> j for
# zhejian).  Single-character frequencies make the first kind look far more
# common than it is while someone is typing a whole word; mix the cross-
# syllable follow distribution in with this preference when both exist.
FOLLOW_PREFERENCE = 0.35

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
    # Transitions from a complete token boundary into the next token.  Kept
    # apart from ``counts`` so complete syllables can favour a new syllable.
    follows: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    # Initial-letter counts of all non-first syllables (the follow prior).
    follow_starts: Counter[str] = field(default_factory=Counter)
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

    @staticmethod
    def _tokens(code: str) -> list[str]:
        return [
            token.lower()
            for token in code.replace("'", " ").split()
            if token.isascii() and token.isalpha()
        ]

    def _learn(self, tokens: list[str], weight: float) -> None:
        if not tokens:
            return
        self.syllables.update(tokens)
        joined = "".join(tokens)
        self.max_depth = max(self.max_depth, len(joined))
        pos = 0
        for ti, token in enumerate(tokens):
            for j, ch in enumerate(token):
                if ti > 0 and j == 0:
                    # The first letter of a later token is recorded in
                    # ``follows`` instead, so the two distributions never
                    # double-count the same transition.
                    continue
                self.counts[joined[: pos + j]][ch] += weight
            pos += len(token)
            # Every token boundary can end a word, and (when another token
            # follows) can start the next syllable.
            self.counts[joined[:pos]][STOP] += weight * STOP_WEIGHT
            if ti + 1 < len(tokens):
                letter = tokens[ti + 1][0]
                self.follows[joined[:pos]][letter] += weight
                self.follow_starts[letter] += weight

    def add_words(self, entries: list[tuple[str, str, float]], limit: int) -> None:
        """Learn modern word transitions; ``weight`` is compressed by sqrt."""
        for _text, code, count in entries[:limit]:
            tokens = self._tokens(code)
            if tokens and tokens[0][0].isalpha():
                self.starts[tokens[0][0]] += math.sqrt(max(count, 1.0))
            self._learn(tokens, math.sqrt(max(count, 1.0)))

    @classmethod
    def from_dict(
        cls,
        path: Path = DEFAULT_DICT,
        *,
        vocab: Optional[Path] = DEFAULT_VOCAB,
        vocab_limit: int = VOCAB_LIMIT,
    ) -> "PinyinLetterModel":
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

            tokens = model._tokens(code)
            if tokens:
                initial = tokens[0][0]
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
            model._learn(tokens, weight)

        if vocab is not None and vocab.exists():
            with gzip.open(vocab, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
            entries = payload.get("entries", [])
            if entries:
                model.add_words(entries, vocab_limit)
        return model

    def _counters(
        self, prefix: str
    ) -> tuple[Optional[Counter[str]], Optional[Counter[str]]]:
        prefix = "".join(ch for ch in prefix.lower() if ch.isalpha())
        for cut in range(0, min(len(prefix), self.max_depth) + 1):
            key = prefix[cut:]
            counter = self.counts.get(key)
            follow = self.follows.get(key)
            if counter or follow:
                return counter, follow
        return None, None

    def _start_dist(self) -> dict[str, float]:
        base = {ch: v / 100.0 for ch, v in _ENGLISH.items()}
        total = sum(self.starts.values())
        if total <= 0:
            return base
        empirical = {ch: self.starts.get(ch, 0) / total for ch in base}
        return empirical

    def _follow_prior(self) -> dict[str, float]:
        base = {ch: v / 100.0 for ch, v in _ENGLISH.items()}
        total = sum(self.follow_starts.values())
        if total <= 0:
            return self._start_dist()
        empirical = {ch: self.follow_starts.get(ch, 0) / total for ch in base}
        return _smooth(empirical, base, 0.08)

    def next_probs(self, prefix: str) -> dict[str, float]:
        """Distribution over ``a``..``z`` after ``prefix``."""
        base = {ch: v / 100.0 for ch, v in _ENGLISH.items()}
        counter, follow = self._counters(prefix)
        letters = sum(v for k, v in (counter or {}).items() if k != STOP)
        follows = sum(follow.values()) if follow else 0.0
        if letters <= 0 and follows <= 0:
            return _smooth(base, base, 0.0)

        cont_dist: Optional[dict[str, float]] = None
        if letters > 0 and counter is not None:
            empirical = {ch: counter.get(ch, 0) / letters for ch in base}
            cont_dist = _smooth(empirical, base)

        follow_dist: Optional[dict[str, float]] = None
        if follows > 0 and follow is not None:
            empirical = {ch: follow.get(ch, 0) / follows for ch in base}
            prior = self._follow_prior()
            trust = follows / (follows + FOLLOW_SMOOTH)
            follow_dist = {
                ch: trust * empirical.get(ch, 0.0) + (1.0 - trust) * prior.get(ch, 0.0)
                for ch in base
            }

        if follow_dist is None:
            assert cont_dist is not None
            return cont_dist
        if cont_dist is None:
            return follow_dist
        weight = FOLLOW_PREFERENCE
        return {
            ch: weight * follow_dist.get(ch, 0.0)
            + (1.0 - weight) * cont_dist.get(ch, 0.0)
            for ch in base
        }

    def start_probs(self) -> dict[str, float]:
        """Distribution over the first letter of a new word."""
        base = {ch: v / 100.0 for ch, v in _ENGLISH.items()}
        empirical = self._start_dist()
        return _smooth(empirical, base, 0.04)

    def initial_of(self, text: str) -> Optional[str]:
        """Pinyin initial of the first character, or None if unknown."""
        if not text:
            return None
        return self.initials.get(text[0])

    def stop_prob(self, prefix: str) -> float:
        """Probability that the word ends with ``prefix`` instead of continuing."""
        counter, follow = self._counters(prefix)
        if counter is None:
            return 0.0
        letters = sum(counter.get(ch, 0.0) for ch in _ENGLISH)
        letters += sum(follow.values()) if follow else 0.0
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
