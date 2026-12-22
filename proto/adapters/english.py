"""English input: a TV-aware lexicon, a composer backend and letter scoring.

The domain only knows the ports.  This module implements them for English:

* ``EnglishLexicon`` - word scores (wordfreq + TV-domain bonus), next-word
  bigrams counted from the TV/everyday phrase corpus, prefix completion and a
  SymSpell-style single-deletion index for spelling correction;
* ``EnglishBackend`` - the stateful composition port: typing builds a preedit
  with word / correction candidates, committing a word offers next-word
  predictions as associations, and switching to another layer or pressing
  space commits the current word (with natural English spacing);
* ``EnglishScoring`` - the letter distribution while composing (from lexicon
  continuations and word-end probability) and for the first letter of the next
  word when idle (global word-initial prior nudged by next-word predictions).
"""

from __future__ import annotations

import bisect
import gzip
import heapq
import json
import math
import re
from pathlib import Path
from typing import Mapping, Sequence

from core import Candidate, Composition

DATA = Path(__file__).resolve().parents[1] / "data" / "english.json.gz"

LETTERS = "abcdefghijklmnopqrstuvwxyz"
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
SENTENCE_END = frozenset(".!?。！？…")
LETTER_MASS = 0.92
PREDICTION_BOOST = 0.45

MAX_CANDIDATES = 30
MAX_PREDICTIONS = 8
# A common word typed completely gets a small additive bonus so an exact word
# ("hi") stays first over a more frequent longer prefix ("his"), while a
# frequent TV word ("wifi" for "wi") still wins over a rare exact prefix.
EXACT_BONUS = 1.6
CORRECTION_PENALTY = 1.5
FIRST_LETTER_PENALTY = 0.6
LETTER_SMOOTH = 0.03


def _one_edit(a: str, b: str) -> bool:
    """Whether ``a`` and ``b`` are one Damerau-Levenshtein edit apart."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        return (
            len(diffs) == 2
            and diffs[1] == diffs[0] + 1
            and a[diffs[0]] == b[diffs[1]]
            and a[diffs[1]] == b[diffs[0]]
        )
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif skipped:
            return False
        else:
            skipped = True
            j += 1
    return True


def _deletions(word: str) -> set[str]:
    variants = {word}
    for i in range(len(word)):
        variants.add(word[:i] + word[i + 1 :])
    return variants


def last_word(before: str) -> str:
    """The last ASCII word before the cursor, if any."""
    matches = list(WORD_RE.finditer(before))
    return matches[-1].group(0).lower() if matches else ""


def _apply_case(typed: str, word: str) -> str:
    if len(typed) > 1 and typed.isupper():
        return word.upper()
    if typed[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def _capitalize_next(before: str) -> bool:
    stripped = before.rstrip()
    return not stripped or stripped[-1] in SENTENCE_END


class EnglishLexicon:
    """Read-only English word and bigram statistics plus derived indexes."""

    def __init__(
        self,
        words: Mapping[str, float],
        bigrams: Mapping[str, Sequence[Sequence]] | None = None,
    ) -> None:
        self._score: dict[str, float] = {
            word.lower(): float(score) for word, score in words.items()
        }
        self._sorted: tuple[str, ...] = tuple(sorted(self._score))
        self.weights: dict[str, float] = {
            word: 10.0 ** (score / 2.0) for word, score in self._score.items()
        }
        self._bigrams: dict[str, tuple[tuple[str, float], ...]] = {
            str(prev).lower(): tuple((str(nxt).lower(), float(c)) for nxt, c in rows)
            for prev, rows in (bigrams or {}).items()
        }

        initial = [0.0] * 26
        letters = [0.0] * 26
        for word, weight in self.weights.items():
            if word and "a" <= word[0] <= "z":
                initial[ord(word[0]) - 97] += weight
            for ch in word:
                if "a" <= ch <= "z":
                    letters[ord(ch) - 97] += weight
        total_initial = sum(initial) or 1.0
        total_letters = sum(letters) or 1.0
        self._initial_probs = tuple(value / total_initial for value in initial)
        self._letter_probs = tuple(value / total_letters for value in letters)

        # SymSpell-style index: every one-character deletion (and the word
        # itself) maps back to the words that contain it.
        deletes: dict[str, list[str]] = {}
        for word in self._sorted:
            if len(word) < 3:
                continue
            for variant in _deletions(word):
                deletes.setdefault(variant, []).append(word)
        self._deletes: dict[str, tuple[str, ...]] = {
            key: tuple(value) for key, value in deletes.items()
        }
        self._next_cache: dict[str, tuple[tuple[float, ...], float]] = {}

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------

    @classmethod
    def from_data(cls, path: Path = DATA) -> "EnglishLexicon":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(raw.get("words", {}), raw.get("bigrams", {}))

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------

    def __contains__(self, word: str) -> bool:
        return word.lower() in self._score

    def __len__(self) -> int:
        return len(self._score)

    def score(self, word: str) -> float:
        return self._score.get(word.lower(), 0.0)

    def _prefix_slice(self, prefix: str) -> tuple[int, int]:
        return (
            bisect.bisect_left(self._sorted, prefix),
            bisect.bisect_left(self._sorted, prefix + "{"),
        )

    def candidates(self, typed: str, limit: int = MAX_CANDIDATES) -> list[tuple[str, float]]:
        """Ranked lowercase words for ``typed``: exact/prefix + corrections."""
        lower = typed.lower()
        if not lower:
            return []
        lo, hi = self._prefix_slice(lower)
        count = hi - lo
        scores: dict[str, float] = {}
        if count:
            words = self._sorted[lo:hi]
            top = (
                heapq.nlargest(limit, words, key=self._score.__getitem__)
                if count > limit
                else sorted(words, key=self._score.__getitem__, reverse=True)
            )
            for word in top:
                scores[word] = self._score[word]

        if len(lower) >= 3 and (lower in self._score or count < 3):
            for word, effective in self._corrections(lower):
                if effective > scores.get(word, -1e9):
                    scores[word] = effective

        if lower in self._score:
            scores[lower] = self._score[lower] + EXACT_BONUS

        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ordered[:limit]

    def _corrections(self, query: str) -> list[tuple[str, float]]:
        seen: set[str] = set()
        out: list[tuple[str, float]] = []
        for variant in _deletions(query):
            for word in self._deletes.get(variant, ()):
                if word in seen or word == query:
                    continue
                seen.add(word)
                if not _one_edit(query, word):
                    continue
                effective = self._score[word] - CORRECTION_PENALTY
                if word[0] != query[0]:
                    effective -= FIRST_LETTER_PENALTY
                out.append((word, effective))
        return out

    def predict(self, before: str, limit: int = MAX_PREDICTIONS) -> list[str]:
        prev = last_word(before)
        if not prev or prev not in self._score:
            return []
        rows = self._bigrams.get(prev, ())
        return [word for word, _ in rows[:limit] if word in self._score]

    def next_letters(self, prefix: str) -> tuple[tuple[float, ...], float]:
        """26 next-letter probabilities and the probability that the word ends."""
        key = prefix.lower()
        cached = self._next_cache.get(key)
        if cached is not None:
            return cached
        lo, hi = self._prefix_slice(key)
        counts = [0.0] * 26
        longer_total = 0.0
        for word in self._sorted[lo:hi]:
            if len(word) <= len(key):
                continue
            ch = word[len(key)]
            if "a" <= ch <= "z":
                weight = self.weights[word]
                counts[ord(ch) - 97] += weight
                longer_total += weight
        exact = self.weights.get(key, 0.0) if key else 0.0
        total = exact + longer_total
        stop = exact / total if total > 0 else 0.0
        if longer_total > 0:
            smooth = LETTER_SMOOTH * longer_total
            probs = tuple(
                (counts[i] + smooth * self._letter_probs[i]) / (longer_total + smooth)
                for i in range(26)
            )
        else:
            probs = self._letter_probs
        result = (probs, stop)
        if len(self._next_cache) >= 4096:
            self._next_cache.clear()
        self._next_cache[key] = result
        return result

    def initial_probs(self) -> tuple[float, ...]:
        return self._initial_probs


class EnglishBackend:
    """Stateful English composer implementing ``CompositionBackend``."""

    def __init__(self, lexicon: EnglishLexicon, limit: int = MAX_CANDIDATES) -> None:
        self.lexicon = lexicon
        self.limit = limit
        self.preedit = ""
        self._candidates: tuple[Candidate, ...] = ()
        self._predictions: tuple[Candidate, ...] = ()
        self._before = ""

    # -- helpers ------------------------------------------------------
    def _refresh_candidates(self) -> None:
        if not self.preedit:
            self._candidates = ()
            return
        out: list[Candidate] = []
        seen: set[str] = set()
        for word, _ in self.lexicon.candidates(self.preedit, self.limit):
            display = _apply_case(self.preedit, word)
            if display in seen:
                continue
            seen.add(display)
            out.append(Candidate(display))
        lower = self.preedit.lower()
        if lower not in self.lexicon and self.preedit not in seen and len(out) < self.limit:
            out.append(Candidate(self.preedit))
        self._candidates = tuple(out)

    def _join(self, word: str) -> str:
        before = self._before
        if not before:
            return word
        last = before[-1]
        if last.isascii() and (last.isalnum() or last in ",.!?;:%)]}\""):
            return " " + word
        return word

    # -- CompositionBackend -------------------------------------------
    def press(self, key: str, ch: str = "") -> str | None:
        if key == "letter":
            if ch:
                self.preedit += ch
                self._refresh_candidates()
            return None
        if key == "backspace":
            if self.preedit:
                self.preedit = self.preedit[:-1]
                self._refresh_candidates()
            return None
        if key == "space":
            text = self.commit()
            return None if text is None else text + " "
        raise ValueError(f"unknown press: {key}")

    def commit(self) -> str | None:
        if not self.preedit:
            return None
        word = self._candidates[0].text if self._candidates else self.preedit
        self.preedit = ""
        self._candidates = ()
        return self._join(word)

    def select(self, index: int) -> str | None:
        if self.preedit:
            if not 0 <= index < len(self._candidates):
                return None
            word = self._candidates[index].text
            self.preedit = ""
            self._candidates = ()
            return self._join(word)
        if not 0 <= index < len(self._predictions):
            return None
        return self._join(self._predictions[index].text)

    def cancel(self) -> None:
        self.preedit = ""
        self._candidates = ()

    def page(self, direction: int) -> None:
        return None

    def composition(self, before: str = "") -> Composition:
        self._before = before
        if self.preedit:
            if not self._candidates:
                self._refresh_candidates()
            return Composition(
                preedit=self.preedit,
                candidates=self._candidates,
                page_no=0,
                last_page=True,
            )
        capitalize = _capitalize_next(before)
        words = self.lexicon.predict(before)
        self._predictions = tuple(
            Candidate(word[:1].upper() + word[1:] if capitalize else word)
            for word in words
        )
        return Composition(predictions=self._predictions)


class EnglishScoring:
    """English letter weights implementing ``ScoringModel``."""

    def __init__(self, lexicon: EnglishLexicon) -> None:
        self.lexicon = lexicon

    def letter_weights(
        self,
        *,
        preedit: str,
        before: str,
        predictions: Sequence[Candidate],
    ) -> Mapping[str, float]:
        if preedit:
            probs, stop = self.lexicon.next_letters(preedit)
            mass = max(0.08, 1.0 - stop)
            return {ch: probs[i] * mass for i, ch in enumerate(LETTERS)}

        probs = list(self.lexicon.initial_probs())
        if predictions:
            boost = [0.0] * 26
            for i, cand in enumerate(predictions[:8]):
                first = cand.text[:1].lower()
                if len(first) == 1 and "a" <= first <= "z":
                    boost[ord(first) - 97] += math.exp(-i / 3.0)
            total = sum(boost)
            if total > 0:
                probs = [
                    (1.0 - PREDICTION_BOOST) * base
                    + PREDICTION_BOOST * extra / total
                    for base, extra in zip(probs, boost)
                ]
        total = sum(probs) or 1.0
        return {
            ch: probs[i] / total * LETTER_MASS for i, ch in enumerate(LETTERS)
        }

    def source_boosts(self, before: str, texts: Sequence[str]) -> Sequence[float]:
        return (1.0,) * len(texts)
