"""Letter probabilities and candidate boosts from the pinyin/context models.

This is where the statistical ladder lives: syllable continuation while
composing, word-initial distribution when idle, and the corpus context model on
top.  The domain only receives numbers.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from core import Candidate
from core.layers import T9_GROUPS

from .context_model import ContextModel
from .pinyin_model import PinyinLetterModel

LETTER_MASS = 0.92
PREDICTION_BOOST = 0.45
_T9_LETTERS = {digit: letters for digit, letters in T9_GROUPS}
_T9_DIGIT = {
    letter: digit for digit, letters in T9_GROUPS for letter in letters
}


def _normalise(scores: Mapping[str, float], total: float) -> dict[str, float]:
    mass = sum(scores.values())
    if mass <= 0:
        return {key: 0.0 for key in scores}
    return {key: value / mass * total for key, value in scores.items()}


class PinyinScoring:
    def __init__(self, model: PinyinLetterModel, context: ContextModel) -> None:
        self.model = model
        self.context = context
        # Syllable digit codes let the approximate nine-key distribution
        # decode a digit pre-edit like "64 426" back to "nihao" before asking
        # the letter model what may follow.  This is only a deterministic
        # approximation for laying out the next group keys; RIME still owns
        # the real candidates.  Ties break by dictionary transition mass.
        grouped: dict[str, list[str]] = {}
        for syllable in model.syllables:
            if not syllable.isascii() or not syllable.isalpha():
                continue
            if any(ch not in _T9_DIGIT for ch in syllable):
                continue
            code = "".join(_T9_DIGIT[ch] for ch in syllable)
            grouped.setdefault(code, []).append(syllable)
        self._t9_syllables = {
            code: tuple(
                sorted(
                    syllables,
                    key=lambda s: (
                        -sum(model.counts.get(s, {}).values()),
                        s,
                    ),
                )
            )
            for code, syllables in grouped.items()
        }
        self._t9_max_len = max((len(code) for code in self._t9_syllables), default=1)
        self._t9_cache: dict[str, str] = {}

    def letter_weights(
        self,
        *,
        preedit: str,
        before: str,
        predictions: Sequence[Candidate],
    ) -> Mapping[str, float]:
        if not preedit:
            probs = self.context.distribution(before)
            if not probs:
                probs = self.model.start_probs()
            return _normalise(self._boost(probs, predictions), LETTER_MASS)

        # The continuation mass is 1 - P(word ends here).  A complete word such
        # as "zhonghua" leaves only a fraction for further letters, so its top
        # candidate outranks a speculative next letter and Enter commits.
        if any(ch.isdigit() for ch in preedit):
            # Nine-key pinyin pre-edit is digits.  RIME resolves the real
            # ambiguity; for laying out the eight group keys an approximate
            # decode (most likely letter per digit under the pinyin model) is
            # enough, and projection sums each group's member weights.
            preedit = self._decode_t9(preedit)
        mass = max(0.08, 1.0 - self.model.stop_prob(preedit))
        return _normalise(self.model.next_probs(preedit), mass)

    def _decode_t9(self, preedit: str) -> str:
        cached = self._t9_cache.get(preedit)
        if cached is not None:
            return cached
        digits = "".join(ch for ch in preedit if ch.isdigit())
        out: list[str] = []
        i = 0
        while i < len(digits):
            chosen = ""
            for j in range(
                min(len(digits), i + self._t9_max_len), i, -1
            ):
                options = self._t9_syllables.get(digits[i:j])
                if options:
                    chosen = options[0]
                    i = j
                    break
            if chosen:
                out.append(chosen)
                continue
            # No whole syllable starts here: finish the partial syllable by
            # picking the most likely model letter in each digit's group.
            for digit in digits[i:]:
                letters = _T9_LETTERS.get(digit, "")
                if not letters:
                    continue
                prefix = "".join(out)
                probs = (
                    self.model.next_probs(prefix)
                    if prefix
                    else self.model.start_probs()
                )
                out.append(max(letters, key=lambda ch: probs.get(ch, 0.0)))
            break
        decoded = "".join(out)
        if len(self._t9_cache) >= 512:
            self._t9_cache.clear()
        self._t9_cache[preedit] = decoded
        return decoded

    def _boost(
        self, probs: Mapping[str, float], predictions: Sequence[Candidate]
    ) -> dict[str, float]:
        """Nudge the first-letter distribution toward RIME's predicted words."""
        if not predictions:
            return dict(probs)
        boost: dict[str, float] = {}
        for i, cand in enumerate(predictions[:8]):
            initial = self.model.initial_of(cand.text)
            if initial:
                boost[initial] = boost.get(initial, 0.0) + math.exp(-i / 3.0)
        total = sum(boost.values())
        if total <= 0:
            return dict(probs)
        mixed = dict(probs)
        for ch, value in boost.items():
            mixed[ch] = mixed.get(ch, 0.0) + PREDICTION_BOOST * value / total
        return mixed

    def source_boosts(
        self, before: str, texts: Sequence[str]
    ) -> Sequence[float]:
        """Per-candidate multiplier from ``P(initial | context) / P(initial)``."""
        dist = self.context.distribution(before)
        if not dist:
            return (1.0,) * len(texts)
        base = self.context.global_probs()
        out: list[float] = []
        for text in texts:
            initial = self.model.initial_of(text)
            prior = base.get(initial, 0.0) if initial else 0.0
            if not initial or prior <= 0 or initial not in dist:
                out.append(1.0)
                continue
            ratio = dist[initial] / prior
            out.append(max(0.6, min(2.0, ratio**0.35)))
        return tuple(out)
