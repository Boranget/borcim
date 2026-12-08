"""Letter probabilities and candidate boosts from the pinyin/context models.

This is where the statistical ladder lives: syllable continuation while
composing, word-initial distribution when idle, and the corpus context model on
top.  The domain only receives numbers.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from core import Candidate

from .context_model import ContextModel
from .pinyin_model import PinyinLetterModel

LETTER_MASS = 0.92
PREDICTION_BOOST = 0.45


def _normalise(scores: Mapping[str, float], total: float) -> dict[str, float]:
    mass = sum(scores.values())
    if mass <= 0:
        return {key: 0.0 for key in scores}
    return {key: value / mass * total for key, value in scores.items()}


class PinyinScoring:
    def __init__(self, model: PinyinLetterModel, context: ContextModel) -> None:
        self.model = model
        self.context = context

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
        mass = max(0.08, 1.0 - self.model.stop_prob(preedit))
        return _normalise(self.model.next_probs(preedit), mass)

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
