"""Projection facts: what the outside world currently offers.

``Facts`` is the only way external information enters the domain.  The
composition (pre-edit, candidates, predictions) comes from the composition
backend, the suggestions from the phrase/history/AI pipeline, and the letter
weights from a scoring model.  Nothing here touches RIME, files or threads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


@dataclass(frozen=True)
class Candidate:
    text: str
    comment: str = ""


@dataclass(frozen=True)
class Composition:
    preedit: str = ""
    candidates: tuple[Candidate, ...] = ()
    predictions: tuple[Candidate, ...] = ()
    page_no: int = 0
    last_page: bool = True

    @property
    def source(self) -> tuple[Candidate, ...]:
        """Candidates while composing, predictions when idle."""
        return self.candidates if self.preedit else self.predictions


class SuggestionSource(str, Enum):
    PHRASE = "phrase"
    HISTORY = "history"
    AI = "ai"


@dataclass(frozen=True)
class Suggestion:
    text: str
    label: str
    weight: float
    source: SuggestionSource = SuggestionSource.PHRASE
    # A sentence opener is a guess worth offering but never worth stealing
    # Enter from the first letter.
    starter: bool = False


@dataclass(frozen=True)
class Facts:
    composition: Composition = field(default_factory=Composition)
    suggestions: tuple[Suggestion, ...] = ()
    # Current layer's key weights: pinyin/English probabilities on the letters
    # layer, unused on the fixed layers.
    letters: Mapping[str, float] = field(default_factory=dict)
    # Per-candidate multiplier from the context model, indexed like
    # ``composition.source``.
    boosts: tuple[float, ...] = ()
