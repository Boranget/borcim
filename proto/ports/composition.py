"""Domain ports.

The core package depends on nothing here; these protocols describe what the
composition root must provide.  Adapters (RIME, phrase library, Qwen, the pinyin
model) implement them, and tests substitute fakes.
"""

from __future__ import annotations

from typing import Mapping, Protocol, Sequence

from core.facts import Candidate, Composition, Suggestion


class CompositionBackend(Protocol):
    """A stateful composition backend: RIME, the English lexicon, or a fake."""

    def press(
        self, key: str, code: str = "", *, shifted: bool = False
    ) -> str | None:
        """Press ``key="key"`` with an input code, backspace, or space.

        ``code`` is deliberately uninterpreted: a letter for a full keyboard or
        a digit for a nine-key group.  ``shifted`` carries uppercase intent
        separately because a digit has no case.  Returns text that the backend
        committed as a side effect, if any.
        """

    def commit(self) -> str | None:
        """Commit the composition and return the text."""

    def select(self, index: int) -> str | None:
        """Commit the candidate at ``index`` and return its text."""

    def cancel(self) -> None:
        """Discard the composition."""

    def page(self, direction: int) -> None:
        """Advance (``+1``) or rewind (``-1``) the candidate page."""

    def composition(self, before: str = "") -> Composition:
        """The current pre-edit, candidates and predictions.

        ``before`` is the text ahead of the cursor.  A backend whose
        predictions are tied to a committed prefix uses it to withhold
        predictions that no longer belong to the text on screen.
        """


class SuggestionProvider(Protocol):
    """Phrase, history and AI completions, already scored."""

    def suggest(self, before: str, after: str) -> Sequence[Suggestion]:
        ...

    def record(self, sentence: str) -> None:
        ...


class ScoringModel(Protocol):
    """Letter probabilities and candidate boosts for the current context."""

    def letter_weights(
        self,
        *,
        preedit: str,
        before: str,
        predictions: Sequence[Candidate],
    ) -> Mapping[str, float]:
        ...

    def source_boosts(
        self, before: str, texts: Sequence[str]
    ) -> Sequence[float]:
        ...
