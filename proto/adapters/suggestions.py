"""The phrase library behind the suggestion port."""

from __future__ import annotations

from typing import Sequence

from core import Suggestion, SuggestionSource

from .phrase_store import CompletionStore

_SOURCES = {
    "短语": SuggestionSource.PHRASE,
    "历史": SuggestionSource.HISTORY,
}


class NullSuggestions:
    """A provider for a language without phrase/history completions."""

    def suggest(self, before: str, after: str) -> Sequence[Suggestion]:
        return ()

    def record(self, sentence: str) -> None:
        return None


class PhraseSuggestions:
    def __init__(self, store: CompletionStore, limit: int = 3) -> None:
        self.store = store
        self.limit = limit

    def suggest(self, before: str, after: str) -> Sequence[Suggestion]:
        return tuple(
            Suggestion(
                text=item.text,
                label=item.label,
                weight=item.p,
                source=_SOURCES.get(item.source, SuggestionSource.PHRASE),
                starter=item.starter,
            )
            for item in self.store.suggest(before, after, self.limit)
        )

    def record(self, sentence: str) -> None:
        self.store.record(sentence)
