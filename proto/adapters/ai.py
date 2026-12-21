"""Async model suggestions, tagged with the token they were requested for.

The model runs on a worker thread and knows nothing about sessions.  It reports
``(context, completions)``; this adapter maps the context back to the token the
session was on when it asked, and hands the caller a ``(token, suggestions)``
pair.  A result whose token has moved on is discarded by the session, so a late
answer can never reappear over newer text.
"""

from __future__ import annotations

from typing import Callable, Sequence

from core import Suggestion, SuggestionSource

from .qwen import AsyncCompleter, QwenCompleter

MIN_WEIGHT = 0.05


class AiSuggestions:
    def __init__(
        self,
        completer: QwenCompleter,
        on_result: Callable[[int, tuple[Suggestion, ...]], None],
        debounce: float = 0.4,
    ) -> None:
        self._tokens: dict[str, int] = {}
        self._on_result = on_result
        self._worker = AsyncCompleter(completer, self._deliver, debounce)

    def request(self, token: int, before: str) -> None:
        self._tokens[before] = token
        self._worker.request(before)

    def stop(self) -> None:
        self._tokens.clear()
        self._worker.stop()

    def _deliver(self, before: str, items: Sequence) -> None:
        token = self._tokens.pop(before, None)
        if token is None:
            return
        suggestions = tuple(
            Suggestion(
                text=item.text,
                label=item.label,
                weight=max(MIN_WEIGHT, item.p),
                source=SuggestionSource.AI,
            )
            for item in items
            if item.text
        )
        if suggestions:
            self._on_result(token, suggestions)
