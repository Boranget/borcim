"""Deterministic stand-ins for the composition backend and scoring model.

They implement the domain ports with in-memory tables, so the whole input path
can be driven without RIME, ONNX or any file access.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from core import Candidate, Composition, Suggestion

LETTER_WEIGHTS = {ch: 0.92 / 26 for ch in "abcdefghijklmnopqrstuvwxyz"}


class FakeBackend:
    def __init__(
        self,
        words: Mapping[str, Sequence[str]] | None = None,
        after: Mapping[str, Sequence[str]] | None = None,
        page_size: int = 10,
    ) -> None:
        self.words = {key: tuple(value) for key, value in (words or {}).items()}
        self.after = {key: tuple(value) for key, value in (after or {}).items()}
        self.page_size = page_size
        self.preedit = ""
        self.candidates: tuple[Candidate, ...] = ()
        self.predictions: tuple[Candidate, ...] = ()
        # The last segment committed; predictions only fit a buffer that
        # still ends with it (an external edit bypasses the backend history).
        self.last_commit: str | None = None
        # Associations per committed segment, offered again when backspace
        # returns to an earlier segment.
        self.remembered: dict[str, tuple[Candidate, ...]] = {}
        self.page_no = 0
        self.last_page = True
        self.cancels = 0

    # -- helpers ------------------------------------------------------
    def _current(self) -> tuple[str, ...]:
        if not self.preedit:
            return ()
        return self.words.get(self.preedit, (f"{self.preedit}?",))

    def _sync(self) -> None:
        if self.preedit:
            self.candidates = tuple(Candidate(text) for text in self._current())
        else:
            self.candidates = ()
        self.page_no = 0
        self.last_page = True

    # -- port ---------------------------------------------------------
    def press(
        self, key: str, code: str = "", *, shifted: bool = False
    ) -> str | None:
        if key == "key":
            self.preedit += code
            self._sync()
            return None
        if key == "backspace":
            self.preedit = self.preedit[:-1]
            self._sync()
            return None
        if key == "space":
            return self.commit()
        raise ValueError(f"unknown press: {key}")

    def _predict(self, text: str) -> tuple[Candidate, ...]:
        self.last_commit = text
        page = tuple(Candidate(word) for word in self.after.get(text, ()))
        if page or text not in self.remembered:
            self.remembered[text] = page
        return page

    def commit(self) -> str | None:
        if not self.preedit:
            return None
        text = self._current()[0]
        self.preedit = ""
        self.candidates = ()
        self.predictions = self._predict(text)
        return text

    def select(self, index: int) -> str | None:
        if self.preedit:
            words = self._current()
            if not 0 <= index < len(words):
                return None
            text = words[index]
        else:
            if not 0 <= index < len(self.predictions):
                return None
            text = self.predictions[index].text
        self.preedit = ""
        self.candidates = ()
        self.predictions = self._predict(text)
        return text

    def cancel(self) -> None:
        self.cancels += 1
        self.preedit = ""
        self._sync()

    def page(self, direction: int) -> None:
        self.page_no = max(0, self.page_no + direction)
        self.last_page = self.page_no * self.page_size + self.page_size >= len(
            self.predictions
        )

    def _predictions_match(self, before: str) -> bool:
        if self.last_commit is None:
            return before == ""
        return before.endswith(self.last_commit)

    def _remembered_for(self, before: str) -> tuple[Candidate, ...]:
        best: tuple[Candidate, ...] = ()
        longest = 0
        for text, page in self.remembered.items():
            if len(text) > longest and before.endswith(text):
                best, longest = page, len(text)
        return best

    def composition(self, before: str = "") -> Composition:
        if self._predictions_match(before):
            predictions = self.predictions
        else:
            predictions = self._remembered_for(before)
        return Composition(
            preedit=self.preedit,
            candidates=self.candidates,
            predictions=predictions,
            page_no=self.page_no,
            last_page=self.last_page,
        )


class FakeScoring:
    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        boosts: Sequence[float] | None = None,
    ) -> None:
        self.weights = dict(weights or LETTER_WEIGHTS)
        self.boosts = tuple(boosts) if boosts is not None else None
        self.calls = 0

    def letter_weights(
        self,
        *,
        preedit: str,
        before: str,
        predictions: Sequence[Candidate],
    ) -> Mapping[str, float]:
        self.calls += 1
        if preedit:
            return {ch: 0.01 for ch in self.weights}
        return dict(self.weights)

    def source_boosts(self, before: str, texts: Sequence[str]) -> Sequence[float]:
        if self.boosts is None:
            return (1.0,) * len(texts)
        return self.boosts


class FakeProvider:
    def __init__(self, suggestions: Sequence[Suggestion] = ()) -> None:
        self.items = tuple(suggestions)
        self.recorded: list[str] = []

    def suggest(self, before: str, after: str) -> Sequence[Suggestion]:
        if after:
            return ()
        return self.items

    def record(self, sentence: str) -> None:
        self.recorded.append(sentence)
