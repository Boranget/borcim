"""The one text truth, and the one definition of sentence boundaries.

``TextBuffer`` is the only place committed text lives.  Everything that needs
to ask "is the cursor at the start of a sentence?" or "what was the last
sentence?" asks this module, so the former three definitions (engine, phrases,
context model) cannot drift apart again.

Boundaries come in two flavours:

* ``TERMINATORS`` end a sentence - full stops, question/exclamation marks, an
  ellipsis, and a newline;
* ``CLAUSE_END`` only separates clauses (commas, colons) and must not be
  treated as a sentence start by completion or the context model.
"""

from __future__ import annotations

from dataclasses import dataclass

SENTENCE_END = frozenset("。！？!?…")
NEWLINE = frozenset("\n\r")
TERMINATORS = SENTENCE_END | NEWLINE
CLAUSE_END = frozenset("，、；：,;:")

MIN_LEARNED = 2
MAX_LEARNED = 80


@dataclass(frozen=True)
class TextBuffer:
    """Committed text plus the caret, always consistent.

    ``cursor`` is a character offset into ``text``; a frozen buffer makes an
    out-of-range caret impossible, so every downstream slice is safe.
    """

    text: str = ""
    cursor: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.cursor <= len(self.text):
            raise ValueError(f"cursor {self.cursor} outside 0..{len(self.text)}")

    @classmethod
    def at(cls, text: str, cursor: int | None = None) -> "TextBuffer":
        n = len(text)
        return cls(text, n if cursor is None else max(0, min(n, cursor)))

    @property
    def before(self) -> str:
        return self.text[: self.cursor]

    @property
    def after(self) -> str:
        return self.text[self.cursor :]

    def insert(self, text: str) -> "TextBuffer":
        if not text:
            return self
        return TextBuffer(self.before + text + self.after, self.cursor + len(text))

    def backspace(self) -> "TextBuffer":
        if self.cursor == 0:
            return self
        return TextBuffer(self.before[:-1] + self.after, self.cursor - 1)

    def replace(self, text: str, cursor: int | None = None) -> "TextBuffer":
        return TextBuffer.at(text, cursor)


def ends_sentence(text: str) -> bool:
    return bool(text) and text[-1] in TERMINATORS


def at_sentence_start(before: str) -> bool:
    """True when ``before`` is empty or ends with a sentence terminator."""
    return not before or before[-1] in TERMINATORS


def sentence_head(before: str) -> str:
    """The text after the last sentence terminator."""
    for i in range(len(before) - 1, -1, -1):
        if before[i] in TERMINATORS:
            return before[i + 1 :]
    return before


def recordable(buffer: TextBuffer) -> str | None:
    """The sentence ending at the caret, if it is worth learning."""
    tail = sentence_head(buffer.before).strip()
    if MIN_LEARNED <= len(tail) <= MAX_LEARNED:
        return tail
    return None


def closes_sentence(ch: str) -> bool:
    return bool(ch) and ch in TERMINATORS
