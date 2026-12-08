"""Contextual phrase completions for the five-key keyboard.

This is the first completion layer and it uses no model: a small phrase library
for TV-style utterances plus the text the user has already committed.  Given
the text before the cursor it returns the *remainder* of phrases that continue
it, e.g. ``before="我想看"`` -> ``"电影"``.

Later a small language model can implement the same ``suggest`` interface and
be merged with these results; the input path only needs a list of ``Suggestion``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DATA = Path(__file__).resolve().parents[1] / "data" / "phrases.json"
HISTORY = Path(__file__).resolve().parents[1] / ".cache" / "completion_history.json"

MAX_SUGGESTIONS = 3
MAX_CONTEXT = 40
MAX_REMAINDER = 18
MAX_HISTORY = 200

SENTENCE_END = set(" \t\n。！？，、；：,.!?;:")


@dataclass(frozen=True)
class Suggestion:
    text: str  # what to insert at the cursor
    label: str  # bubble label (may be shortened)
    p: float
    source: str  # 短语 | 历史
    full: str = ""
    # True when the phrase does not continue anything the user typed, i.e. the
    # store is guessing a sentence opener.  Such a bubble must not take Enter.
    starter: bool = False


def _label(text: str) -> str:
    return text if len(text) <= 10 else text[:9] + "…"


class CompletionStore:
    """Phrase library + per-user history, scored by context match length."""

    def __init__(
        self,
        phrase_path: Path | str = DATA,
        history_path: Optional[Path | str] = HISTORY,
        load_history: bool = True,
    ) -> None:
        self.phrases: list[dict] = []
        self.history: dict[str, int] = {}
        self._history_path = Path(history_path) if history_path else None

        try:
            raw = json.loads(Path(phrase_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = []
        for item in raw:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            self.phrases.append(
                {
                    "text": text,
                    "weight": float(item.get("weight", 1)),
                    "starter": bool(item.get("starter", False)),
                }
            )

        if load_history and self._history_path and self._history_path.exists():
            try:
                raw_history = json.loads(
                    self._history_path.read_text(encoding="utf-8")
                )
                if isinstance(raw_history, dict):
                    self.history = {
                        str(k): int(v)
                        for k, v in raw_history.items()
                        if str(k).strip()
                    }
            except (OSError, ValueError, json.JSONDecodeError):
                self.history = {}

    # ------------------------------------------------------------------
    # learning
    # ------------------------------------------------------------------

    def record(self, text: str) -> None:
        """Remember a sentence the user finished. Called on completion/newline."""
        text = text.strip()
        if len(text) < 2 or len(text) > 80:
            return
        self.history[text] = min(20, self.history.get(text, 0) + 1)
        if len(self.history) > MAX_HISTORY:
            keep = sorted(
                self.history.items(), key=lambda kv: kv[1], reverse=True
            )[:MAX_HISTORY]
            self.history = dict(keep)
        self._save()

    def _save(self) -> None:
        if not self._history_path:
            return
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            self._history_path.write_text(
                json.dumps(self.history, ensure_ascii=False, indent=0),
                encoding="utf-8",
            )
        except OSError:
            pass

    # ------------------------------------------------------------------
    # suggestions
    # ------------------------------------------------------------------

    def suggest(
        self,
        before: str,
        after: str = "",
        limit: int = MAX_SUGGESTIONS,
    ) -> list[Suggestion]:
        """Phrases that continue ``before`` at the cursor."""
        before = before[-MAX_CONTEXT:]
        # With an empty input box there is no context to continue, and a
        # "best guess" sentence would steal the focus from the letter the user
        # wants.  Starters only appear after the first sentence is under way.
        if not before.strip():
            return []
        boundary = before[-1] in SENTENCE_END
        # Only complete at the end of a sentence for now.  Mid-sentence
        # insertion is supported by the session but phrase matching there is
        # usually wrong, and the after-cursor text would have to be reflowed.
        if after.strip():
            return []

        best: dict[str, Suggestion] = {}

        def consider(
            full: str, k: int, weight: float, source: str, starter: bool
        ) -> None:
            if k < 0 or k >= len(full):
                return
            remainder = full[k:]
            if not remainder or len(remainder) > MAX_REMAINDER:
                return
            if k == 0 and (not boundary or not starter):
                return
            if k == 0:
                # A sentence starter is a guess from the situation, not from
                # what the user typed: keep it in the ring but do not steal
                # the focus from the letters.
                confidence = 0.22 * min(1.0, weight / 3.0)
            else:
                context = 1.0 - math.exp(-k / 2.2)
                confidence = (0.25 + 0.75 * context) * (
                    0.55 + 0.45 * min(1.0, weight / 3.0)
                )
                confidence *= 1.0 / (1.0 + 0.05 * max(0, len(remainder) - 3))
                if source == "历史":
                    confidence *= 1.25
            p = min(0.42, 0.07 + 0.34 * confidence)
            current = best.get(remainder)
            if current is None or p > current.p:
                best[remainder] = Suggestion(
                    text=remainder,
                    label=_label(remainder),
                    p=p,
                    source=source,
                    full=full,
                    starter=k == 0,
                )

        for phrase in self.phrases:
            full = phrase["text"]
            starter = phrase["starter"]
            k = _match_length(before, full)
            if k == 0 and not starter:
                continue
            # One shared character ("好" -> "好的谢谢") is almost always a
            # false positive for a library phrase.  Wait for two characters;
            # the user's own history is allowed to match one.
            if 0 < k < 2:
                continue
            consider(full, k, phrase["weight"], "短语", starter)

        for full, count in self.history.items():
            k = _match_length(before, full)
            if k == 0 and not boundary:
                continue
            weight = 4.0 + min(2.0, count * 0.2)
            consider(full, k, weight, "历史", True)

        ordered = sorted(best.values(), key=lambda s: s.p, reverse=True)
        return ordered[:limit]


def _match_length(before: str, full: str) -> int:
    """Longest ``k`` such that ``before`` ends with ``full[:k]``."""
    limit = min(len(before), len(full))
    for k in range(limit, 0, -1):
        if before.endswith(full[:k]):
            return k
    return 0
