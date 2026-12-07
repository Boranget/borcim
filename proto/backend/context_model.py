"""Context model for the first letter of the next syllable.

``pinyin_model.py`` knows how a syllable continues, but after every commit the
preedit is empty and the only signal left is the global word-initial
distribution (``start_probs``, derived from the dictionary, so it reflects how
many *different* syllables start with a letter, not how often people type it).
Measurements put about two thirds of all letter arrows into these first
letters, and w-initiated words such as 我/我 们 sit around rank 17 under that
prior.

This module learns, from a plain text corpus:

* ``global``: how often each pinyin initial occurs at all (the base prior);
* ``start``: how often a sentence *opens* with each initial;
* ``uni``/``bi``: how often each initial follows the previous 1-2 characters.

It is a counting model, not a neural one: a few hundred KB on disk,
sub-millisecond lookup, easy to inspect and retrain
(``proto/tools/build_context_model.py``).  Lookups back off from two
characters to one to the global prior, so a sparse corpus never flattens the
keyboard or invents a context it has not seen.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "proto" / "data" / "context_model.json.gz"

# A context needs a few sightings before it is trusted; below this the next
# level of backoff is used instead.
MIN_CONTEXT_COUNT = 4
# Share of the global distribution mixed into every context row.  Keeps rare
# initials reachable and makes the map continuous when a row is dominated by
# one follower.
SMOOTH = 0.12

# Characters that end a sentence: the next character opens a new one and the
# previous characters no longer predict it.
SENTENCE_END = "。！？!?…\n\r.;"


def is_cjk(ch: str) -> bool:
    """BMP ideographs plus extensions B-F (rare names, wikis)."""
    return (
        "\u3400" <= ch <= "\u9fff"
        or "\uf900" <= ch <= "\ufaff"
        or "\U00020000" <= ch <= "\U0002fa1f"
    )


def _probabilities(row: dict[str, int], total: int) -> dict[str, float]:
    return {ch: n / total for ch, n in row.items()}


class ContextModel:
    """``P(first letter of the next character | context)`` from counts."""

    def __init__(
        self,
        uni: dict[str, dict[str, int]] | None = None,
        bi: dict[str, dict[str, int]] | None = None,
        start: dict[str, int] | None = None,
        overall: dict[str, int] | None = None,
        path: Optional[Path] = None,
    ) -> None:
        self.uni = uni or {}
        self.bi = bi or {}
        self.start = start or {}
        self.overall = overall or {}
        self.path = path
        self.min_count = MIN_CONTEXT_COUNT
        self.smooth = SMOOTH
        self._global: Optional[dict[str, float]] = None
        self._start_total = sum(self.start.values())

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "ContextModel":
        path = Path(path)
        if not path.exists():
            return cls(path=path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(
            uni=payload.get("uni", {}),
            bi=payload.get("bi", {}),
            start=payload.get("start", {}),
            overall=payload.get("global", {}),
            path=path,
        )

    def save(self, path: Path = DEFAULT_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "global": self.overall,
            "start": self.start,
            "uni": self.uni,
            "bi": self.bi,
        }
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        return path

    @property
    def ready(self) -> bool:
        return bool(self.uni or self.bi or self.start or self.overall)

    def __len__(self) -> int:
        return len(self.uni) + len(self.bi)

    # ------------------------------------------------------------------
    # query
    # ------------------------------------------------------------------

    def global_probs(self) -> dict[str, float]:
        if self._global is None:
            total = sum(self.overall.values())
            self._global = _probabilities(self.overall, total) if total > 0 else {}
        return self._global

    def _row(self, before: str) -> tuple[Optional[dict[str, int]], int]:
        """Best available context row and how many times it was seen.

        ``before`` is the text left of the caret.  A sentence boundary means
        the previous characters say nothing about the next one, so it switches
        to the sentence-opening distribution.
        """
        # Only the tail matters, so a long host field (Android passes the whole
        # text) does not cost more than a short one.
        text = before[-8:].rstrip() if before else ""
        if not text or text[-1] in SENTENCE_END:
            if self.start:
                return self.start, self._start_total
            return None, 0
        tail = [ch for ch in text if is_cjk(ch)][-2:]
        if not tail:
            return None, 0
        if len(tail) == 2:
            row = self.bi.get("".join(tail))
            if row and sum(row.values()) >= self.min_count:
                return row, sum(row.values())
        row = self.uni.get(tail[-1])
        if row:
            return row, sum(row.values())
        return None, 0

    def distribution(self, before: str) -> Optional[dict[str, float]]:
        """Full letter distribution for the given context, or ``None``.

        The result is smoothed toward the corpus-wide prior and *replaces* the
        dictionary-derived base when the corpus knows the context: mixing the
        two would keep the weaker prior's ordering.
        """
        row, count = self._row(before)
        prior = self.global_probs()
        if not row or count <= 0:
            return prior or None
        if count < self.min_count:
            return prior or None
        empirical = _probabilities(row, count)
        if not prior:
            return empirical
        keys = set(empirical) | set(prior)
        out = {
            ch: (1.0 - self.smooth) * empirical.get(ch, 0.0)
            + self.smooth * prior.get(ch, 0.0)
            for ch in keys
        }
        total = sum(out.values())
        return {ch: p / total for ch, p in out.items()}

    def prob(self, before: str, letter: str) -> float:
        distribution = self.distribution(before)
        if not distribution:
            return 0.0
        return distribution.get(letter, 0.0)


_shared: Optional[ContextModel] = None
_shared_lock = threading.Lock()


def shared(path: Path = DEFAULT_PATH) -> ContextModel:
    """Process-wide cached model; disabled with ``BORCIM_CONTEXT=0``."""
    global _shared
    if os.environ.get("BORCIM_CONTEXT", "1") in {"0", "false", "off"}:
        return ContextModel()
    override = os.environ.get("BORCIM_CONTEXT_MODEL")
    if override:
        path = Path(override)
    with _shared_lock:
        if _shared is None:
            _shared = ContextModel.load(path)
        return _shared
