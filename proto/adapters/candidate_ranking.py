"""Apply a language-data prior to Chinese composition candidates.

RIME returns its own page order, which is shaped by dictionary order, preset
weights and (on a shared user dir) whatever the learner has seen before.  That
order can put variant characters such as ``妳``, ``暱`` or ``伱`` next to
everyday ones, and can put a rare word ahead of ``你好``.

This adapter reorders only the display page in three bands:

* everyday candidates (GB2312 level-1 characters, and known common words) are
  ranked ahead of less common ones; multi-character words are ordered by the
  compact wordfreq prior inside RIME's word-length groups, while single
  characters keep RIME's preset-vocabulary order;
* single GB2312 level-2 characters and unknown words containing them are less
  common, so they follow the everyday band;
* candidates containing a Hanzi outside GB2312 (variants such as ``妳``,
  ``暱`` or ``伱``) come last.

The ranking is stable and never filters: every RIME candidate stays present and
the returned permutation translates display indices back to RIME's indices, so
selection, paging and the top-candidate commit all keep working.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from core import Candidate

DATA = Path(__file__).resolve().parents[1] / "data" / "candidate_prior.json.gz"

# A word absent from the prior is still ranked by its rarest character, but
# below known everyday words.  2.0 Zipf points is roughly a 100x frequency gap.
UNKNOWN_WORD_PENALTY = 200


@lru_cache(maxsize=1)
def _prior() -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    with gzip.open(DATA, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    chars: dict[str, int] = {}
    levels: dict[str, int] = {}
    for ch, score, level in data["chars"]:
        chars[ch] = int(score)
        levels[ch] = int(level)
    words = {word: int(score) for word, score in data["words"]}
    return chars, levels, words


def common_chars() -> frozenset[str]:
    return frozenset(_prior()[0])


def _is_han(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
    )


def is_rare_candidate(text: str) -> bool:
    """Whether a candidate contains a Hanzi outside GB2312 (a variant)."""
    chars = _prior()[0]
    return any(_is_han(ch) and ch not in chars for ch in text)


def candidate_score(text: str) -> int:
    """Prior score for a common candidate; 0 if it has no language data."""
    chars, _, words = _prior()
    if text in words:
        return words[text]
    han = [ch for ch in text if _is_han(ch)]
    if not han:
        return 0
    if len(han) == 1 and len(text) == 1:
        return chars.get(han[0], 0)
    # Unknown multi-character word: use its least frequent character as the
    # weak signal, minus the fact that the word itself is not in the prior.
    return max(0, min(chars.get(ch, 0) for ch in han) - UNKNOWN_WORD_PENALTY)


def candidate_band(text: str) -> int:
    """0 = everyday, 1 = less common GB2312 level-2, 2 = variant/rare."""
    chars, levels, words = _prior()
    han = [ch for ch in text if _is_han(ch)]
    if any(ch not in chars for ch in han):
        return 2
    if len(han) == 1 and len(text) == 1:
        return 0 if levels.get(han[0]) == 1 else 1
    if han and text in words:
        return 0
    if any(levels.get(ch) == 2 for ch in han):
        return 1
    return 0


def _ordered_groups(indices: list[int], candidates: Sequence[Candidate]) -> list[int]:
    groups: dict[int, list[int]] = {}
    for i in indices:
        groups.setdefault(len(candidates[i].text), []).append(i)
    order: list[int] = []
    for length, group in groups.items():
        if length > 1:
            group.sort(key=lambda i: (-candidate_score(candidates[i].text), i))
        order.extend(group)
    return order


def rank_candidates(
    candidates: Sequence[Candidate],
) -> tuple[tuple[Candidate, ...], tuple[int, ...]]:
    """Return the displayed order and the original-index permutation.

    ``permutation[i]`` is the index in ``candidates`` of the candidate now at
    position ``i``.  Bands keep common candidates ahead of less common ones and
    variants; inside a band, RIME's grouping by text length is preserved,
    multi-character words are ordered by prior score, and single characters
    keep their relative RIME order.  Variants keep their relative RIME order at
    the end.
    """
    bands: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for i, candidate in enumerate(candidates):
        bands[candidate_band(candidate.text)].append(i)
    order = _ordered_groups(bands[0], candidates)
    order += _ordered_groups(bands[1], candidates)
    order += bands[2]
    return tuple(candidates[i] for i in order), tuple(order)
