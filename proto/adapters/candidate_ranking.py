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
import math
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


# A word's context score is log P(word | context) plus a light wordfreq prior.
# The prior breaks ties between context-neutral candidates and keeps known
# words ahead of OOV compounds; the context term carries most of the signal.
MULTI_PRIOR_WEIGHT = 0.5
UNSEEN_CONTEXT_SCORE = -60.0
LN10 = math.log(10.0)
# RIME's own top two single-character candidates carry a small anchor so a
# shallow context model cannot push them far down on weak evidence.
BASE_TOP_POSITIONS = 2
BASE_TOP_BONUS = 0.5


def _prior_log(text: str) -> float:
    """Translate the quantized wordfreq Zipf score into a log-scale value."""
    return candidate_score(text) / 100.0 * LN10


def _ordered_groups(
    indices: list[int],
    candidates: Sequence[Candidate],
    *,
    context=None,
    before: str = "",
) -> list[int]:
    groups: dict[int, list[int]] = {}
    for i in indices:
        groups.setdefault(len(candidates[i].text), []).append(i)
    use_context = (
        context is not None and context.ready and context.active(before)
    )
    order: list[int] = []
    for length, group in groups.items():
        if length > 1:
            if use_context:
                scored: list[tuple[float, int]] = []
                for i in group:
                    text = candidates[i].text
                    log_ctx = context.log_probability(text, before)
                    prior = _prior_log(text)
                    if log_ctx is None or math.isinf(log_ctx):
                        score = prior
                    else:
                        score = log_ctx + MULTI_PRIOR_WEIGHT * prior
                    scored.append((-score, i))
                scored.sort()
                group = [i for _, i in scored]
            else:
                group.sort(key=lambda i: (-candidate_score(candidates[i].text), i))
        elif length == 1 and use_context:
            scored = []
            for position, i in enumerate(group):
                text = candidates[i].text
                log_ctx = context.log_probability(text, before)
                if log_ctx is None or math.isinf(log_ctx):
                    score = UNSEEN_CONTEXT_SCORE
                else:
                    score = log_ctx
                score += context.lexical_boost(text, before)
                score += context.numeric_boost(text, before)
                if position < BASE_TOP_POSITIONS:
                    score += BASE_TOP_BONUS
                scored.append((-score, i))
            scored.sort()
            group = [i for _, i in scored]
        order.extend(group)
    return order


def rank_candidates(
    candidates: Sequence[Candidate],
    *,
    context=None,
    before: str = "",
) -> tuple[tuple[Candidate, ...], tuple[int, ...]]:
    """Return the displayed order and the original-index permutation.

    ``permutation[i]`` is the index in ``candidates`` of the candidate now at
    position ``i``.  Bands keep common candidates ahead of less common ones and
    variants; inside a band, RIME's grouping by text length is preserved.
    Without context, multi-character words are ordered by prior score and
    single characters keep their relative RIME order.  With a ``CandidateContext``,
    next-character likelihood reranks each length group using the text before
    the caret, augmented for single characters by local word transitions, a
    numeric/date continuation prior and a small anchor for RIME's top two
    candidates; variants still keep their relative RIME order at the end.
    """
    bands: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for i, candidate in enumerate(candidates):
        bands[candidate_band(candidate.text)].append(i)
    order = _ordered_groups(
        bands[0], candidates, context=context, before=before
    )
    order += _ordered_groups(
        bands[1], candidates, context=context, before=before
    )
    order += bands[2]
    return tuple(candidates[i] for i in order), tuple(order)
