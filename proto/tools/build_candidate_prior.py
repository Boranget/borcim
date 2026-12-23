"""Build the compact candidate prior used by Chinese candidate ranking.

The runtime adapter must not depend on ``wordfreq`` or RIME dictionaries, so
this build-time script extracts the data it needs:

* every GB2312 level-1/level-2 Hanzi, with its level and a quantized wordfreq
  Zipf score;
* the most frequent Chinese words made only of those characters.

RIME's own page order is still the tie-breaker; this file only gives the
adapter a language-data prior for putting everyday characters and words ahead
of rare variants.  Nothing is deleted by the ranking: rare candidates remain
after the common ones.

Usage::

    python -X utf8 proto/tools/build_candidate_prior.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "proto" / "data" / "candidate_prior.json.gz"

MAX_WORDS = 50_000
MAX_WORD_LEN = 8


def gb2312_levels() -> list[tuple[str, int]]:
    """Hanzi in GB2312 level 1 (common), then level 2 (less common)."""
    levels: dict[int, list[str]] = {1: [], 2: []}
    for codepoint in range(0x4E00, 0xA000):
        ch = chr(codepoint)
        try:
            encoded = ch.encode("gb2312")
        except UnicodeEncodeError:
            continue
        if len(encoded) != 2:
            continue
        if 0xB0 <= encoded[0] <= 0xD7:
            levels[1].append(ch)
        elif 0xD8 <= encoded[0] <= 0xF7:
            levels[2].append(ch)
    return [(ch, 1) for ch in levels[1]] + [(ch, 2) for ch in levels[2]]


def _score(freq: float) -> int:
    """Quantized Zipf-like score; larger is more common, 0 means unseen."""
    if freq <= 0.0:
        return 0
    return round((math.log10(freq) + 9.0) * 100)


def build() -> dict:
    import wordfreq  # build-time only

    char_levels = gb2312_levels()
    chars = [ch for ch, _ in char_levels]
    common = set(chars)
    freqs = wordfreq.get_frequency_dict("zh")
    char_rows = [
        [ch, _score(freqs.get(ch, 0.0)), level] for ch, level in char_levels
    ]
    words = [
        (word, freq)
        for word, freq in freqs.items()
        if 2 <= len(word) <= MAX_WORD_LEN
        and all(ch in common for ch in word)
        and freq > 0.0
    ]
    words.sort(key=lambda item: (-item[1], item[0]))
    word_rows = [[word, _score(freq)] for word, freq in words[:MAX_WORDS]]
    return {
        "meta": {
            "format": 1,
            "source": "wordfreq-zh",
            "common_chars": len(char_rows),
            "common_words": len(word_rows),
        },
        "chars": char_rows,
        "words": word_rows,
    }


def emit(path: Path = OUT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build()
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    path = emit(args.out)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    meta = data["meta"]
    print(
        f"{path}: {meta['common_chars']} chars, "
        f"{meta['common_words']} words ({path.stat().st_size / 1024:.0f} KiB)"
    )


if __name__ == "__main__":
    main()
