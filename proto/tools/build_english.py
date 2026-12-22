"""Build ``proto/data/english.json.gz``: TV-aware English word scores + bigrams.

Word frequencies come from ``wordfreq``'s top English words, with a hand-tuned
TV/remote bonus so terms such as ``wifi`` / ``hdmi`` / ``app`` stay at the top
of their prefix candidates.  Next-word bigrams are counted from the curated
TV / everyday phrase corpus (``corpus/english_phrases.txt``).  All corpus words
are guaranteed to be in the lexicon.

Run:

    python proto/tools/build_english.py
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "proto" / "data" / "english.json.gz"
CORPUS = Path(__file__).resolve().parent / "corpus" / "english_phrases.txt"

TOP_N = 30000
MAX_WORD_LEN = 20
MAX_BIGRAMS_PER_WORD = 16
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")

# Additive bonus on the Zipf score (0-8) for TV / remote / device words.
TV_BONUS = {
    "wifi": 3.4,
    "hdmi": 3.6,
    "app": 2.8,
    "apps": 2.6,
    "tv": 2.0,
    "tvbox": 3.4,
    "youtube": 2.8,
    "netflix": 2.8,
    "bilibili": 3.2,
    "iqiyi": 3.2,
    "youku": 3.0,
    "spotify": 2.4,
    "bluetooth": 2.8,
    "android": 2.0,
    "google": 1.8,
    "iphone": 2.4,
    "ipad": 2.4,
    "usb": 3.0,
    "hdr": 3.0,
    "uhd": 3.0,
    "dolby": 2.8,
    "subtitle": 2.6,
    "subtitles": 2.6,
    "episode": 2.0,
    "episodes": 2.0,
    "playlist": 2.0,
    "streaming": 1.8,
    "remote": 2.0,
    "volume": 1.5,
    "channel": 1.5,
    "source": 1.2,
    "input": 1.2,
    "settings": 1.4,
    "cast": 1.8,
    "mirror": 1.6,
    "router": 2.0,
    "password": 1.5,
    "browser": 1.5,
    "camera": 1.2,
    "ok": 1.0,
    "mute": 1.8,
    "unmute": 1.8,
    "reboot": 1.5,
    "firmware": 2.2,
    "airplay": 2.0,
    "chromecast": 2.6,
    "roku": 2.2,
    "wechat": 2.6,
    "tiktok": 2.0,
    "whatsapp": 2.0,
    "nba": 2.6,
    "nfl": 2.4,
    "fifa": 2.4,
    "bbc": 2.6,
    "cnn": 2.6,
    "espn": 2.6,
    "hbo": 2.6,
    "disney": 2.0,
    "pixar": 2.2,
    "marvel": 2.0,
    "pdf": 2.4,
    "jpg": 2.4,
    "png": 2.4,
    "mp": 1.5,
    "hello": 1.3,
}


def load_words() -> dict[str, float]:
    from wordfreq import top_n_list, zipf_frequency

    words: dict[str, float] = {}
    for word in top_n_list("en", TOP_N):
        if not re.fullmatch(r"[a-z][a-z']*", word):
            continue
        if len(word) > MAX_WORD_LEN:
            continue
        score = zipf_frequency(word, "en")
        if score > 0:
            words[word] = score

    for word, bonus in TV_BONUS.items():
        base = words.get(word, zipf_frequency(word, "en"))
        words[word] = max(base, 2.5) + bonus

    # Every word used by the bigram corpus stays selectable.
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for token in WORD_RE.findall(line):
            if token not in words:
                words[token] = max(zipf_frequency(token, "en"), 2.5)
    return words


def load_bigrams() -> dict[str, list[list]]:
    counts: Counter[tuple[str, str]] = Counter()
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = WORD_RE.findall(line)
        for a, b in zip(tokens, tokens[1:]):
            counts[(a, b)] += 1

    grouped: dict[str, list[tuple[str, int]]] = {}
    for (a, b), count in counts.items():
        grouped.setdefault(a, []).append((b, count))
    out: dict[str, list[list]] = {}
    for prev, items in sorted(grouped.items()):
        items.sort(key=lambda item: (-item[1], item[0]))
        out[prev] = [[word, count] for word, count in items[:MAX_BIGRAMS_PER_WORD]]
    return out


def main() -> None:
    words = load_words()
    bigrams = load_bigrams()
    payload = {
        "version": 1,
        "words": {word: round(score, 3) for word, score in sorted(words.items())},
        "bigrams": bigrams,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    print(
        f"{OUT}: {len(words)} words, {len(bigrams)} bigram contexts, "
        f"{OUT.stat().st_size / 1024:.0f} KiB"
    )


if __name__ == "__main__":
    main()
