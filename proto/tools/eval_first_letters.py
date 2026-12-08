"""Measure the cost of the first letter of every word.

``eval_sentences.py`` reports whole-sentence key counts.  This tool isolates the
single most expensive step inside a sentence: after a commit the preedit is
empty, so the grid can only guess which letter the *next word* starts with.
Everything after that letter is handled by the prefix model (usually 0-1
arrows), so this number is the one the context model has to move.

    python proto/tools/eval_first_letters.py
    python proto/tools/eval_first_letters.py --sentences extra.txt
    set BORCIM_CONTEXT=0 && python proto/tools/eval_first_letters.py

Words are found with jieba when it is installed; otherwise every character
counts as a word start (a stricter, char-wise typist).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "proto"))
sys.path.insert(0, str(TOOLS))

import eval_sentences as E  # noqa: E402
from app.bootstrap import Services  # noqa: E402
from app.session import Session  # noqa: E402
from core import Key  # noqa: E402

DEFAULT_SENTENCES = list(E.SENTENCES) + [
    "这个周末有什么好电影",
    "今天外面下雨记得带伞",
    "我想听一首安静的歌",
    "明天早上八点叫我起床",
]


def word_starts(sentence: str) -> dict[int, str]:
    """Character index -> word, for the positions that open a word."""
    try:
        import jieba
    except ImportError:
        return {i: ch for i, ch in enumerate(sentence)}
    out: dict[int, str] = {}
    pos = 0
    for word in jieba.cut(sentence):
        out[pos] = word
        pos += len(word)
    return out


def type_word(driver: E.Driver, session: Session, word: str) -> bool:
    """Type a whole word's pinyin, then take the word as one candidate."""
    for letter in "".join(E.pinyin_of(ch) for ch in word):
        if not driver.go_tracked(f"letter:{letter}", "letter"):
            return False
    if E.select_candidate(driver, word) is not None:
        return True
    # Some words are not in RIME's dictionary as a unit; fall back to one
    # character at a time so the walk continues.
    session.dispatch(Key("escape"))
    for ch in word:
        for letter in E.pinyin_of(ch):
            if not driver.go_tracked(f"letter:{letter}", "letter"):
                return False
        if E.select_candidate(driver, ch) is None:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sentences",
        type=Path,
        default=None,
        help="text file with one sentence per line (defaults to eval_sentences.py)",
    )
    args = parser.parse_args()

    if args.sentences:
        sentences = [
            line.strip()
            for line in args.sentences.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
    else:
        sentences = DEFAULT_SENTENCES

    services = Services()
    total = arrows = ring = rank_sum = 0
    start_total = start_arrows = start_ring = start_rank = 0
    rows: list[tuple[str, str, str, str, int, int]] = []
    for sentence in sentences:
        starts = word_starts(sentence)
        session, sid = services.open_session()
        try:
            driver = E.Driver(session)
            for i, char in enumerate(sentence):
                if session.text != sentence[:i] or session.facts.composition.preedit:
                    break
                if i not in starts:
                    continue
                first = E.pinyin_of(char)[0]
                probs = session.facts.letters
                order = sorted(probs, key=probs.get, reverse=True)
                rank = order.index(first) + 1 if first in order else 99
                cell = E.find(session, f"letter:{first}")
                distance = len(E.path_to(session, cell)) if cell is not None else 99

                total += 1
                arrows += distance
                rank_sum += rank
                ring += distance <= 1
                if i == 0:
                    start_total += 1
                    start_arrows += distance
                    start_rank += rank
                    start_ring += distance <= 1
                rows.append((sentence, starts[i], char, first, rank, distance))

                if not type_word(driver, session, starts[i]):
                    break
        finally:
            services.close_session(sid)

    print(f"{'sentence':24s} {'word':8s} {'ch':2s} {'':2s} {'rank':>4s} {'arrows':>6s}")
    for sentence, word, char, first, rank, distance in rows:
        print(f"{sentence[:12]:24s} {word:8s} {char} {first:2s} {rank:4d} {distance:6d}")

    enabled = os.environ.get("BORCIM_CONTEXT", "1") not in {"0", "false", "off"}
    print()
    print(f"context model: {'on' if enabled else 'off'}")
    print(f"word starts: {total}")
    print(f"first-letter arrows: {arrows} (avg {arrows / max(1, total):.2f})")
    print(f"mean rank: {rank_sum / max(1, total):.2f}   in ring (<=1 arrow): {ring}")
    if start_total:
        print(
            f"sentence starts: {start_total}  arrows {start_arrows}  "
            f"mean rank {start_rank / start_total:.2f}  ring {start_ring}"
        )
        middle = total - start_total
        if middle:
            print(
                f"inside sentence: {middle}  arrows {arrows - start_arrows}  "
                f"mean rank {(rank_sum - start_rank) / middle:.2f}  "
                f"ring {ring - start_ring}"
            )


if __name__ == "__main__":
    main()
