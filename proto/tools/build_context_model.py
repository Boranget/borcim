"""Build the first-letter context model from a Chinese text corpus.

    python proto/tools/build_context_model.py .cache/lccc_base_train.jsonl.gz
    python proto/tools/build_context_model.py .cache/zh_wiki_sentences.parquet
    python proto/tools/build_context_model.py corpus.txt --limit 500000

The output is ``proto/data/context_model.json.gz``:

* ``global``: P(pinyin initial of a character), over every character;
* ``start``: P(initial of the first character of a sentence);
* ``uni``: P(initial | previous character), top 8 followers per character.

``global`` is a much better base prior than the dictionary's syllable counts:
我/为/我 们 are among the most typed characters, but only a small share of
*dictionary entries* start with w.  ``start`` covers the empty caret, where the
previous characters say nothing.

Every sentence in the corpus is split on 。！？!?… and only CJK characters are
counted, so spaces, punctuation and emoji do not affect the model.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from context_model import DEFAULT_PATH, MIN_CONTEXT_COUNT, SENTENCE_END, is_cjk  # noqa: E402
from pinyin_model import PinyinLetterModel  # noqa: E402

# How many followers to keep per preceding character.  The tail is almost
# always noise, and the file stays small enough to commit.
TOP_K = 8


def char_initials():
    """Character -> dominant pinyin initial, from RIME's dictionary."""
    table = dict(PinyinLetterModel.from_dict().initials)

    try:
        from pypinyin import Style, lazy_pinyin
    except Exception:
        lazy_pinyin = None

    cache: dict[str, str] = {}

    def get(ch: str) -> str:
        if ch in table:
            return table[ch]
        if ch in cache:
            return cache[ch]
        initial = ""
        if lazy_pinyin is not None:
            try:
                out = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
                if out and out[0] and out[0][0].isalpha():
                    initial = out[0][0].lower()
            except Exception:
                initial = ""
        cache[ch] = initial
        return initial

    return get


def _strings(value):
    """Yield plain text strings out of one corpus record."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key in ("text", "sentence", "content", "utterance", "raw"):
            if key in value:
                yield from _strings(value[key])
                return


def lines_from_parquet(path: Path, column: str | None = None):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = pf.schema.names
    idx = 0
    if column:
        idx = names.index(column)
    else:
        for candidate in ("text", "sentence", "content", "raw"):
            if candidate in names:
                idx = names.index(candidate)
                break
    print(f"columns: {names}; using {names[idx]!r}")
    for batch in pf.iter_batches(batch_size=20_000):
        for value in batch.column(idx).to_pylist():
            yield from _strings(value)


def lines_from_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    parse_errors = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            yield from _strings(value)
    if parse_errors:
        print(f"  skipped {parse_errors:,} malformed lines")


def lines_from_text(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            yield line


def read_corpus(path: Path, column: str | None):
    if path.suffix == ".parquet":
        return lines_from_parquet(path, column)
    if path.suffixes[-2:] in ([".jsonl", ".gz"], [".json", ".gz"]) or path.suffix in {
        ".jsonl",
        ".json",
    }:
        return lines_from_jsonl(path)
    return lines_from_text(path)


def head(source, limit: int | None):
    if not limit:
        yield from source
        return
    for i, line in enumerate(source):
        if i >= limit:
            return
        yield line


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--column", default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--min-count", type=int, default=MIN_CONTEXT_COUNT)
    parser.add_argument(
        "--limit", type=int, default=None, help="only read the first N lines (quick builds)"
    )
    args = parser.parse_args()

    get_initial = char_initials()
    overall: Counter[str] = Counter()
    start: Counter[str] = Counter()
    uni: dict[str, Counter[str]] = {}
    records = 0
    sentences = 0
    pairs = 0

    for text in head(read_corpus(args.corpus, args.column), args.limit):
        records += 1

        # A record can hold several sentences; walk each one on its own so a
        # sentence boundary is not treated as a character context.
        piece: list[str] = []
        for ch in text + "。":
            if ch in SENTENCE_END:
                if len(piece) >= 1:
                    sentences += 1
                    first = get_initial(piece[0])
                    if first:
                        start[first] += 1
                    for prev, nxt in zip(piece, piece[1:]):
                        initial = get_initial(nxt)
                        if not initial:
                            continue
                        row = uni.get(prev)
                        if row is None:
                            row = uni[prev] = Counter()
                        row[initial] += 1
                        pairs += 1
                piece = []
            elif is_cjk(ch):
                piece.append(ch)

        for ch in text:
            if not is_cjk(ch):
                continue
            initial = get_initial(ch)
            if initial:
                overall[initial] += 1

        if records % 200_000 == 0:
            print(
                f"  {records:,} records, {sentences:,} sentences, "
                f"{len(uni):,} contexts, {pairs:,} pairs"
            )

    print(
        f"read {records:,} records, {sentences:,} sentences, "
        f"{pairs:,} char pairs, {len(uni):,} contexts"
    )

    pruned: dict[str, dict[str, int]] = {}
    for context, counter in uni.items():
        total = sum(counter.values())
        if total < args.min_count:
            continue
        pruned[context] = dict(counter.most_common(TOP_K))

    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "global": dict(overall),
        "start": dict(start),
        "uni": pruned,
        "bi": {},
    }
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))

    size = path.stat().st_size
    print(f"kept {len(pruned):,} contexts -> {path} ({size / 1024:.0f} KiB)")
    total = sum(overall.values())
    top = overall.most_common(5)
    print("  global: " + "  ".join(f"{k}={v / total:.0%}" for k, v in top))
    total = sum(start.values())
    top = start.most_common(5)
    print("  start:  " + "  ".join(f"{k}={v / total:.0%}" for k, v in top))
    for ch in "我天公散明":
        row = pruned.get(ch)
        if row:
            total = sum(row.values())
            top = sorted(row.items(), key=lambda kv: -kv[1])[:5]
            print(f"  {ch}: " + "  ".join(f"{k}={v / total:.0%}" for k, v in top))


if __name__ == "__main__":
    main()
