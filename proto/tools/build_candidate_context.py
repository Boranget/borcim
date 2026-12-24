"""Build the compact character-context table used for candidate reranking.

    python -X utf8 proto/tools/build_candidate_context.py .cache/lccc_base_train.jsonl.gz --limit 2000000

The output ``proto/data/candidate_context.json.gz`` contains:

* global character unigram counts;
* sentence-opening character counts;
* for each common previous character, its top-K next characters;
* for the most frequent previous character pairs, their top-K next characters.

Only GB2312 characters from ``candidate_prior.json.gz`` are counted.  Rarer
characters keep their static-prior band at the end of a candidate page, so
excluding them keeps the asset compact without hurting reachable candidates.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTO))

from adapters.candidate_context import (  # noqa: E402
    DEFAULT_PATH,
    SENTENCE_END,
    CandidateContext,
    is_cjk,
)
from adapters.candidate_ranking import common_chars  # noqa: E402
from build_context_model import head, read_corpus  # noqa: E402

UNI_TOP = 24
BI_TOP = 8
# Pairs below this count are too sparse for a trigram row to mean much.
MIN_PAIR = 12
# Cap on trigram rows kept; the most frequent pairs carry the useful signal.
TRI_ROWS = 30_000


def _scan(
    lines,
    common: set[str],
    *,
    on_start,
    on_bigram,
    on_trigram=None,
    tri_keys: set[str] | None = None,
) -> tuple[int, int]:
    """Walk CJK characters without splitting words into separate records."""
    chars = 0
    records = 0
    for text in lines:
        records += 1
        prev2: str | None = None
        prev1: str | None = None
        sentence_started = False
        for ch in text:
            if ch in SENTENCE_END:
                prev1 = prev2 = None
                sentence_started = False
                continue
            if not is_cjk(ch):
                continue
            if ch in common:
                chars += 1
                if not sentence_started:
                    on_start(ch)
                if prev1 is not None:
                    on_bigram(prev1, ch)
                if on_trigram is not None and tri_keys is not None:
                    if prev2 is not None:
                        key = prev2 + prev1
                        if key in tri_keys:
                            on_trigram(key, ch)
                sentence_started = True
            prev2 = prev1
            prev1 = ch
    return records, chars


def build(
    corpus: Path,
    *,
    limit: int | None = None,
    column: str | None = None,
    uni_top: int = UNI_TOP,
    bi_top: int = BI_TOP,
    min_pair: int = MIN_PAIR,
    tri_rows: int = TRI_ROWS,
) -> CandidateContext:
    common = set(common_chars())

    unigram: Counter[str] = Counter()
    start: Counter[str] = Counter()
    raw_uni: dict[str, Counter[str]] = {}

    def on_start(ch: str) -> None:
        start[ch] += 1
        unigram[ch] += 1

    # Unigram must count every occurrence, not only sentence openings.
    def on_bigram(prev: str, ch: str) -> None:
        unigram[ch] += 1
        if prev in common:
            raw_uni.setdefault(prev, Counter())[ch] += 1

    source = head(read_corpus(corpus, column), limit)
    records, chars = _scan(
        source,
        common,
        on_start=on_start,
        on_bigram=on_bigram,
    )
    print(f"pass 1: {records:,} records, {chars:,} common characters, {len(raw_uni):,} contexts")

    uni_total = {prev: sum(row.values()) for prev, row in raw_uni.items()}
    uni = {
        prev: dict(row.most_common(uni_top))
        for prev, row in raw_uni.items()
    }

    pairs: list[tuple[int, str]] = []
    for prev, row in raw_uni.items():
        for nxt, count in row.items():
            if count >= min_pair:
                pairs.append((count, prev + nxt))
    pairs.sort(reverse=True)
    tri_keys = {key for _, key in pairs[:tri_rows]}
    raw_bi: dict[str, Counter[str]] = {}

    def on_trigram(key: str, ch: str) -> None:
        raw_bi.setdefault(key, Counter())[ch] += 1

    if tri_keys:
        source = head(read_corpus(corpus, column), limit)
        records2, _ = _scan(
            source,
            common,
            on_start=lambda _ch: None,
            on_bigram=lambda _prev, _ch: None,
            on_trigram=on_trigram,
            tri_keys=tri_keys,
        )
        print(f"pass 2: {records2:,} records, {len(raw_bi):,} trigram rows")
    else:
        print("pass 2: no frequent pairs, skipping trigram table")

    bi_total = {key: sum(row.values()) for key, row in raw_bi.items()}
    bi = {key: dict(row.most_common(bi_top)) for key, row in raw_bi.items()}
    return CandidateContext(
        unigram=dict(unigram),
        start=dict(start),
        uni=uni,
        bi=bi,
        uni_total=uni_total,
        bi_total=bi_total,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--column", default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--uni-top", type=int, default=UNI_TOP)
    parser.add_argument("--bi-top", type=int, default=BI_TOP)
    parser.add_argument("--min-pair", type=int, default=MIN_PAIR)
    parser.add_argument("--tri-rows", type=int, default=TRI_ROWS)
    args = parser.parse_args()

    model = build(
        args.corpus,
        limit=args.limit,
        column=args.column,
        uni_top=args.uni_top,
        bi_top=args.bi_top,
        min_pair=args.min_pair,
        tri_rows=args.tri_rows,
    )
    path = model.save(args.out)
    size = path.stat().st_size
    print(
        f"wrote {len(model.unigram):,} unigrams, {len(model.uni):,} uni rows, "
        f"{len(model.bi):,} trigram rows -> {path} ({size / 1024:.0f} KiB)"
    )


if __name__ == "__main__":
    main()
