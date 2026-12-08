"""Measure how often the local model guesses the continuation of a sentence.

For every prefix of a sentence, ask the phrase store and the Qwen model for
completions.  A model suggestion is a hit when it is a prefix of the text that
the user still has to type.  This is the value of the async source: when it
hits, one bubble replaces a whole word; when it misses, the bubble is just an
extra option that does not take the ring away from letters.

    python proto/tools/eval_llm.py
    python proto/tools/eval_llm.py --samples 2 "我明天下午去公园散步"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from adapters.phrase_store import CompletionStore  # noqa: E402
from adapters.qwen import QwenCompleter  # noqa: E402

SENTENCES = [
    "我明天下午去公园散步",
    "周末带孩子去动物园",
    "帮我订一张电影票",
    "今天好热啊",
    "我想看电影",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sentences", nargs="*", default=SENTENCES)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    store = CompletionStore(history_path=None, load_history=False)
    model = QwenCompleter(samples=args.samples, max_new=args.max_new)
    total = covered = hits = saved = 0
    latencies: list[float] = []
    try:
        for sentence in args.sentences or SENTENCES:
            contexts = [
                (sentence[:k], sentence[k:]) for k in range(2, len(sentence) - 1)
            ]
            rows = []
            for before, remaining in contexts:
                total += 1
                phrase = store.suggest(before)
                if len(phrase) >= 3:
                    covered += 1
                    rows.append((before, "phrase-full", [], 0.0))
                    continue
                started = time.perf_counter()
                suggestions = model.suggest(before)
                elapsed = time.perf_counter() - started
                latencies.append(elapsed)
                hit = next(
                    (
                        s.text
                        for s in suggestions
                        if remaining.startswith(s.text)
                    ),
                    "",
                )
                if hit:
                    hits += 1
                    saved += len(hit)
                rows.append((before, hit or "-", [s.text for s in suggestions], elapsed))
            print(
                f"{sentence}: {len(contexts)} 个停顿, "
                f"补全命中 {sum(1 for r in rows if r[1] not in ('-', 'phrase-full'))}, "
                f"短语已占满 {sum(1 for r in rows if r[1] == 'phrase-full')}"
            )
            if args.verbose:
                for before, hit, texts, elapsed in rows:
                    print(
                        f"  {before!r}: hit={hit!r} {texts} "
                        f"{elapsed * 1000:.0f}ms"
                    )
    finally:
        pass
    if latencies:
        print(
            f"合计: {total} 个停顿, 模型命中 {hits} ({hits / total:.0%}), "
            f"按命中长度估算省 {saved} 个字, "
            f"平均 {1000 * sum(latencies) / len(latencies):.0f}ms"
        )
    if covered:
        print(f"其中 {covered} 个停顿短语库已经有 3 个建议, 模型不需要再猜")


if __name__ == "__main__":
    main()
