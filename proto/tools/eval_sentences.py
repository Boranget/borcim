"""Measure how expensive it is to type real sentences with five keys.

The simulated user knows what they want to type and can read the grid:

* if a completion or RIME association bubble continues the target it is
  accepted;
* otherwise the next character is typed by pinyin: navigate to each letter,
  Enter, then choose the candidate that matches the character.

Both variants use arrow keys + Enter only.  ``--baseline`` disables the phrase
completion store so the two costs can be compared.  ``--llm`` adds the local
Qwen2.5-0.5B continuation source (slower, and only when it happens to guess
the target).
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from engine import InputEngine  # noqa: E402
from layout import neighbour  # noqa: E402
from phrases import CompletionStore, Suggestion  # noqa: E402
from pinyin_model import PinyinLetterModel  # noqa: E402
from rime_bridge import RimeBridge  # noqa: E402
from setup_user_proto import setup_user_proto  # noqa: E402

DIRECTIONS = ("up", "down", "left", "right")

SENTENCES = [
    "我想看电影",
    "帮我打开哔哩哔哩",
    "今天天气怎么样",
    "你吃饭了吗",
    "我明天下午去公园散步",
    "这个电影不错",
]


class CombinedStore:
    """Phrase/history first, then one model guess for the uncovered contexts."""

    def __init__(self, phrases: CompletionStore, ai) -> None:
        self.phrases = phrases
        self.ai = ai

    def suggest(
        self, before: str, after: str = "", limit: int = 3
    ) -> list[Suggestion]:
        base = self.phrases.suggest(before, after, limit)
        seen = {s.text for s in base}
        for suggestion in self.ai.suggest(before, after, limit):
            if len(base) >= limit:
                break
            if suggestion.text not in seen:
                base.append(suggestion)
                seen.add(suggestion.text)
        return base

    def record(self, text: str) -> None:
        self.phrases.record(text)


def path_to(engine: InputEngine, target: int) -> list[str]:
    start = engine.focus
    if start == target:
        return []
    seen: dict[int, tuple[int, str] | None] = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for direction in DIRECTIONS:
            nxt = neighbour(cell, direction)
            if nxt in seen:
                continue
            seen[nxt] = (cell, direction)
            if nxt == target:
                out: list[str] = []
                node = nxt
                while seen[node] is not None:
                    node, step = seen[node]  # type: ignore[misc]
                    out.append(step)
                return list(reversed(out))
            queue.append(nxt)
    raise RuntimeError(f"no path {start} -> {target}")


def find(engine: InputEngine, action_id: str) -> int | None:
    for i, action in enumerate(engine.cells):
        if action.id == action_id:
            return i
    return None


class Driver:
    def __init__(self, engine: InputEngine) -> None:
        self.engine = engine
        self.arrows = 0
        self.keys = 0
        self.letter_arrows = 0
        self.candidate_arrows = 0
        self.completion_arrows = 0
        self.ai_arrows = 0
        self.ai_chars = 0

    def press(self, key: str) -> None:
        self.keys += 1
        if key in DIRECTIONS:
            self.arrows += 1
        self.engine.key(key)

    def go(self, action_id: str) -> bool:
        cell = find(self.engine, action_id)
        if cell is None:
            return False
        for direction in path_to(self.engine, cell):
            self.press(direction)
        self.press("enter")
        return True

    def go_tracked(self, action_id: str, bucket: str) -> bool:
        before = self.arrows
        if not self.go(action_id):
            return False
        spent = self.arrows - before
        if bucket == "letter":
            self.letter_arrows += spent
        elif bucket == "candidate":
            self.candidate_arrows += spent
        else:
            self.completion_arrows += spent
        return True


def chinese_char(text: str) -> bool:
    return "\u4e00" <= text <= "\u9fff"


def pinyin_of(char: str) -> str:
    from pypinyin import Style, lazy_pinyin

    return lazy_pinyin(char, style=Style.NORMAL)[0]


def select_candidate(driver: Driver, text: str) -> str | None:
    """Choose the RIME candidate that is exactly ``text`` (or starts with it)."""
    engine = driver.engine
    source = engine.source
    index = next((i for i, c in enumerate(source) if c.text == text), None)
    if index is None:
        index = next((i for i, c in enumerate(source) if c.text.startswith(text)), None)
    if index is None:
        return None

    while find(engine, f"cand:{index}") is None:
        if engine.fullpage:
            if not driver.go_tracked("fn:page_next", "candidate"):
                return None
            if find(engine, f"cand:{index}") is None:
                return None
            break
        if engine.reveal >= 22 and len(source) > 22:
            if not driver.go_tracked("fn:fullpage", "candidate"):
                return None
        else:
            if not driver.go_tracked("fn:expand", "candidate"):
                return None
        source = engine.source

    if not driver.go_tracked(f"cand:{index}", "candidate"):
        return None
    return text


def accept_suggestion(driver: Driver, target: str) -> tuple[str, str, str] | None:
    """Accept a completion or RIME association that continues the target."""
    engine = driver.engine
    remaining = target[len(engine.committed) :] if target.startswith(engine.committed) else ""
    if not remaining:
        return None
    options = [
        a
        for a in engine.cells
        if a.kind in ("completion", "association") and remaining.startswith(a.value)
    ]
    if not options:
        return None
    best = max(options, key=lambda a: (len(a.value), a.kind == "completion"))
    source = best.hint if best.kind == "completion" else "联想"
    arrows_before = driver.arrows
    if not driver.go_tracked(best.id, "completion"):
        return None
    if source == "AI":
        driver.ai_arrows += driver.arrows - arrows_before
        driver.ai_chars += len(best.value)
    return best.kind, best.value, source


def type_sentence(
    engine: InputEngine, target: str, verbose: bool = False
) -> tuple[bool, Driver, list[str]]:
    driver = Driver(engine)
    notes: list[str] = []
    for char in target:
        if not target.startswith(engine.committed):
            notes.append(f"diverged at {engine.committed!r}")
            break
        remaining = target[len(engine.committed) :]
        if not remaining:
            break

        if progress := accept_suggestion(driver, target):
            kind, text, source = progress
            notes.append(f"{source} +{text}")
            if verbose:
                print(f"    {kind} +{text!r} ({source}) -> {engine.committed!r}")
            continue

        if not chinese_char(char):
            notes.append(f"cannot type {char!r}")
            break

        syllable = pinyin_of(char)
        for letter in syllable:
            if not driver.go_tracked(f"letter:{letter}", "letter"):
                notes.append(f"letter {letter} missing")
                return False, driver, notes
        if verbose:
            print(
                f"    {char} <- {syllable}; preedit={engine.preedit!r} "
                f"cands={[c.text for c in engine.source[:5]]}"
            )
        chosen = select_candidate(driver, char)
        if chosen is None:
            notes.append(f"no candidate for {char} ({syllable})")
            return False, driver, notes
        if not engine.committed.endswith(char):
            notes.append(f"committed {engine.committed[-3:]!r} not {char!r}")
            return False, driver, notes

    return engine.committed == target, driver, notes


def run(store, sentences: list[str], verbose: bool) -> None:
    setup_user_proto()
    model = PinyinLetterModel.from_dict()
    bridge = RimeBridge()
    header = f"{'target':24s} {'ok':2s} {'keys':>4s} {'arrows':>6s} {'letters':>7s} {'cands':>5s} {'sugg':>5s} {'ai':>4s}  text"
    print(header)
    print("-" * len(header))
    totals = {"keys": 0, "arrows": 0, "letters": 0, "cands": 0, "sugg": 0, "ai": 0}
    passed = 0
    try:
        for sentence in sentences:
            sid = bridge.create_session()
            try:
                engine = InputEngine(bridge, sid, model, store=store)
                ok, driver, notes = type_sentence(engine, sentence, verbose=verbose)
                print(
                    f"{sentence:24s} {'Y' if ok else 'N':2s} {driver.keys:4d} "
                    f"{driver.arrows:6d} {driver.letter_arrows:7d} "
                    f"{driver.candidate_arrows:5d} {driver.completion_arrows:5d} "
                    f"{driver.ai_chars:4d}  {engine.committed!r}"
                )
                if notes:
                    print(f"    notes: {'; '.join(notes)}")
                passed += ok
                totals["keys"] += driver.keys
                totals["arrows"] += driver.arrows
                totals["letters"] += driver.letter_arrows
                totals["cands"] += driver.candidate_arrows
                totals["sugg"] += driver.completion_arrows
                totals["ai"] += driver.ai_chars
            finally:
                bridge.destroy_session(sid)
    finally:
        bridge.finalize()
    print("-" * len(header))
    print(
        f"{'TOTAL':24s} {passed:2d} {totals['keys']:4d} {totals['arrows']:6d} "
        f"{totals['letters']:7d} {totals['cands']:5d} {totals['sugg']:5d} "
        f"{totals['ai']:4d}  / {len(sentences)} sentences"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sentences", nargs="*", default=SENTENCES)
    parser.add_argument("--baseline", action="store_true", help="no phrase completion")
    parser.add_argument("--llm", action="store_true", help="add the local Qwen model")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    store = None if args.baseline else CompletionStore(
        history_path=None, load_history=False
    )
    mode = "baseline (RIME only)" if args.baseline else "phrase completion"
    if args.llm and store is not None:
        from llm import QwenCompleter

        store = CombinedStore(store, QwenCompleter(samples=2, max_new=8))
        mode += " + Qwen2.5-0.5B (2 samples)"
    print("mode:", mode)
    run(store, args.sentences or SENTENCES, args.verbose)


if __name__ == "__main__":
    main()
