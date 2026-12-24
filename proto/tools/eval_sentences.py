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
import shutil
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from adapters.candidate_context import CandidateContext  # noqa: E402
from adapters.context_model import ContextModel  # noqa: E402
from adapters.english import EnglishBackend, EnglishLexicon, EnglishScoring  # noqa: E402
from adapters.phrase_store import CompletionStore  # noqa: E402
from adapters.pinyin_model import PinyinLetterModel  # noqa: E402
from adapters.rime import RimeBackend  # noqa: E402
from adapters.rime_bridge import RimeBridge  # noqa: E402
from adapters.scoring import PinyinScoring  # noqa: E402
from adapters.setup_user_proto import isolated_user_proto  # noqa: E402
from adapters.suggestions import NullSuggestions, PhraseSuggestions  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Click, Key, Mode, Suggestion, SuggestionSource  # noqa: E402
from core.actions import ActionKind  # noqa: E402
from core.grid import neighbour  # noqa: E402
from core.state import FullPage  # noqa: E402

DIRECTIONS = ("up", "down", "left", "right")

SENTENCES = [
    "我想看电影",
    "帮我打开哔哩哔哩",
    "今天天气怎么样",
    "你吃饭了吗",
    "我明天下午去公园散步",
    "这个电影不错",
]


class CombinedProvider:
    """Phrase/history first, then one model guess for uncovered contexts."""

    def __init__(self, phrases, ai) -> None:
        self.phrases = phrases
        self.ai = ai

    def suggest(self, before: str, after: str):
        base = list(self.phrases.suggest(before, after))
        seen = {s.text for s in base}
        for item in self.ai.suggest(before, after, 3):
            if len(base) >= 3:
                break
            if item.text in seen:
                continue
            base.append(
                Suggestion(
                    text=item.text,
                    label=item.label,
                    weight=max(0.05, item.p),
                    source=SuggestionSource.AI,
                )
            )
            seen.add(item.text)
        return tuple(base)

    def record(self, sentence: str) -> None:
        self.phrases.record(sentence)


def path_to(session: Session, target: int) -> list[str]:
    start = session.state.focus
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


def find(session: Session, action_id: str) -> int | None:
    return session.projection.find(action_id)


def value_of(session: Session, action) -> str:
    kind = action.kind
    if kind in (ActionKind.CANDIDATE, ActionKind.ASSOCIATION):
        source = session.facts.composition.source
        index = action.payload.index
        return source[index].text if index < len(source) else ""
    if kind is ActionKind.COMPLETION:
        return action.payload.text
    if kind is ActionKind.KEY:
        return action.payload.code
    if kind in (ActionKind.DIGIT, ActionKind.SYMBOL):
        return action.payload.ch
    return ""


class Driver:
    def __init__(self, session: Session) -> None:
        self.session = session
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
        self.session.dispatch(Key(key))

    def go(self, action_id: str) -> bool:
        cell = find(self.session, action_id)
        if cell is None:
            return False
        for direction in path_to(self.session, cell):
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
    return "\u4e00" <= text <= "\u9fff" or text == "〇"


def pinyin_of(char: str) -> str:
    from pypinyin import Style, lazy_pinyin

    return lazy_pinyin(char, style=Style.NORMAL)[0]


def source_of(session: Session):
    return session.facts.composition.source


def _reveal_more(driver: Driver) -> bool:
    """Expand the ring, or open the full page at the keypad's last step."""
    session = driver.session
    if find(session, "fn:expand") is not None:
        return driver.go_tracked("fn:expand", "candidate")
    if find(session, "fn:fullpage") is not None:
        return driver.go_tracked("fn:fullpage", "candidate")
    return False


def _reveal_candidate(driver: Driver, index: int) -> bool:
    session = driver.session
    while find(session, f"cand:{index}") is None:
        if isinstance(session.state.view, FullPage):
            return False
        if not _reveal_more(driver):
            return False
    return True


def _select_from_pages(driver: Driver, match) -> bool:
    """Find ``match`` on the current RIME page, paging forward if needed."""
    session = driver.session
    while True:
        source = source_of(session)
        index = next((i for i, c in enumerate(source) if match(c.text)), None)
        if index is not None:
            if not _reveal_candidate(driver, index):
                return False
            return driver.go_tracked(f"cand:{index}", "candidate")
        if not isinstance(session.state.view, FullPage):
            if not _reveal_more(driver):
                return False
            continue
        if find(session, "fn:page_next") is None:
            return False
        if not driver.go_tracked("fn:page_next", "candidate"):
            return False


def select_candidate(driver: Driver, text: str) -> str | None:
    """Choose the RIME candidate that is exactly ``text`` (or starts with it)."""
    session = driver.session
    if _select_from_pages(driver, lambda candidate: candidate == text):
        return text
    # Exact candidates can sit on a later RIME page (single rare characters);
    # only when no page has one, fall back to a candidate starting with it.
    while find(session, "fn:page_prev") is not None:
        if not driver.go_tracked("fn:page_prev", "candidate"):
            return None
    if _select_from_pages(driver, lambda candidate: candidate.startswith(text)):
        return text
    return None


def accept_suggestion(driver: Driver, target: str) -> tuple[str, str, str] | None:
    """Accept a completion or RIME association that continues the target."""
    session = driver.session
    remaining = target[len(session.text):] if target.startswith(session.text) else ""
    if not remaining:
        return None
    options = [
        action
        for action in session.projection.cells
        if action.kind in (ActionKind.COMPLETION, ActionKind.ASSOCIATION)
        and remaining.startswith(value_of(session, action))
    ]
    if not options:
        return None
    best = max(
        options,
        key=lambda a: (
            len(value_of(session, a)),
            a.kind is ActionKind.COMPLETION,
        ),
    )
    value = value_of(session, best)
    source = best.hint if best.kind is ActionKind.COMPLETION else "联想"
    arrows_before = driver.arrows
    if not driver.go_tracked(best.id, "completion"):
        return None
    if source == "AI":
        driver.ai_arrows += driver.arrows - arrows_before
        driver.ai_chars += len(value)
    return best.kind.value, value, source


def type_sentence(
    session: Session, target: str, verbose: bool = False
) -> tuple[bool, Driver, list[str]]:
    driver = Driver(session)
    notes: list[str] = []
    while len(session.text) < len(target):
        if not target.startswith(session.text):
            notes.append(f"diverged at {session.text!r}")
            break
        char = target[len(session.text)]

        if progress := accept_suggestion(driver, target):
            kind, text, source = progress
            notes.append(f"{source} +{text}")
            if verbose:
                print(f"    {kind} +{text!r} ({source}) -> {session.text!r}")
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
                f"    {char} <- {syllable}; "
                f"preedit={session.facts.composition.preedit!r} "
                f"cands={[c.text for c in source_of(session)[:5]]}"
            )
        chosen = select_candidate(driver, char)
        if chosen is None:
            notes.append(f"no candidate for {char} ({syllable})")
            return False, driver, notes
        if not session.text.endswith(char):
            notes.append(f"committed {session.text[-3:]!r} not {char!r}")
            return False, driver, notes

    return session.text == target, driver, notes


def run(provider, sentences: list[str], verbose: bool) -> None:
    user_dir = isolated_user_proto()
    model = PinyinLetterModel.from_dict()
    context = ContextModel.load()
    candidate_context = CandidateContext.shared()
    english = EnglishLexicon.from_data()
    bridge = RimeBridge(
        user_data_dir=user_dir,
        log_dir=user_dir.parent / "logs",
    )
    header = (
        f"{'target':24s} {'ok':2s} {'keys':>4s} {'arrows':>6s} "
        f"{'letters':>7s} {'cands':>5s} {'sugg':>5s} {'ai':>4s}  text"
    )
    print(header)
    print("-" * len(header))
    totals = {"keys": 0, "arrows": 0, "letters": 0, "cands": 0, "sugg": 0, "ai": 0}
    passed = 0
    try:
        for sentence in sentences:
            sid = bridge.create_session()
            try:
                session = Session(
                    services={
                        Mode.CHINESE: ModeServices(
                            backend=RimeBackend(
                                bridge, sid, candidate_context=candidate_context
                            ),
                            scoring=PinyinScoring(model, context),
                            provider=provider,
                        ),
                        Mode.ENGLISH: ModeServices(
                            backend=EnglishBackend(english),
                            scoring=EnglishScoring(english),
                            provider=NullSuggestions(),
                        ),
                    }
                )
                ok, driver, notes = type_sentence(session, sentence, verbose=verbose)
                print(
                    f"{sentence:24s} {'Y' if ok else 'N':2s} {driver.keys:4d} "
                    f"{driver.arrows:6d} {driver.letter_arrows:7d} "
                    f"{driver.candidate_arrows:5d} {driver.completion_arrows:5d} "
                    f"{driver.ai_chars:4d}  {session.text!r}"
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
        shutil.rmtree(user_dir.parent, ignore_errors=True)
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
    provider = NullSuggestions()
    mode = "baseline (RIME only)"
    if not args.baseline:
        provider = PhraseSuggestions(
            CompletionStore(history_path=None, load_history=False)
        )
        mode = "phrase completion"
        if args.llm:
            from adapters.qwen import QwenCompleter

            provider = CombinedProvider(
                provider, QwenCompleter(samples=2, max_new=8)
            )
            mode += " + Qwen2.5-0.5B (2 samples)"
    print("mode:", mode)
    run(provider, args.sentences or SENTENCES, args.verbose)


if __name__ == "__main__":
    main()
