"""End-to-end five-key typing experience over a mixed corpus.

The corpus (``tools/corpus/experience.tsv``) contains the 60-sentence public
Chinese IME benchmark from metasequoiaime/chinese-ime-lm plus self-authored
TV-remote, daily-chat, name, punctuation, number and mixed English sentences.

The simulated user reads the grid and only uses five keys:

* accepts a completion / association that continues the target;
* types Chinese characters by pinyin, picking the candidate that matches;
* switches layer or mode for punctuation, digits and English letters;
* never uses a mouse or a debug key.

Reported cost: keys (every arrow/Enter), arrows by source, dispatch latency.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))
sys.path.insert(0, str(ROOT / "proto" / "tools"))

from adapters.context_model import ContextModel  # noqa: E402
from adapters.english import EnglishBackend, EnglishLexicon, EnglishScoring  # noqa: E402
from adapters.phrase_store import CompletionStore  # noqa: E402
from adapters.pinyin_model import PinyinLetterModel  # noqa: E402
from adapters.rime import RimeBackend  # noqa: E402
from adapters.rime_bridge import RimeBridge  # noqa: E402
from adapters.scoring import PinyinScoring  # noqa: E402
from adapters.setup_user_proto import setup_user_proto  # noqa: E402
from adapters.suggestions import NullSuggestions, PhraseSuggestions  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Layer, Mode  # noqa: E402
from core.layers import DIGIT_CELLS, PUNCTUATION_WEIGHTS, SYMBOLS  # noqa: E402

import eval_sentences as ev  # noqa: E402

CORPUS = Path(__file__).resolve().parent / "corpus" / "experience.tsv"
ASCII_WORD = re.compile(r"[A-Za-z]+")


class TimedDriver(ev.Driver):
    """Driver that also records the wall time of every dispatch."""

    def __init__(self, session: Session) -> None:
        super().__init__(session)
        self.latencies: list[float] = []
        self.other_arrows = 0

    def press(self, key: str) -> None:
        started = time.perf_counter()
        super().press(key)
        self.latencies.append((time.perf_counter() - started) * 1000.0)

    def go_tracked(self, action_id: str, bucket: str) -> bool:
        before = self.arrows
        if not self.go(action_id):
            return False
        spent = self.arrows - before
        if bucket == "letter":
            self.letter_arrows += spent
        elif bucket == "candidate":
            self.candidate_arrows += spent
        elif bucket == "completion":
            self.completion_arrows += spent
        else:
            self.other_arrows += spent
        return True


def type_content(
    driver: TimedDriver, target: str, verbose: bool = False
) -> tuple[bool, list[str]]:
    session = driver.session
    notes: list[str] = []

    while len(session.text) < len(target):
        if not target.startswith(session.text):
            notes.append(f"diverged at {session.text!r}")
            break
        char = target[len(session.text)]

        if progress := ev.accept_suggestion(driver, target):
            kind, text, source = progress
            notes.append(f"{source} +{text}")
            if verbose:
                print(f"    {kind} +{text!r} ({source}) -> {session.text!r}")
            continue

        state = session.state
        if char.isascii() and char.isalpha():
            word = ASCII_WORD.match(target, len(session.text)).group(0)  # type: ignore[union-attr]
            if state.mode is not Mode.ENGLISH:
                driver.go_tracked("fn:mode", "other")
            if session.state.layer is not Layer.LETTERS:
                driver.go_tracked("fn:letters", "other")
            for letter in word:
                upper = letter.isupper()
                if session.state.shift != upper:
                    if not driver.go_tracked("fn:shift", "other"):
                        notes.append("shift key missing")
                        return False, notes
                if not driver.go_tracked(f"letter:{letter.lower()}", "letter"):
                    notes.append(f"letter key {letter!r} missing")
                    return False, notes
            if session.facts.composition.preedit.lower() != word.lower():
                notes.append(
                    f"preedit {session.facts.composition.preedit!r} != {word!r}"
                )
                return False, notes
            if ev.select_candidate(driver, word) is None:
                notes.append(f"no candidate for {word!r}")
                return False, notes
            if not session.text.endswith(word):
                notes.append(f"committed {session.text[-8:]!r} not {word!r}")
                return False, notes
            continue

        if char == " ":
            # Keep English mode: the space separates two English words and the
            # next-word predictions must survive it.
            driver.go_tracked("fn:space", "other")
            if not session.text.endswith(" "):
                notes.append("space missing")
                break
            continue

        if session.state.mode is not Mode.CHINESE:
            driver.go_tracked("fn:mode", "other")

        if ev.chinese_char(char):
            if session.state.layer is not Layer.LETTERS:
                driver.go_tracked("fn:letters", "other")
            syllable = ev.pinyin_of(char)
            typed = True
            for letter in syllable:
                if not driver.go_tracked(f"letter:{letter}", "letter"):
                    notes.append(f"letter {letter} missing")
                    typed = False
                    break
            if not typed:
                break
            if verbose:
                print(
                    f"    {char} <- {syllable}; "
                    f"preedit={session.facts.composition.preedit!r} "
                    f"cands={[c.text for c in ev.source_of(session)[:5]]}"
                )
            if ev.select_candidate(driver, char) is None:
                notes.append(f"no candidate for {char} ({syllable})")
                break
            if not session.text.endswith(char):
                notes.append(f"committed {session.text[-3:]!r} not {char!r}")
                break
            continue

        if char in DIGIT_CELLS:
            if session.state.layer is not Layer.DIGITS:
                driver.go_tracked("fn:digits", "other")
            if not driver.go_tracked(f"dig:{char}", "digit"):
                notes.append(f"digit key {char!r} missing")
                break
            if not session.text.endswith(char):
                notes.append(f"expected {char!r}, got {session.text!r}")
                break
            continue

        if char in PUNCTUATION_WEIGHTS and session.state.layer is Layer.LETTERS:
            if ev.find(session, f"punct:{char}") is not None:
                driver.go_tracked(f"punct:{char}", "punct")
                if not session.text.endswith(char):
                    notes.append(f"expected {char!r}, got {session.text!r}")
                    break
                continue

        if char in SYMBOLS:
            if session.state.layer is not Layer.SYMBOLS:
                driver.go_tracked("fn:symbols", "other")
            if not driver.go_tracked(f"sym:{char}", "symbol"):
                notes.append(f"symbol key {char!r} missing")
                break
            if not session.text.endswith(char):
                notes.append(f"expected {char!r}, got {session.text!r}")
                break
            continue

        notes.append(f"cannot type {char!r}")
        break

    return session.text == target, notes


def load_corpus(path: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        target = parts[0]
        tag = parts[1] if len(parts) > 1 else ""
        source = parts[2] if len(parts) > 2 else ""
        rows.append((target, tag, source))
    return rows


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[idx]


def run(
    rows: list[tuple[str, str, str]], verbose: bool = False
) -> tuple[list[dict], dict]:
    setup_user_proto()
    model = PinyinLetterModel.from_dict()
    context = ContextModel.load()
    english = EnglishLexicon.from_data()
    provider = PhraseSuggestions(
        CompletionStore(history_path=None, load_history=False)
    )
    bridge = RimeBridge()
    results: list[dict] = []

    try:
        for target, tag, source in rows:
            sid = bridge.create_session()
            try:
                session = Session(
                    services={
                        Mode.CHINESE: ModeServices(
                            backend=RimeBackend(bridge, sid),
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
                driver = TimedDriver(session)
                started = time.perf_counter()
                ok, notes = type_content(driver, target, verbose=verbose)
                elapsed = (time.perf_counter() - started) * 1000.0
                row = {
                    "target": target,
                    "tag": tag,
                    "source": source,
                    "ok": ok,
                    "text": session.text,
                    "chars": len(target),
                    "keys": driver.keys,
                    "arrows": driver.arrows,
                    "letter_arrows": driver.letter_arrows,
                    "candidate_arrows": driver.candidate_arrows,
                    "suggestion_arrows": driver.completion_arrows,
                    "other_arrows": driver.other_arrows,
                    "latency_ms": round(elapsed, 1),
                    "dispatch_ms": [round(v, 3) for v in driver.latencies],
                    "notes": notes,
                }
            finally:
                bridge.destroy_session(sid)
            results.append(row)
    finally:
        bridge.finalize()

    dispatches = [
        v for row in results for v in row.pop("dispatch_ms")
    ]
    summary = {
        "sentences": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "chars": sum(r["chars"] for r in results),
        "keys": sum(r["keys"] for r in results),
        "arrows": sum(r["arrows"] for r in results),
        "letter_arrows": sum(r["letter_arrows"] for r in results),
        "candidate_arrows": sum(r["candidate_arrows"] for r in results),
        "suggestion_arrows": sum(r["suggestion_arrows"] for r in results),
        "other_arrows": sum(r["other_arrows"] for r in results),
        "keys_per_char": round(
            sum(r["keys"] for r in results) / max(1, sum(r["chars"] for r in results)),
            2,
        ),
        "dispatch_ms": {
            "count": len(dispatches),
            "median": round(statistics.median(dispatches), 3) if dispatches else 0.0,
            "p95": round(percentile(dispatches, 0.95), 3),
            "max": round(max(dispatches), 3) if dispatches else 0.0,
        },
    }
    return results, summary


def print_report(results: list[dict], summary: dict) -> None:
    header = (
        f"{'target':30s} {'ok':2s} {'keys':>4s} {'arr':>4s} "
        f"{'let':>4s} {'cand':>4s} {'sugg':>4s} {'oth':>4s} {'ms':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['target'][:30]:30s} {'Y' if r['ok'] else 'N':2s} "
            f"{r['keys']:4d} {r['arrows']:4d} {r['letter_arrows']:4d} "
            f"{r['candidate_arrows']:4d} {r['suggestion_arrows']:4d} "
            f"{r['other_arrows']:4d} {r['latency_ms']:6.0f}"
        )
        if r["notes"] and (not r["ok"] or r["notes"]):
            print(f"    notes: {'; '.join(r['notes'])}")
    print("-" * len(header))
    print(
        f"TOTAL {summary['passed']}/{summary['sentences']} ok | "
        f"{summary['chars']} chars {summary['keys']} keys "
        f"({summary['keys_per_char']} keys/char) {summary['arrows']} arrows "
        f"[letter {summary['letter_arrows']}, candidate {summary['candidate_arrows']}, "
        f"suggestion {summary['suggestion_arrows']}, other {summary['other_arrows']}] | "
        f"dispatch ms median {summary['dispatch_ms']['median']} "
        f"p95 {summary['dispatch_ms']['p95']} max {summary['dispatch_ms']['max']}"
    )
    by_tag: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_tag[r["tag"].split(":")[0]].append(r)
    for tag, items in sorted(by_tag.items()):
        print(
            f"  {tag:10s} {sum(1 for r in items if r['ok']):2d}/{len(items):2d} "
            f"{sum(r['keys'] for r in items):5d} keys "
            f"{sum(r['chars'] for r in items) / max(1, len(items)):5.1f} chars/sentence"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--only", default="", help="comma separated tag prefixes")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rows = load_corpus(args.corpus)
    if args.only:
        wanted = tuple(part.strip() for part in args.only.split(",") if part.strip())
        rows = [row for row in rows if row[1].startswith(wanted)]
    results, summary = run(rows, verbose=args.verbose)
    print_report(results, summary)
    if args.json:
        args.json.write_text(
            json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
