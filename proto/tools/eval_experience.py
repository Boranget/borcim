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
``--keypad both`` runs every sentence once on the full 26-key layout and once on
the nine-key (T9) layout and compares keys per character, candidate selections,
association hit rate and dispatch latency.  ``--digits`` drives the physical
number keys on a numeric keypad/remote as shortcuts (2-9 letter groups, 0 space,
1 symbols in nine-key letters; 0-9 digits on the digit layer), measuring the
saving against arrow navigation while the five-key path stays available.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))
sys.path.insert(0, str(ROOT / "proto" / "tools"))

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
from core import Click, Layer, Mode  # noqa: E402
from core.actions import ActionKind  # noqa: E402
from core.layers import DIGIT_CELLS, PUNCTUATION_WEIGHTS, SYMBOLS, T9_GROUPS  # noqa: E402
from core.state import Keypad  # noqa: E402

import eval_sentences as ev  # noqa: E402

CORPUS = Path(__file__).resolve().parent / "corpus" / "experience.tsv"
ASCII_WORD = re.compile(r"[A-Za-z]+")
T9_DIGIT = {letter: digit for digit, letters in T9_GROUPS for letter in letters}


def t9_code(text: str) -> str:
    return "".join(T9_DIGIT[ch] for ch in text.lower() if ch in T9_DIGIT)


class TimedDriver(ev.Driver):
    """Driver that also records the wall time of every dispatch."""

    def __init__(self, session: Session) -> None:
        super().__init__(session)
        self.latencies: list[float] = []
        self.other_arrows = 0
        self.candidates_selected = 0
        self.completions_accepted = 0
        self.associations_accepted = 0
        self.association_offers = 0
        self.association_hits = 0
        self.digit_keys = 0

    def press(self, key: str) -> None:
        if len(key) == 1 and key.isdigit():
            self.digit_keys += 1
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


def observe_associations(driver: TimedDriver, target: str) -> None:
    """Count whether the associations offered after a commit match the next text."""
    session = driver.session
    remaining = target[len(session.text):] if target.startswith(session.text) else ""
    next_text = remaining.lstrip(" ")
    if not next_text:
        return
    offered = [
        action
        for action in session.projection.cells
        if action.kind is ActionKind.ASSOCIATION
    ]
    if not offered:
        return
    driver.association_offers += 1
    if any(
        next_text.startswith(ev.value_of(session, action))
        for action in offered
        if ev.value_of(session, action)
    ):
        driver.association_hits += 1


def type_content(
    driver: TimedDriver, target: str, verbose: bool = False, digits: bool = False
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
            if kind == "association":
                driver.associations_accepted += 1
            elif kind == "completion":
                driver.completions_accepted += 1
            notes.append(f"{source} +{text}")
            if verbose:
                print(f"    {kind} +{text!r} ({source}) -> {session.text!r}")
            continue

        if char.isascii() and char.isalpha():
            word = ASCII_WORD.match(target, len(session.text)).group(0)  # type: ignore[union-attr]
            if session.state.layer is not Layer.LETTERS:
                driver.go_tracked("fn:letters", "other")
            if session.state.mode is not Mode.ENGLISH:
                driver.go_tracked("fn:mode", "other")
            if session.state.keypad is Keypad.T9:
                code = t9_code(word)
                for letter, digit in zip(word, code):
                    if session.state.shift != letter.isupper():
                        if not driver.go_tracked("fn:shift", "other"):
                            notes.append("shift key missing")
                            return False, notes
                    if digits:
                        driver.press(digit)
                    elif not driver.go_tracked(f"letter:{digit}", "letter"):
                        notes.append(f"nine-key {digit!r} for {letter!r} missing")
                        return False, notes
                if session.facts.composition.preedit != code:
                    notes.append(
                        f"preedit {session.facts.composition.preedit!r} != {code!r}"
                    )
                    return False, notes
            else:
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
            driver.candidates_selected += 1
            observe_associations(driver, target)
            if not session.text.endswith(word):
                notes.append(f"committed {session.text[-8:]!r} not {word!r}")
                return False, notes
            continue

        if char == " ":
            # Keep English mode: the space separates two English words and the
            # next-word predictions must survive it.
            if (
                digits
                and session.state.keypad is Keypad.T9
                and session.state.layer is Layer.LETTERS
            ):
                driver.press("0")
            else:
                driver.go_tracked("fn:space", "other")
            if not session.text.endswith(" "):
                notes.append("space missing")
                break
            continue

        if ev.chinese_char(char):
            if session.state.layer is not Layer.LETTERS:
                driver.go_tracked("fn:letters", "other")
            if session.state.mode is not Mode.CHINESE:
                driver.go_tracked("fn:mode", "other")
            syllable = ev.pinyin_of(char)
            t9 = session.state.keypad is Keypad.T9
            if t9:
                typed_keys = t9_code(syllable)
                key_prefix = "nine-key "
            else:
                typed_keys = syllable
                key_prefix = "letter "
            typed = True
            for ch in typed_keys:
                if digits and t9:
                    driver.press(ch)
                    continue
                if not driver.go_tracked(f"letter:{ch}", "letter"):
                    notes.append(f"{key_prefix}{ch!r} missing")
                    typed = False
                    break
            if not typed:
                break
            if verbose:
                print(
                    f"    {char} <- {syllable} ({typed_keys}); "
                    f"preedit={session.facts.composition.preedit!r} "
                    f"cands={[c.text for c in ev.source_of(session)[:5]]}"
                )
            if ev.select_candidate(driver, char) is None:
                notes.append(f"no candidate for {char} ({syllable})")
                break
            driver.candidates_selected += 1
            observe_associations(driver, target)
            if not session.text.endswith(char):
                notes.append(f"committed {session.text[-3:]!r} not {char!r}")
                break
            continue

        if char in DIGIT_CELLS:
            if session.state.layer is not Layer.DIGITS:
                driver.go_tracked("fn:digits", "other")
            if digits and char in "0123456789":
                driver.press(char)
            elif not driver.go_tracked(f"dig:{char}", "digit"):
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
    rows: list[tuple[str, str, str]],
    keypads: tuple[Keypad, ...] = (Keypad.FULL,),
    verbose: bool = False,
    digits: bool = False,
) -> dict[str, tuple[list[dict], dict]]:
    model = PinyinLetterModel.from_dict()
    context = ContextModel.load()
    candidate_context = CandidateContext.shared()
    english = EnglishLexicon.from_data()
    reports: dict[str, tuple[list[dict], dict]] = {}

    for keypad in keypads:
        # Each layout gets its own clean user dir and RIME bridge.  Sharing one
        # learner across layouts would let the layout that ran first warm the
        # second one up, turning an A/B comparison into cold vs. warm.
        user_dir = isolated_user_proto()
        bridge = RimeBridge(
            user_data_dir=user_dir,
            log_dir=user_dir.parent / "logs",
        )
        try:
            # A fresh phrase store per layout: both layouts must start from the
            # same history and learn the same sentence sequence in the same order.
            provider = PhraseSuggestions(
                CompletionStore(history_path=None, load_history=False)
            )
            results: list[dict] = []
            for target, tag, source in rows:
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
                    if keypad is Keypad.T9:
                        session.dispatch(Click("fn:keypad"))
                    driver = TimedDriver(session)
                    started = time.perf_counter()
                    ok, notes = type_content(
                        driver, target, verbose=verbose, digits=digits
                    )
                    elapsed = (time.perf_counter() - started) * 1000.0
                    row = {
                        "target": target,
                        "tag": tag,
                        "source": source,
                        "keypad": keypad.value,
                        "digits": digits,
                        "ok": ok,
                        "text": session.text,
                        "chars": len(target),
                        "keys": driver.keys,
                        "arrows": driver.arrows,
                        "letter_arrows": driver.letter_arrows,
                        "candidate_arrows": driver.candidate_arrows,
                        "suggestion_arrows": driver.completion_arrows,
                        "other_arrows": driver.other_arrows,
                        "digit_keys": driver.digit_keys,
                        "candidates_selected": driver.candidates_selected,
                        "completions_accepted": driver.completions_accepted,
                        "associations_accepted": driver.associations_accepted,
                        "associations_offered": driver.association_offers,
                        "association_hits": driver.association_hits,
                        "latency_ms": round(elapsed, 1),
                        "dispatch_ms": [round(v, 3) for v in driver.latencies],
                        "notes": notes,
                    }
                finally:
                    bridge.destroy_session(sid)
                results.append(row)

            dispatches = [
                v for row in results for v in row.pop("dispatch_ms")
            ]
            offered = sum(r["associations_offered"] for r in results)
            hits = sum(r["association_hits"] for r in results)
            chars = sum(r["chars"] for r in results)
            keys = sum(r["keys"] for r in results)
            summary = {
                "keypad": keypad.value,
                "digits": digits,
                "sentences": len(results),
                "passed": sum(1 for r in results if r["ok"]),
                "chars": chars,
                "keys": keys,
                "keys_per_char": round(keys / max(1, chars), 2),
                "arrows": sum(r["arrows"] for r in results),
                "letter_arrows": sum(r["letter_arrows"] for r in results),
                "candidate_arrows": sum(r["candidate_arrows"] for r in results),
                "suggestion_arrows": sum(r["suggestion_arrows"] for r in results),
                "other_arrows": sum(r["other_arrows"] for r in results),
                "digit_keys": sum(r["digit_keys"] for r in results),
                "candidates_selected": sum(
                    r["candidates_selected"] for r in results
                ),
                "completions_accepted": sum(
                    r["completions_accepted"] for r in results
                ),
                "associations_accepted": sum(
                    r["associations_accepted"] for r in results
                ),
                "associations_offered": offered,
                "association_hits": hits,
                "association_hit_rate": (
                    round(hits / offered, 3) if offered else None
                ),
                "dispatch_ms": {
                    "count": len(dispatches),
                    "median": round(statistics.median(dispatches), 3)
                    if dispatches
                    else 0.0,
                    "p95": round(percentile(dispatches, 0.95), 3),
                    "max": round(max(dispatches), 3) if dispatches else 0.0,
                },
            }
            reports[keypad.value] = (results, summary)
        finally:
            bridge.finalize()
            shutil.rmtree(user_dir.parent, ignore_errors=True)
    return reports


def print_report(results: list[dict], summary: dict) -> None:
    print(f"=== keypad: {summary['keypad']} ===")
    header = (
        f"{'target':30s} {'ok':2s} {'keys':>4s} {'arr':>4s} "
        f"{'let':>4s} {'cand':>4s} {'sugg':>4s} {'oth':>4s} "
        f"{'sel':>4s} {'assoc':>5s} {'ms':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        assoc = f"{r['association_hits']}/{r['associations_offered']}"
        print(
            f"{r['target'][:30]:30s} {'Y' if r['ok'] else 'N':2s} "
            f"{r['keys']:4d} {r['arrows']:4d} {r['letter_arrows']:4d} "
            f"{r['candidate_arrows']:4d} {r['suggestion_arrows']:4d} "
            f"{r['other_arrows']:4d} {r['candidates_selected']:4d} "
            f"{assoc:>5s} {r['latency_ms']:6.0f}"
        )
        if r["notes"] and (not r["ok"] or r["notes"]):
            print(f"    notes: {'; '.join(r['notes'])}")
    print("-" * len(header))
    rate = summary["association_hit_rate"]
    rate_text = "n/a" if rate is None else f"{rate * 100:.1f}%"
    print(
        f"TOTAL {summary['passed']}/{summary['sentences']} ok | "
        f"{summary['chars']} chars {summary['keys']} keys "
        f"({summary['keys_per_char']} keys/char, {summary['digit_keys']} digit keys) "
        f"{summary['arrows']} arrows "
        f"[letter {summary['letter_arrows']}, candidate {summary['candidate_arrows']}, "
        f"suggestion {summary['suggestion_arrows']}, other {summary['other_arrows']}] | "
        f"{summary['candidates_selected']} candidate selections | "
        f"association hit {summary['association_hits']}/{summary['associations_offered']} "
        f"({rate_text}), accepted {summary['associations_accepted']}, "
        f"completions {summary['completions_accepted']} | "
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


def print_comparison(reports: dict[str, tuple[list[dict], dict]]) -> None:
    print("\n=== keypad comparison ===")
    header = (
        f"{'keypad':6s} {'ok':>7s} {'keys':>6s} {'keys/ch':>7s} "
        f"{'digits':>6s} {'cand sel':>8s} {'assoc hit':>11s} "
        f"{'assoc acc':>9s} {'med ms':>7s} {'p95 ms':>7s}"
    )
    print(header)
    print("-" * len(header))
    for name, (_, summary) in reports.items():
        rate = summary["association_hit_rate"]
        hit = (
            "n/a"
            if rate is None
            else f"{summary['association_hits']}/{summary['associations_offered']} "
            f"({rate * 100:.1f}%)"
        )
        print(
            f"{name:6s} {summary['passed']:3d}/{summary['sentences']:<3d} "
            f"{summary['keys']:6d} {summary['keys_per_char']:7.2f} "
            f"{summary['digit_keys']:6d} "
            f"{summary['candidates_selected']:8d} {hit:>11s} "
            f"{summary['associations_accepted']:9d} "
            f"{summary['dispatch_ms']['median']:7.3f} "
            f"{summary['dispatch_ms']['p95']:7.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--only", default="", help="comma separated tag prefixes")
    parser.add_argument(
        "--keypad",
        choices=("full", "t9", "both"),
        default="both",
        help="keyboard layout(s) to drive",
    )
    parser.add_argument(
        "--digits",
        action="store_true",
        help="use physical number keys as shortcuts where a remote/keyboard has them",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rows = load_corpus(args.corpus)
    if args.only:
        wanted = tuple(part.strip() for part in args.only.split(",") if part.strip())
        rows = [row for row in rows if row[1].startswith(wanted)]
    choices = {
        "full": (Keypad.FULL,),
        "t9": (Keypad.T9,),
        "both": (Keypad.FULL, Keypad.T9),
    }[args.keypad]
    reports = run(rows, choices, verbose=args.verbose, digits=args.digits)
    for results, summary in reports.values():
        print_report(results, summary)
    if len(reports) > 1:
        print_comparison(reports)
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "keypads": {
                        name: {"summary": summary, "results": results}
                        for name, (results, summary) in reports.items()
                    }
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
