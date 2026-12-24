"""User-view interaction regression driven only by the public snapshot.

Unlike ``eval_experience.py`` (which reads internal actions and measures a large
corpus), this tool behaves like a frontend-driven remote:

* it sees only the public snapshot fields a screen would paint: cell kind,
  label, hint, focus, layer, keypad, mode, preedit, committed, view flags;
* it sends only key messages, as the WebSocket client does, and walks the grid
  with arrows + Enter plus the optional physical digit keys;
* every scenario starts from a throw-away, clean RIME user dir and a phrase
  store without persisted history, so runs are repeatable and never pollute
  the shared ``rime/user_proto`` learner.

This is still a scripted policy (it knows the target text and pinyin), not a
human usability test.  The scenarios are assertions: any failure returns a
non-zero exit code and prints the failing snapshot summary and trace.

Usage::

    python -X utf8 proto/tools/eval_user_view.py
    python -X utf8 proto/tools/eval_user_view.py --only t9-chinese,full26-digit
    python -X utf8 proto/tools/eval_user_view.py --corpus proto/tools/corpus/titles_2026.tsv
    python -X utf8 proto/tools/eval_user_view.py --json "$env:TEMP/user_view.json"
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "proto"
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from pypinyin import Style, lazy_pinyin  # noqa: E402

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
from app.snapshot import snapshot  # noqa: E402
from core import Key, Mode  # noqa: E402

COLS = 8

# The UI contract used by the policy.  Cell ids, action weights and internal
# counters are deliberately stripped so this tool cannot cheat by reading the
# projection or clicking an action id.
PUBLIC_CELL_KEYS = ("cell", "kind", "label", "hint", "inert")
PUBLIC_STATE_KEYS = (
    "cells",
    "focus",
    "committed",
    "cursor",
    "preedit",
    "mode",
    "layer",
    "keypad",
    "shift",
    "reveal",
    "fullpage",
)

DEFAULT_MAX_KEYS = 300
MAX_CANDIDATE_PAGES = 8


class KeyBudgetExceeded(RuntimeError):
    """A scenario tried to send more keys than allowed."""


def public_state(session: Session) -> dict:
    """Return the visible snapshot subset the user-view policy is allowed to read."""
    raw = snapshot(session)
    state = {key: raw[key] for key in PUBLIC_STATE_KEYS}
    state["cells"] = [
        {key: cell[key] for key in PUBLIC_CELL_KEYS} for cell in raw["cells"]
    ]
    return state


class ViewConnection:
    """Session-backed stand-in for the WebSocket using the public snapshot."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._state = public_state(session)

    def receive_json(self) -> dict:
        return self._state

    def send_json(self, payload: object) -> None:
        if not isinstance(payload, dict) or payload.get("type") != "key":
            raise ValueError("user-view tool only sends key messages")
        key = payload.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError("key message needs a non-empty string key")
        self._session.dispatch(Key(key))
        self._state = public_state(self._session)


class User:
    """A remote-like actor reading only the public snapshot and pressing keys."""

    def __init__(self, ws, max_keys: int = DEFAULT_MAX_KEYS) -> None:
        self.ws = ws
        self.state = self.ws.receive_json()
        self.max_keys = max_keys
        self.keys = 0
        self.arrows = 0
        self.digit_keys = 0
        self.trace: list[str] = []
        self.notes: list[str] = []

    def send(self, payload: dict) -> None:
        if self.keys >= self.max_keys:
            raise KeyBudgetExceeded(
                f"key budget exceeded ({self.max_keys}): {self.summary()}"
            )
        self.ws.send_json(payload)
        self.state = self.ws.receive_json()
        self.keys += 1

    def key(self, key: str) -> None:
        self.send({"type": "key", "key": key})
        if key in ("up", "down", "left", "right"):
            self.arrows += 1
        if len(key) == 1 and key.isdigit():
            self.digit_keys += 1

    def enter(self) -> None:
        self.key("enter")

    def cells(self) -> list[dict]:
        return [cell for cell in self.state["cells"] if not cell.get("inert")]

    def find(self, predicate, what: str, detail: str = "") -> dict:
        for cell in self.cells():
            if predicate(cell):
                return cell
        raise LookupError(
            f"visible cell not found: {what} {detail}; " + self.summary()
        )

    def summary(self) -> str:
        state = self.state
        shown = [
            f"{cell['cell']}:{cell['kind']}:{cell['label']!r}/{cell['hint']!r}"
            for cell in self.cells()
        ]
        return (
            f"mode={state.get('mode')} layer={state.get('layer')} "
            f"keypad={state.get('keypad')} focus={state.get('focus')} "
            f"preedit={state.get('preedit')!r} committed={state.get('committed')!r} "
            f"shift={state.get('shift')} fullpage={state.get('fullpage')} "
            f"cells=[{', '.join(shown)}]"
        )

    def navigate(self, cell_index: int) -> None:
        # Geometry as seen on screen: 8 columns x 5 rows, arrows move and clamp.
        while self.state["focus"] != cell_index:
            focus = self.state["focus"]
            fr, fc = divmod(focus, COLS)
            tr, tc = divmod(cell_index, COLS)
            if fr < tr:
                self.key("down")
            elif fr > tr:
                self.key("up")
            elif fc < tc:
                self.key("right")
            elif fc > tc:
                self.key("left")
            else:
                raise AssertionError("focus moved unexpectedly")

    def activate(self, predicate, what: str, detail: str = "") -> None:
        cell = self.find(predicate, what, detail)
        self.navigate(cell["cell"])
        self.trace.append(
            f"activate {what}: {cell['kind']} {cell['label']!r} hint={cell['hint']!r}"
        )
        self.enter()

    def activate_label(self, labels: Sequence[str], kind: str | None = None, detail: str = "") -> None:
        wanted = {label.lower() for label in labels}
        return self.activate(
            lambda cell: cell["label"].lower() in wanted
            and (kind is None or cell["kind"] == kind),
            f"label in {list(labels)}",
            detail,
        )

    def visible(self, predicate, what: str, detail: str = "") -> bool:
        try:
            self.find(predicate, what, detail)
            return True
        except LookupError:
            return False


def ascii_alpha(ch: str) -> bool:
    return ch.isascii() and ch.isalpha()


def chinese_char(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def pinyin_of(ch: str) -> str:
    return lazy_pinyin(ch, style=Style.NORMAL)[0]


def t9_group_map(user: User) -> dict[str, str]:
    """Read the letter -> digit table from the visible nine-key bubbles."""
    table: dict[str, str] = {}
    for cell in user.cells():
        if (
            cell["kind"] == "key"
            and len(cell["label"]) >= 2
            and len(cell["hint"]) == 1
            and cell["hint"].isdigit()
        ):
            for letter in cell["label"]:
                table[letter.lower()] = cell["hint"]
    if set(table) != set("abcdefghijklmnopqrstuvwxyz") or set(table.values()) != set(
        "23456789"
    ):
        raise AssertionError(f"nine-key bubbles do not explain letters: {user.summary()}")
    return table


def switch_mode(user: User, want: str) -> None:
    if user.state["mode"] == want:
        return
    user.activate(
        lambda cell: cell["kind"] == "function"
        and (
            cell["hint"] == "中英"
            or cell["label"].lower() in {"中", "en", "英"}
        ),
        f"mode switch to {want}",
    )


def switch_keypad(user: User, want: str) -> None:
    if user.state["keypad"] == want:
        return
    if want == "t9":
        user.activate(
            lambda cell: cell["kind"] == "function"
            and cell["hint"] == "键盘"
            and "九" in cell["label"],
            "nine-key switch",
        )
    else:
        user.activate(
            lambda cell: cell["kind"] == "function"
            and cell["hint"] == "键盘"
            and ("26" in cell["label"] or "全" in cell["label"]),
            "26-key switch",
        )


def ensure_letters(user: User) -> None:
    if user.state["layer"] != "letters":
        user.activate(
            lambda cell: cell["kind"] == "function"
            and (
                cell["label"] in ("字母", "返回字母")
                or cell["hint"] == "字母"
            ),
            "letters layer",
        )


def reveal_more(user: User) -> bool:
    """Press a visible expand / full-page control, if one is shown."""
    cells = user.cells()
    button = next(
        (
            cell
            for cell in cells
            if cell["kind"] == "function"
            and cell["label"].startswith("+")
            and "候选" in cell["label"]
        ),
        None,
    )
    if button is None and not user.state.get("fullpage"):
        button = next(
            (
                cell
                for cell in cells
                if cell["kind"] == "function" and cell["label"] in ("全部", "全页")
            ),
            None,
        )
    if button is None:
        return False
    user.navigate(button["cell"])
    user.trace.append(
        f"reveal candidates via {button['label']!r} hint={button['hint']!r}"
    )
    user.enter()
    return True


def _matching_candidates(
    user: User, target_remaining: str, exact_word: str | None
) -> list[dict]:
    found: list[dict] = []
    for cell in user.cells():
        if cell["kind"] != "candidate" or not cell["label"]:
            continue
        label = cell["label"]
        if exact_word is not None:
            if label.lower() == exact_word.lower():
                found.append(cell)
        elif target_remaining.startswith(label):
            found.append(cell)
    return found


def open_symbols(user: User) -> bool:
    """Press the visible symbol-layer switch, if one is shown."""
    switch = next(
        (
            cell
            for cell in user.cells()
            if cell["kind"] == "function"
            and (
                cell["label"] in ("#+=", "符号")
                or cell["hint"] == "1"
            )
        ),
        None,
    )
    if switch is None:
        return False
    user.navigate(switch["cell"])
    user.trace.append(
        f"open symbols via {switch['label']!r} hint={switch['hint']!r}"
    )
    user.enter()
    return True


def pick_candidate(
    user: User,
    target_remaining: str,
    exact_word: str | None = None,
) -> bool:
    """Pick the best visible candidate, revealing/paging if needed."""
    pages = 0
    while True:
        found = _matching_candidates(user, target_remaining, exact_word)
        if found:
            best = max(found, key=lambda cell: (len(cell["label"]), -cell["cell"]))
            user.navigate(best["cell"])
            user.trace.append(f"pick candidate {best['label']!r}")
            user.enter()
            return True
        if reveal_more(user):
            continue
        next_page = next(
            (
                cell
                for cell in user.cells()
                if cell["kind"] == "function" and cell["label"] == "下一页"
            ),
            None,
        )
        if next_page is None or pages >= MAX_CANDIDATE_PAGES:
            return False
        pages += 1
        user.navigate(next_page["cell"])
        user.trace.append(f"next candidate page ({pages})")
        user.enter()


def accept_proactive(user: User, remaining: str) -> str | None:
    choices: list[tuple[int, dict, str]] = []
    for cell in user.cells():
        if cell["kind"] not in ("association", "completion"):
            continue
        label = cell["label"].strip()
        if not label or len(label) < 2:
            continue
        if remaining.startswith(label) or remaining.startswith(label.lstrip()):
            choices.append((len(label), cell, label))
    if not choices:
        return None
    _, best, label = max(choices, key=lambda item: item[0])
    user.navigate(best["cell"])
    user.trace.append(f"accept {best['kind']} {label!r}")
    user.enter()
    return label


def type_digits(user: User, digits: str) -> None:
    for digit in digits:
        user.key(digit)


def find_letter_cells(user: User, letters: str, keypad: str) -> tuple[str, str]:
    if keypad == "t9":
        groups = t9_group_map(user)
        return "".join(groups[ch.lower()] for ch in letters), "digits"
    return letters.lower(), "letters"


def run_target(
    user: User,
    target: str,
    *,
    proactive: bool = True,
    typo_at: int | None = None,
) -> tuple[bool, list[str]]:
    """Drive until committed text equals target or no visible action fits."""
    notes: list[str] = []
    while True:
        committed = user.state["committed"]
        if committed == target:
            return True, notes
        if not target.startswith(committed):
            notes.append(f"diverged committed={committed!r} target={target!r}")
            return False, notes
        if user.state["preedit"]:
            notes.append(f"unresolved preedit {user.state['preedit']!r}")
            return False, notes
        remaining = target[len(committed) :]
        if remaining == "":
            return True, notes

        if proactive and remaining[0] not in (" ",):
            accepted = accept_proactive(user, remaining)
            if accepted:
                notes.append(f"accepted {accepted!r}")
                continue

        char = remaining[0]

        if char == " ":
            ensure_letters(user)
            switch_mode(
                user,
                "english"
                if (
                    remaining[1:2]
                    and remaining[1:2].isascii()
                    and remaining[1:2].isalpha()
                )
                else "chinese",
            )
            if user.state["keypad"] == "t9":
                # The UI marks space with a physical 0 on its bubble.
                user.find(
                    lambda cell: cell["kind"] == "function"
                    and cell["label"] == "空格"
                    and cell["hint"] == "0",
                    "labelled space 0",
                )
                user.key("0")
                user.trace.append("digit 0 = space (matches bubble hint)")
            else:
                user.activate_label(["空格"], "function")
            if not user.state["committed"].endswith(" "):
                notes.append("space did not commit")
                return False, notes
            continue

        if chinese_char(char):
            ensure_letters(user)
            switch_mode(user, "chinese")
            syllable = pinyin_of(char)
            code, mode = find_letter_cells(user, syllable, user.state["keypad"])
            if typo_at is not None and committed == "":
                # One deliberate fumble: press a wrong group then undo it with
                # the visible backspace bubble, as a first-time user would.
                wrong = "2" if mode == "digits" else "a"
                if mode == "digits":
                    user.key(wrong)
                    user.trace.append(f"fumble wrong digit {wrong}")
                else:
                    user.activate_label([wrong], "key")
                    user.trace.append(f"fumble wrong letter {wrong}")
                user.activate(
                    lambda cell: cell["kind"] == "function"
                    and cell["hint"] == "退格",
                    "backspace",
                )
                user.trace.append("undo with backspace bubble")
                typo_at = None
            if mode == "digits":
                type_digits(user, code)
                user.trace.append(
                    f"typed T9 digits {code} for {char} ({syllable})"
                )
            else:
                for ch in code:
                    user.activate_label([ch], "key")
                user.trace.append(f"typed letters {code} for {char}")
            if not user.state["preedit"]:
                notes.append(f"no preedit after typing {syllable}")
                return False, notes
            if not pick_candidate(user, remaining):
                notes.append(f"no visible candidate matching {remaining!r}")
                notes.append(user.summary())
                return False, notes
            continue

        if ascii_alpha(char):
            ensure_letters(user)
            switch_mode(user, "english")
            word = ""
            for ch in remaining:
                if ascii_alpha(ch):
                    word += ch
                else:
                    break
            code, mode = find_letter_cells(user, word, user.state["keypad"])
            if mode == "digits":
                type_digits(user, code)
                user.trace.append(f"typed T9 digits {code} for {word!r}")
            else:
                for ch in code:
                    user.activate_label([ch], "key")
                user.trace.append(f"typed letters {code} for {word!r}")
            if not user.state["preedit"]:
                notes.append(f"no preedit after typing word {word!r}")
                return False, notes
            if not pick_candidate(user, remaining, exact_word=word):
                notes.append(
                    f"no visible English candidate {word!r}; " + user.summary()
                )
                return False, notes
            continue

        if char.isdigit():
            if user.state["layer"] != "digits":
                user.activate(
                    lambda cell: cell["kind"] == "function"
                    and cell["hint"] == "数字",
                    "digits layer",
                )
            user.key(char)
            user.trace.append(f"digit {char} directly on digit layer")
            if not user.state["committed"].endswith(char):
                notes.append("digit not committed")
                return False, notes
            continue

        # Punctuation/symbol: use a visible key/symbol with that exact label,
        # opening the symbols layer first when the current grid hides it.
        symbol = lambda cell: cell["label"] == char and cell["kind"] in (
            "key",
            "symbol",
        )
        if not user.visible(symbol, f"symbol {char!r}"):
            open_symbols(user)
        if user.visible(symbol, f"symbol {char!r}"):
            user.activate_label([char], detail="symbol")
            continue
        notes.append(f"cannot find visible bubble for {char!r}; " + user.summary())
        return False, notes


def type_target(
    user: User,
    target: str,
    *,
    proactive: bool = True,
    typo_at: int | None = None,
) -> None:
    ok, notes = run_target(user, target, proactive=proactive, typo_at=typo_at)
    user.notes.extend(notes)
    assert ok, (
        f"could not type {target!r}; committed={user.state['committed']!r}; "
        f"notes={notes}"
    )
    assert user.state["committed"] == target
    assert user.state["preedit"] == ""


# ---------------------------------------------------------------------------
# scenarios


def scenario_t9_chinese_news(user: User) -> None:
    switch_keypad(user, "t9")
    type_target(user, "我想看新闻")
    assert user.digit_keys > 0, "T9 Chinese should use physical digit keys"


def scenario_t9_english_space(user: User) -> None:
    switch_keypad(user, "t9")
    type_target(user, "wifi settings")
    assert user.digit_keys > 0, "T9 English should use physical digit keys"


def scenario_t9_fumble_undo(user: User) -> None:
    switch_keypad(user, "t9")
    type_target(user, "你好", typo_at=0)
    assert any("undo with backspace bubble" in item for item in user.trace)


def scenario_t9_mixed_digits(user: User) -> None:
    switch_keypad(user, "t9")
    type_target(user, "打开wifi 5")
    assert user.digit_keys > 0, "mixed target should use physical digit keys"


def scenario_full26_digit_noop(user: User) -> None:
    before = user.state
    user.key("2")
    assert user.state == before, (
        "26-key physical digit should be a no-op in letters: " + user.summary()
    )


def scenario_t9_symbols_shortcut(user: User) -> None:
    switch_keypad(user, "t9")
    user.key("1")
    assert user.state["layer"] == "symbols", (
        "physical 1 in T9 letters should open symbols: " + user.summary()
    )
    assert user.state["preedit"] == ""
    hints = [cell["hint"] for cell in user.cells() if cell["kind"] == "function"]
    assert "中英" not in hints and "大小写" not in hints, (
        "symbols layer should not duplicate mode/case controls: " + user.summary()
    )
    assert hints.count("字母") == 1 and hints.count("数字") == 1, (
        "symbols layer should keep one return-to-letters and one digits control: "
        + user.summary()
    )


def scenario_digit_layer_direct(user: User) -> None:
    switch_keypad(user, "t9")
    user.activate(
        lambda cell: cell["kind"] == "function" and cell["hint"] == "数字",
        "digits layer",
    )
    controls = [cell for cell in user.cells() if cell["kind"] == "function"]
    hints = [cell["hint"] for cell in controls]
    assert "中英" not in hints and "大小写" not in hints, (
        "digits layer should not show mode/case controls that only affect letters: "
        + user.summary()
    )
    assert hints.count("字母") == 1, (
        "digits layer should have exactly one letters-return control: "
        + user.summary()
    )
    for digit in "2026":
        user.key(digit)
    assert user.state["committed"] == "2026", (
        "digits should commit directly on digit layer: " + user.summary()
    )
    assert user.state["preedit"] == ""


def scenario_wrong_candidate_backspace(user: User) -> None:
    switch_keypad(user, "t9")
    for digit in "64":
        user.key(digit)
    wrong = next(
        (
            cell
            for cell in user.cells()
            if cell["kind"] == "candidate"
            and len(cell["label"]) == 1
            and cell["label"] != "你"
        ),
        None,
    )
    assert wrong is not None, (
        "expected a wrong single-character candidate for 64: " + user.summary()
    )
    user.navigate(wrong["cell"])
    user.enter()
    assert user.state["committed"] == wrong["label"], (
        f"wrong candidate did not commit: {user.summary()}"
    )
    assert user.state["preedit"] == ""

    backspace = user.find(
        lambda cell: cell["kind"] == "function" and cell["hint"] == "退格",
        "backspace bubble after commit",
    )
    arrows_before = user.arrows
    user.navigate(backspace["cell"])
    spent = user.arrows - arrows_before
    assert spent <= 1, (
        f"backspace should be one arrow away after a wrong candidate, took {spent}: "
        + user.summary()
    )
    user.trace.append(
        f"undo wrong candidate {wrong['label']!r} with backspace ({spent} arrow)"
    )
    user.enter()
    assert user.state["committed"] == "", (
        "backspace should remove the wrong single character: " + user.summary()
    )

    for digit in "64":
        user.key(digit)
    assert pick_candidate(user, "你"), (
        "could not retype and pick 你 after undo: " + user.summary()
    )
    assert user.state["committed"] == "你", (
        "retyped candidate should commit 你: " + user.summary()
    )


def scenario_t9_long_chinese(user: User) -> None:
    switch_keypad(user, "t9")
    type_target(user, "明天会下雨吗")


def scenario_t9_english_no_predictions(user: User) -> None:
    switch_keypad(user, "t9")
    type_target(user, "hello there", proactive=False)


def scenario_t9_rare_candidate_reachable(user: User) -> None:
    switch_keypad(user, "t9")
    for digit in "64":
        user.key(digit)
    rare = lambda cell: cell["kind"] == "candidate" and cell["label"] == "伱"
    while not user.visible(rare, "candidate 伱"):
        assert reveal_more(user), (
            "rare candidate 伱 should stay reachable through expand/full page: "
            + user.summary()
        )
    user.activate(rare, "rare candidate 伱")
    assert user.state["committed"] == "伱", (
        "selecting a demoted rare candidate should commit its label: " + user.summary()
    )


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    run: Callable[[User], None]


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "t9-chinese",
        "T9 中文：物理数字键输入长句",
        scenario_t9_chinese_news,
    ),
    Scenario(
        "t9-english",
        "T9 英文：物理 0 空格与选词",
        scenario_t9_english_space,
    ),
    Scenario(
        "t9-fumble",
        "T9 中文：误按数字后用退格气泡撤销",
        scenario_t9_fumble_undo,
    ),
    Scenario(
        "t9-mixed",
        "T9 中英混合 + 数字直输",
        scenario_t9_mixed_digits,
    ),
    Scenario(
        "full26-digit",
        "26 键误按物理数字键不改变输入",
        scenario_full26_digit_noop,
    ),
    Scenario(
        "t9-symbols",
        "T9 物理 1 进入符号层",
        scenario_t9_symbols_shortcut,
    ),
    Scenario(
        "digit-layer",
        "数字层物理 0–9 直输",
        scenario_digit_layer_direct,
    ),
    Scenario(
        "wrong-candidate",
        "误选候选后一步方向键退格恢复",
        scenario_wrong_candidate_backspace,
    ),
    Scenario(
        "t9-long",
        "T9 中文长句",
        scenario_t9_long_chinese,
    ),
    Scenario(
        "t9-english-no-pred",
        "T9 英文关闭联想仍可输入",
        scenario_t9_english_no_predictions,
    ),
    Scenario(
        "t9-rare",
        "T9 展开/全页可达生僻候选 伱",
        scenario_t9_rare_candidate_reachable,
    ),
)

SCENARIOS_BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}


def _target_runner(target: str, keypad: str) -> Callable[[User], None]:
    def run(user: User) -> None:
        if keypad == "t9":
            switch_keypad(user, "t9")
        type_target(user, target)
        if keypad == "t9":
            assert user.digit_keys > 0, (
                f"T9 target {target!r} should use physical digit keys"
            )

    return run


def load_target_scenarios(path: Path) -> list[Scenario]:
    """Turn TSV target rows into 26-key and T9 user-view scenarios."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read corpus {path}: {exc}") from exc
    scenarios: list[Scenario] = []
    index = 0
    for lineno, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        target = parts[0].strip()
        tag = parts[1].strip() if len(parts) > 1 else ""
        if not target:
            raise ValueError(f"{path}:{lineno}: empty target")
        index += 1
        suffix = f"（{tag}）" if tag else ""
        for keypad, label in (("full", "26 键"), ("t9", "九键数字键")):
            scenarios.append(
                Scenario(
                    f"title-{index:02d}-{keypad}",
                    f"{label}{suffix}：{target}",
                    _target_runner(target, keypad),
                )
            )
    if not scenarios:
        raise ValueError(f"{path}: no target rows")
    return scenarios


# ---------------------------------------------------------------------------
# isolated runtime


@dataclass(frozen=True)
class Models:
    pinyin: PinyinLetterModel
    context: ContextModel
    candidate_context: CandidateContext
    english: EnglishLexicon

    @classmethod
    def load(cls) -> "Models":
        return cls(
            pinyin=PinyinLetterModel.from_dict(),
            context=ContextModel.load(),
            candidate_context=CandidateContext.shared(),
            english=EnglishLexicon.from_data(),
        )


@contextmanager
def open_view(models: Models, *, max_keys: int = DEFAULT_MAX_KEYS) -> Iterator[User]:
    """One fresh isolated RIME user dir and a history-free completion store."""
    user_dir = isolated_user_proto()
    bridge: RimeBridge | None = None
    sid: int | None = None
    try:
        # Keep RIME's logger out of the throw-away user root: on Windows the
        # logger may keep its log handle open, which would leave an otherwise
        # empty temp directory behind after cleanup.
        bridge = RimeBridge(user_data_dir=user_dir)
        sid = bridge.create_session()
        provider = PhraseSuggestions(
            CompletionStore(history_path=None, load_history=False)
        )
        session = Session(
            services={
                Mode.CHINESE: ModeServices(
                    backend=RimeBackend(
                        bridge, sid, candidate_context=models.candidate_context
                    ),
                    scoring=PinyinScoring(models.pinyin, models.context),
                    provider=provider,
                ),
                Mode.ENGLISH: ModeServices(
                    backend=EnglishBackend(models.english),
                    scoring=EnglishScoring(models.english),
                    provider=NullSuggestions(),
                ),
            }
        )
        yield User(ViewConnection(session), max_keys=max_keys)
    finally:
        try:
            if bridge is not None and sid is not None:
                bridge.destroy_session(sid)
        finally:
            try:
                if bridge is not None:
                    bridge.finalize()
            finally:
                shutil.rmtree(user_dir.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# runner and report


@dataclass
class ScenarioResult:
    name: str
    title: str
    ok: bool
    keys: int
    arrows: int
    digit_keys: int
    notes: list[str]
    trace: list[str]
    error: str | None
    final: dict

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "ok": self.ok,
            "keys": self.keys,
            "arrows": self.arrows,
            "digit_keys": self.digit_keys,
            "notes": list(self.notes),
            "trace": list(self.trace),
            "error": self.error,
            "final": dict(self.final),
        }


def _final_summary(state: dict) -> dict:
    return {
        key: state.get(key)
        for key in ("committed", "preedit", "mode", "layer", "keypad", "focus", "fullpage")
    }


def run_scenario(
    scenario: Scenario, make_user: Callable[[], AbstractContextManager[User]]
) -> ScenarioResult:
    user: User | None = None
    error: str | None = None
    try:
        with make_user() as user:
            scenario.run(user)
    except Exception as exc:  # report every failure as a failed scenario
        error = f"{type(exc).__name__}: {exc}"
    ok = error is None
    return ScenarioResult(
        name=scenario.name,
        title=scenario.title,
        ok=ok,
        keys=user.keys if user is not None else 0,
        arrows=user.arrows if user is not None else 0,
        digit_keys=user.digit_keys if user is not None else 0,
        notes=list(user.notes) if user is not None else [],
        trace=list(user.trace) if user is not None else [],
        error=error,
        final=_final_summary(user.state) if user is not None else {},
    )


def print_report(results: Sequence[ScenarioResult], stream=sys.stdout) -> None:
    for result in results:
        status = "PASS" if result.ok else "FAIL"
        counts = (
            f"keys={result.keys} arrows={result.arrows} "
            f"digit_keys={result.digit_keys}"
        )
        print(f"[{status}] {result.name}: {result.title} ({counts})", file=stream)
        if result.notes:
            print("       notes: " + "; ".join(result.notes), file=stream)
        if not result.ok:
            print(f"       error: {result.error}", file=stream)
            if result.trace:
                print("       trace:", file=stream)
                for item in result.trace:
                    print(f"         - {item}", file=stream)
            if result.final:
                print(f"       final: {result.final}", file=stream)
    passed = sum(1 for result in results if result.ok)
    print(
        f"TOTAL {passed}/{len(results)} passed | "
        f"keys={sum(r.keys for r in results)} "
        f"arrows={sum(r.arrows for r in results)} "
        f"digit_keys={sum(r.digit_keys for r in results)}",
        file=stream,
    )


def report_dict(results: Sequence[ScenarioResult]) -> dict:
    summary = {
        "total": len(results),
        "passed": sum(1 for result in results if result.ok),
        "keys": sum(result.keys for result in results),
        "arrows": sum(result.arrows for result in results),
        "digit_keys": sum(result.digit_keys for result in results),
    }
    return {
        "ok": summary["passed"] == summary["total"],
        "summary": summary,
        "scenarios": [result.as_dict() for result in results],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run user-view interaction scenarios over the public snapshot."
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="NAME[,NAME]",
        help="run only the named scenario(s); repeatable/comma-separated",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        metavar="TSV",
        help=(
            "run target rows from TSV in both 26-key and nine-key layouts "
            "instead of the built-in scenarios"
        ),
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        help="also write the structured report to PATH",
    )
    parser.add_argument(
        "--max-keys",
        type=int,
        default=DEFAULT_MAX_KEYS,
        help=f"per-scenario key budget (default {DEFAULT_MAX_KEYS})",
    )
    args = parser.parse_args(argv)
    if args.max_keys <= 0:
        parser.error("--max-keys must be positive")

    if args.corpus is not None:
        try:
            available = load_target_scenarios(args.corpus)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        available = list(SCENARIOS)

    wanted = [
        name.strip()
        for item in args.only
        for name in item.split(",")
        if name.strip()
    ]
    by_name = {scenario.name: scenario for scenario in available}
    unknown = [name for name in wanted if name not in by_name]
    if unknown:
        parser.error(
            f"unknown scenario(s): {', '.join(unknown)}; "
            f"choose from {', '.join(by_name)}"
        )
    selected = [
        scenario
        for scenario in available
        if not wanted or scenario.name in set(wanted)
    ]

    models = Models.load()

    def make_user():
        return open_view(models, max_keys=args.max_keys)

    results = [run_scenario(scenario, make_user) for scenario in selected]
    print_report(results)
    if args.json:
        path = Path(args.json)
        path.write_text(
            json.dumps(report_dict(results), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if all(result.ok for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
