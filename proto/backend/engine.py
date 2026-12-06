"""Input state machine for the 5-key bubble keyboard.

Physical input is only ``up/down/left/right/enter``. Everything else is a
bubble in the 8x5 grid:

* letters live on the grid,
* RIME candidates take over the best cells while composing,
* after a commit, RIME predictions become association bubbles,
* function keys (mode, shift, layer, backspace, space, newline) are soft
  anchored by positional priors rather than pinned to fixed cells.

The engine is deliberately synchronous. RIME calls are sub-millisecond and a
WebSocket connection is handled one message at a time, which keeps the ctypes
session single-threaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from layout import CELLS, Action, cell_index, fill_grid, neighbour
from rime_bridge import Context, RimeBridge
from rime_bridge import XK_BackSpace, XK_Page_Down, XK_Page_Up, XK_space
from pinyin_model import PinyinLetterModel

import math

RING_K = 4
REVEAL_STEPS = (4, 10, 16, 22)
HOME = cell_index(2, 4)

# Basic punctuation always available on the letter layer.
PUNCTUATION = [
    ("，", 0.06),
    ("。", 0.06),
    ("？", 0.025),
    ("！", 0.02),
    ("、", 0.015),
    ("：", 0.015),
    ("；", 0.012),
]

DIGIT_SYMBOLS = list("0123456789") + list("+-*/=.,:;()%$@#&")

SYMBOLS = list("，。？！、：；“”‘’（）《》【】…—·～￥") + list("+-*/=@#$%&_|\\<>~^`")

ENGLISH_FREQ = {
    "e": 12.7, "t": 9.1, "a": 8.2, "o": 7.5, "i": 7.0, "n": 6.7,
    "s": 6.3, "h": 6.1, "r": 6.0, "d": 4.3, "l": 4.0, "c": 2.8,
    "u": 2.8, "m": 2.4, "w": 2.4, "f": 2.2, "g": 2.0, "y": 2.0,
    "p": 1.9, "b": 1.5, "v": 1.0, "k": 0.8, "j": 0.15, "x": 0.15,
    "q": 0.10, "z": 0.07,
}


def _normalise(scores: dict[str, float], total: float) -> dict[str, float]:
    s = sum(scores.values())
    if s <= 0:
        return {k: 0.0 for k in scores}
    return {k: v / s * total for k, v in scores.items()}


@dataclass
class Event:
    kind: str
    text: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "text": self.text, "message": self.message}


class InputEngine:
    def __init__(
        self,
        bridge: RimeBridge,
        sid: int,
        model: PinyinLetterModel,
        home: int = HOME,
    ) -> None:
        self.bridge = bridge
        self.sid = sid
        self.model = model

        self.committed = ""
        self.preedit = ""
        self.mode = "chinese"  # chinese | english
        self.layer = "letters"  # letters | digits | symbols
        self.shift = False

        self.reveal = RING_K
        self.fullpage = False
        self.focus = home
        self._pre_fullpage_focus = home

        self.candidates: list = []
        self.predictions: list = []
        self.candidate_count = 0
        self.prediction_count = 0

        self._positions: dict[str, int] = {}
        self.cells: list[Action] = []
        self.last_event: Optional[Event] = None

        self._refresh()
        self._reflow()

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        ctx: Context = self.bridge.get_context(self.sid)
        self.preedit = ctx.preedit
        if ctx.preedit:
            self.candidates = list(ctx.candidates)
            self.predictions = []
        else:
            self.candidates = []
            self.predictions = list(ctx.candidates)
        self.candidate_count = len(self.candidates)
        self.prediction_count = len(self.predictions)

    @property
    def source(self) -> list:
        """Candidates while composing, predictions when idle."""
        return self.candidates if self.preedit else self.predictions

    def _visible_source(self) -> int:
        return min(len(self.source), self.reveal)

    # ------------------------------------------------------------------
    # action construction
    # ------------------------------------------------------------------

    def _letter_probs(self) -> dict[str, float]:
        if self.mode == "english":
            total = sum(ENGLISH_FREQ.values())
            probs = {ch: v / total for ch, v in ENGLISH_FREQ.items()}
            last = self.committed[-1:] if self.committed else ""
            if last in {" ", "\n", "", "。", "！", "？"}:
                # Sentence start: modest boost for common starters.
                for ch in "tiashw":
                    probs[ch] = probs.get(ch, 0.0) * 1.35
            return _normalise(probs, 0.85)
        # The continuation mass is 1 - P(word ends here). A complete word like
        # "zhonghua" leaves only a fraction for further letters, so its top
        # candidate outranks a speculative next letter and Enter commits.
        mass = max(0.08, 1.0 - self.model.stop_prob(self.preedit))
        return _normalise(self.model.next_probs(self.preedit), mass)

    def _source_actions(self, total_p: float) -> list[Action]:
        items = self.source
        n = min(len(items), self.reveal)
        if n <= 0:
            return []
        raw = {i: math.exp(-i / 2.6) for i in range(n)}
        norm = _normalise({str(i): v for i, v in raw.items()}, total_p)
        kind = "candidate" if self.preedit else "association"
        prefix = "cand" if self.preedit else "assoc"
        out: list[Action] = []
        for i in range(n):
            cand = items[i]
            text = cand.text
            if not text:
                continue
            hint = cand.comment or f"{i + 1}"
            out.append(
                Action(
                    id=f"{prefix}:{i}",
                    kind=kind,
                    label=text,
                    p=norm[str(i)],
                    value=text,
                    hint=hint,
                    index=i,
                )
            )
        return out

    def _function_actions(self) -> list[Action]:
        acts: list[Action] = []

        def add(name: str, label: str, p: float, prior=None, essential=True, hint=""):
            acts.append(
                Action(
                    id=f"fn:{name}",
                    kind="function",
                    label=label,
                    p=p,
                    value=name,
                    prior=prior,
                    hint=hint,
                )
            )

        add("mode", "中" if self.mode == "chinese" else "英", 0.05, (0, 0), hint="中英")
        add("shift", "ABC" if self.shift else "abc", 0.03, (0, 1), hint="大小写")
        add("backspace", "⌫", 0.16 if self.preedit else 0.04, (0, 7), hint="退格")
        add("space", "空格", 0.14 if self.preedit else 0.05, (4, 3))
        add("enter", "换行", 0.03, (4, 7))
        if self.layer == "letters":
            add("digits", "123", 0.05, (4, 0), hint="数字")
            add("symbols", "#+=", 0.03, (4, 1), hint="符号")
        elif self.layer == "digits":
            add("letters", "abc", 0.06, (4, 0), hint="字母")
            add("symbols", "#+=", 0.03, (4, 1), hint="符号")
        else:
            add("letters", "abc", 0.06, (4, 0), hint="字母")
            add("digits", "123", 0.03, (4, 1), hint="数字")

        if self.preedit:
            add("cancel", "取消", 0.02, (2, 0))

        if self.fullpage:
            add("collapse", "收起", 0.12, (0, 2), hint="返回字母")
        else:
            src = self.source
            if self.reveal > RING_K:
                add("collapse", "收起", 0.06, (0, 2), hint="回到环")
            if len(src) > self.reveal:
                if self.reveal < REVEAL_STEPS[-1]:
                    step = next(s for s in REVEAL_STEPS if s > self.reveal)
                    add("expand", "展开", 0.15, None, hint=f"+{step - self.reveal} 候选")
                else:
                    add("fullpage", "全部", 0.12, None, hint="40 个")
        return acts

    def _letter_actions(self) -> list[Action]:
        probs = self._letter_probs()
        out: list[Action] = []
        for ch in "abcdefghijklmnopqrstuvwxyz":
            label = ch.upper() if self.shift else ch
            out.append(
                Action(
                    id=f"letter:{ch}",
                    kind="letter",
                    label=label,
                    p=probs.get(ch, 0.0),
                    value=ch,
                )
            )
        return out

    def _digit_actions(self) -> list[Action]:
        out = []
        for i, ch in enumerate(DIGIT_SYMBOLS):
            # Digits first; symbols already in the string after 0-9.
            p = 0.55 if i < 10 else 0.12
            out.append(
                Action(
                    id=f"dig:{ch}",
                    kind="digit" if i < 10 else "symbol",
                    label=ch,
                    p=p,
                    value=ch,
                )
            )
        return out

    def _symbol_actions(self) -> list[Action]:
        out = []
        for ch in SYMBOLS:
            out.append(
                Action(id=f"sym:{ch}", kind="symbol", label=ch, p=0.06, value=ch)
            )
        return out

    def _punctuation_actions(self) -> list[Action]:
        out = []
        for ch, p in PUNCTUATION:
            out.append(
                Action(id=f"punct:{ch}", kind="symbol", label=ch, p=p, value=ch)
            )
        return out

    def _build_actions(self) -> list[Action]:
        functions = self._function_actions()

        if self.fullpage:
            return []

        if self.layer == "letters":
            letters = self._letter_actions()
            punctuation = self._punctuation_actions()
            total = 0.92
        elif self.layer == "digits":
            letters = self._digit_actions()
            punctuation = []
            total = 0.80
        else:
            letters = self._symbol_actions()
            punctuation = []
            total = 0.50

        # Revealed candidates/associations are an explicit user request, so they
        # reserve cells. The layer's own keys (26 letters / digits / symbols)
        # come next, so the ring keeps every letter reachable; punctuation only
        # fills what is left.
        source = self._source_actions(total)
        essential = functions + source
        room = max(0, CELLS - len(essential))
        letters.sort(key=lambda a: a.p, reverse=True)
        primary = letters[:room]
        left = room - len(primary)
        secondary = sorted(punctuation, key=lambda a: a.p, reverse=True)[:left]
        return essential + primary + secondary

    def _fullpage_actions(self) -> list[Action]:
        src = self.source
        kind = "candidate" if self.preedit else "association"
        prefix = "cand" if self.preedit else "assoc"
        nav = Action(
            id="fn:collapse",
            kind="function",
            label="收起",
            p=1.0,
            value="collapse",
            hint="返回",
        )
        page = Action(
            id="fn:page_next",
            kind="function",
            label="下一页",
            p=0.9,
            value="page_next",
            hint="PageDown",
        )
        pool: list[Action] = []
        for i, cand in enumerate(src[: 38 if len(src) > 38 else 39]):
            pool.append(
                Action(
                    id=f"{prefix}:{i}",
                    kind=kind,
                    label=cand.text,
                    p=1.0 / (i + 1),
                    value=cand.text,
                    hint=cand.comment or f"{i + 1}",
                    index=i,
                )
            )
        pool.append(nav)
        if len(src) > 39:
            pool = pool[:-1] + [page, nav] if len(pool) >= 39 else pool + [page]
        while len(pool) < CELLS:
            pool.append(
                Action(
                    id=f"inert:full:{len(pool)}",
                    kind="inert",
                    label="",
                    inert=True,
                )
            )
        return pool[:CELLS]

    # ------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------

    def _reflow(self) -> None:
        previous = self._positions
        if self.fullpage:
            self.cells = self._fullpage_actions()
            self.focus = min(self.focus, CELLS - 1)
        else:
            self.cells = fill_grid(self._build_actions(), self.focus, previous)
        self._positions = {a.id: i for i, a in enumerate(self.cells) if not a.inert}

    # ------------------------------------------------------------------
    # key handling
    # ------------------------------------------------------------------

    def key(self, name: str) -> None:
        self.last_event = None
        if name in ("up", "down", "left", "right"):
            self.focus = neighbour(self.focus, name)
            return
        if name == "enter":
            self._activate()
            return
        if name == "escape":
            self._run_function("cancel")
            return
        if name == "backspace":
            self._run_function("backspace")
            return
        if name == "space":
            self._run_function("space")
            return
        raise ValueError(f"unknown key: {name}")

    def click(self, cell: int) -> None:
        """Mouse/touch: focus the cell and activate it."""
        self.last_event = None
        if 0 <= cell < CELLS:
            self.focus = cell
            self._activate()

    def _activate(self) -> None:
        action = self.cells[self.focus]
        self.last_event = None
        if action.inert:
            return
        if action.kind in ("candidate", "association"):
            self._select(action.index)
        elif action.kind == "letter":
            self._type_letter(action.value)
        elif action.kind in ("digit", "symbol"):
            self._insert(action.value)
        elif action.kind == "function":
            self._run_function(action.value)
        else:
            return
        self._refresh()
        self._reflow()

    # ------------------------------------------------------------------
    # primitive actions
    # ------------------------------------------------------------------

    def _commit_preedit(self) -> None:
        if not self.preedit:
            return
        self.bridge.commit_composition(self.sid)
        text = self.bridge.get_commit(self.sid)
        if text:
            self.committed += text
        self._refresh()

    def _type_letter(self, ch: str) -> None:
        # A new letter changes the candidate set; collapse back to the ring so
        # all 26 letter bubbles stay reachable.
        self.reveal = RING_K
        self.fullpage = False
        if self.mode == "english":
            self.committed += ch.upper() if self.shift else ch
            self._refresh()
            return
        self.bridge.process_key(self.sid, ord(ch.lower()))
        commit = self.bridge.get_commit(self.sid)
        if commit:
            self.committed += commit
        self._refresh()

    def _insert(self, text: str) -> None:
        self._commit_preedit()
        self.committed += text
        self.reveal = RING_K
        self.fullpage = False
        self._refresh()

    def _select(self, index: int) -> None:
        if index < 0 or index >= len(self.source):
            return
        if self.bridge.select_candidate(self.sid, index):
            text = self.bridge.get_commit(self.sid)
            if text:
                self.committed += text
                self.last_event = Event("commit", text)
        self.reveal = RING_K
        self.fullpage = False
        self._refresh()

    def _run_function(self, name: str) -> None:
        if name == "mode":
            self._commit_preedit()
            self.mode = "english" if self.mode == "chinese" else "chinese"
            self.reveal = RING_K
            self.fullpage = False
        elif name == "shift":
            self.shift = not self.shift
        elif name == "backspace":
            if self.preedit:
                self.bridge.process_key(self.sid, XK_BackSpace)
                self._refresh()
            else:
                if self.committed:
                    self.committed = self.committed[:-1]
                self.bridge.clear_composition(self.sid)
                self._refresh()
        elif name == "space":
            if self.preedit:
                self.bridge.process_key(self.sid, XK_space)
                commit = self.bridge.get_commit(self.sid)
                if commit:
                    self.committed += commit
                    self.last_event = Event("commit", commit)
                self.reveal = RING_K
                self.fullpage = False
                self._refresh()
            else:
                self.committed += " "
        elif name == "enter":
            self._commit_preedit()
            self.committed += "\n"
            self.reveal = RING_K
            self.fullpage = False
        elif name == "digits":
            self.layer = "digits"
            self.reveal = RING_K
            self.fullpage = False
        elif name == "symbols":
            self.layer = "symbols"
            self.reveal = RING_K
            self.fullpage = False
        elif name == "letters":
            self.layer = "letters"
            self.reveal = RING_K
            self.fullpage = False
        elif name == "cancel":
            self.bridge.clear_composition(self.sid)
            self.reveal = RING_K
            self.fullpage = False
            self._refresh()
        elif name == "expand":
            step = next(s for s in REVEAL_STEPS if s > self.reveal)
            self.reveal = step
        elif name == "fullpage":
            self._pre_fullpage_focus = self.focus
            self.fullpage = True
            self.focus = 0
        elif name == "collapse":
            was_fullpage = self.fullpage
            self.fullpage = False
            self.reveal = RING_K
            if was_fullpage:
                self.focus = self._pre_fullpage_focus
        elif name == "page_next":
            self.bridge.process_key(self.sid, XK_Page_Down)
            self._refresh()
            self.fullpage = True
            self.focus = 0
        elif name == "page_prev":
            self.bridge.process_key(self.sid, XK_Page_Up)
            self._refresh()
            self.fullpage = True
            self.focus = 0

    # ------------------------------------------------------------------
    # serialisation
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        cells = []
        for i, action in enumerate(self.cells):
            item = action.to_dict()
            item["cell"] = i
            cells.append(item)
        return {
            "cells": cells,
            "focus": self.focus,
            "committed": self.committed,
            "preedit": self.preedit,
            "mode": self.mode,
            "layer": self.layer,
            "shift": self.shift,
            "reveal": self.reveal,
            "fullpage": self.fullpage,
            "candidate_count": self.candidate_count,
            "prediction_count": self.prediction_count,
            "event": self.last_event.to_dict() if self.last_event else None,
        }
