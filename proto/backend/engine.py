"""Input state machine for the 5-key bubble keyboard.

Physical input is only ``up/down/left/right/enter``. Everything else is a
bubble in the 8x5 grid:

* letters live on the grid,
* RIME candidates take over the best cells while composing,
* after a commit, RIME predictions become association bubbles,
* function keys (mode, shift, layer, backspace, space, newline) are soft
  anchored by positional priors rather than pinned to fixed cells,
* the number layer is the exception: its digits are a fixed phone keypad.

The engine is deliberately synchronous. RIME calls are sub-millisecond and a
WebSocket connection is handled one message at a time, which keeps the ctypes
session single-threaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import context_model
from layout import CELLS, Action, cell_index, fill_grid, neighbour
from rime_bridge import Context, RimeBridge
from rime_bridge import XK_BackSpace, XK_Page_Down, XK_Page_Up, XK_space
from pinyin_model import PinyinLetterModel
from phrases import CompletionStore, Suggestion

import math

RING_K = 4
REVEAL_STEPS = (4, 10, 16, 22)
HOME = cell_index(2, 4)
COMPLETION_K = 3
# 40 cells = 收起 + 下一页 + 上一页 + 37 candidates.  ``menu/page_size`` in
# proto/config/*.custom.yaml must stay at this value, otherwise paging through
# RIME's menu skips the candidates that did not fit on the page.
FULLPAGE_CANDIDATES = 37

# Function keys whose next press is usually "the same key again": deleting a
# run of characters, revealing more candidates.  After one press they are
# pinned to the focus cell so Enter can repeat them without an arrow.
STICKY_FUNCTIONS = {"backspace", "expand"}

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

# The number layer is a phone keypad: 1-9 in a 3x3 block with 0 underneath,
# and a fixed arithmetic/punctuation block around it.  Every key keeps its cell
# through every reflow so a user who knows where 5 is does not have to read the
# grid; the symbol layer keeps its soft layout because there every key is
# equally likely and ⌫ is more useful next to the focus.
DIGIT_CELLS = {
    "1": (0, 2), "2": (0, 3), "3": (0, 4),
    "4": (1, 2), "5": (1, 3), "6": (1, 4),
    "7": (2, 2), "8": (2, 3), "9": (2, 4),
    "0": (3, 3),
    "+": (0, 5), "-": (0, 6), "*": (0, 7),
    "/": (1, 5), "=": (1, 6), "%": (1, 7),
    ".": (2, 5), ",": (2, 6), ":": (2, 7),
    ";": (3, 0), "$": (3, 4), "@": (3, 5), "#": (3, 6), "&": (3, 7),
    "(": (4, 2), ")": (4, 4),
}
DIGIT_FOCUS = cell_index(1, 3)  # the 5 key
DIGIT_BACKSPACE = cell_index(1, 1)  # left of 4, two arrows from 5

SYMBOLS = list("，。？！、：；“”‘’（）《》【】…—·～￥") + list("+-*/=@#$%&_|\\<>~^`")

# Where each symbol prefers to sit on the symbol layer.  All symbols have the
# same probability, so without a prior they follow the focus and the whole grid
# reshuffles on every punctuation press.  These cells avoid the function keys'
# homes; the list wraps, so the few symbols that do not fit still get a prior.
SYMBOL_PRIOR_CELLS = [
    (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
    (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
    (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7),
    (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7),
    (4, 2), (4, 4), (4, 5), (4, 6),
]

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
        store: Optional[CompletionStore] = None,
        home: int = HOME,
        text: str = "",
        cursor: Optional[int] = None,
    ) -> None:
        self.bridge = bridge
        self.sid = sid
        self.model = model
        self.store = store
        # P(first letter | previous characters); a no-op until a corpus has
        # been built with proto/tools/build_context_model.py.
        self.context = context_model.shared()

        # The host text field, not just this session: Android passes the text
        # around the caret via InputConnection, so completion works on the
        # whole sentence rather than on the words typed here.
        self.committed = text
        self.cursor = len(text) if cursor is None else max(0, min(len(text), cursor))
        self.completions: list[Suggestion] = []
        # Async model suggestions are only shown while the context they were
        # generated for is still the current one.
        self._ai_key: Optional[tuple[str, str]] = None
        self._ai_suggestions: list[Suggestion] = []

        self.preedit = ""
        self.mode = "chinese"  # chinese | english
        self.layer = "letters"  # letters | digits | symbols
        self.shift = False

        self.reveal = RING_K
        self.fullpage = False
        self.focus = home
        self._pre_fullpage_focus = home
        self._sticky_action: Optional[str] = None

        self.candidates: list = []
        self.predictions: list = []
        self.candidate_count = 0
        self.prediction_count = 0
        # RIME's menu position, so the full-page view knows whether 上一页 /
        # 下一页 exist instead of guessing from the candidate count.
        self.page_no = 0
        self.is_last_page = True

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
        self.page_no = ctx.page_no
        self.is_last_page = ctx.is_last_page
        if ctx.preedit:
            self.candidates = list(ctx.candidates)
            self.predictions = []
        else:
            self.candidates = []
            self.predictions = list(ctx.candidates)
        self.candidate_count = len(self.candidates)
        self.prediction_count = len(self.predictions)
        self.completions = self._suggest_completions()

    def set_context(self, text: str, cursor: Optional[int] = None) -> None:
        """Replace the host text field (used by the Android IME bridge)."""
        self.committed = text
        self.cursor = len(text) if cursor is None else max(0, min(len(text), cursor))
        self._refresh()
        self._reflow()

    def _suggest_completions(self) -> list[Suggestion]:
        if self.preedit or self.mode != "chinese" or self.layer != "letters":
            return []
        before = self.committed[: self.cursor]
        after = self.committed[self.cursor :]
        base = self.store.suggest(before, after, COMPLETION_K) if self.store else []
        if self._ai_key == (before, after):
            seen = {s.text for s in base}
            for suggestion in self._ai_suggestions:
                if len(base) >= COMPLETION_K:
                    break
                if suggestion.text in seen:
                    continue
                base.append(suggestion)
                seen.add(suggestion.text)
        return base[:COMPLETION_K]

    def set_ai_suggestions(
        self, before: str, after: str, items: list[Suggestion]
    ) -> None:
        """Install async model results for the context they were made for."""
        self._ai_key = (before, after)
        self._ai_suggestions = list(items)
        self.completions = self._suggest_completions()
        self._reflow()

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
        if not self.preedit:
            # Starting a new word: the text already committed selects the
            # initial (after 我, m for 们/明 is far more likely than s), and
            # RIME's word predictions give a second, weaker signal.  Without a
            # corpus model, fall back to the dictionary's syllable initials.
            before = self.committed[: self.cursor]
            probs = self.context.distribution(before)
            if probs is None:
                probs = self.model.start_probs()
            return _normalise(self._boost_predicted_initials(probs), 0.92)
        # The continuation mass is 1 - P(word ends here). A complete word like
        # "zhonghua" leaves only a fraction for further letters, so its top
        # candidate outranks a speculative next letter and Enter commits.
        mass = max(0.08, 1.0 - self.model.stop_prob(self.preedit))
        return _normalise(self.model.next_probs(self.preedit), mass)

    def _boost_predicted_initials(self, probs: dict[str, float]) -> dict[str, float]:
        """Nudge the first-letter distribution toward RIME's predicted words."""
        if not self.predictions:
            return probs
        boost: dict[str, float] = {}
        for i, cand in enumerate(self.predictions[:8]):
            initial = self.model.initial_of(cand.text)
            if initial:
                boost[initial] = boost.get(initial, 0.0) + math.exp(-i / 3.0)
        total = sum(boost.values())
        if total <= 0:
            return probs
        mixed = dict(probs)
        for ch, value in boost.items():
            mixed[ch] = mixed.get(ch, 0.0) + 0.45 * value / total
        return mixed

    def _context_boost(self, texts: list[str]) -> list[float]:
        """Per-candidate multiplier from P(first letter | context) / P(letter).

        RIME already orders candidates by frequency and pinyin match; what it
        cannot know is the sentence so far.  The corpus model knows which
        initials tend to follow the committed text, so a prediction that fits
        the context is pulled toward the focus.  Within one pinyin composition
        all candidates share an initial, so this mostly helps associations
        (after a commit) and only mildly nudges candidate bubbles.
        """
        if self.mode != "chinese":
            return [1.0] * len(texts)
        dist = self.context.distribution(self.committed[: self.cursor])
        if not dist:
            return [1.0] * len(texts)
        base = self.context.global_probs()
        out: list[float] = []
        for text in texts:
            initial = self.model.initial_of(text)
            prior = base.get(initial, 0.0) if initial else 0.0
            if not initial or prior <= 0 or initial not in dist:
                out.append(1.0)
                continue
            ratio = dist[initial] / prior
            out.append(max(0.6, min(2.0, ratio**0.35)))
        return out

    def _source_actions(self, total_p: float) -> list[Action]:
        items = self.source
        n = min(len(items), self.reveal)
        if n <= 0:
            return []
        raw = {i: math.exp(-i / 2.6) for i in range(n)}
        boost = self._context_boost([items[i].text for i in range(n)])
        if any(abs(b - 1.0) > 1e-6 for b in boost):
            raw = {i: value * boost[i] for i, value in raw.items()}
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

    def _completion_actions(self) -> list[Action]:
        out: list[Action] = []
        for i, suggestion in enumerate(self.completions):
            out.append(
                Action(
                    id=f"comp:{i}",
                    kind="completion",
                    label=suggestion.label,
                    p=suggestion.p,
                    value=suggestion.text,
                    hint=suggestion.source,
                    ring_ok=suggestion.source != "AI",
                )
            )
        return out

    def _function_actions(self) -> list[Action]:
        acts: list[Action] = []
        # Cells the keypad already owns.  A function key whose soft prior lands
        # on one of them keeps its prior but stays movable; fixing it would give
        # the layer two owners for the same cell (e.g. 收起 and 1).
        taken = {cell_index(*cell) for cell in DIGIT_CELLS.values()}

        def add(
            name: str,
            label: str,
            p: float,
            prior=None,
            essential=True,
            hint="",
            near=False,
            fixed=None,
        ):
            # On the keypad layer every function key also keeps its home, so a
            # digit press never moves anything the user is looking at.
            if fixed is None and self.layer == "digits" and prior is not None:
                cell = cell_index(*prior)
                if cell not in taken:
                    fixed = cell
            if fixed is not None:
                taken.add(fixed)
            acts.append(
                Action(
                    id=f"fn:{name}",
                    kind="function",
                    label=label,
                    p=p,
                    value=name,
                    prior=prior,
                    hint=hint,
                    near=near,
                    fixed=fixed,
                )
            )

        add("mode", "中" if self.mode == "chinese" else "英", 0.05, (0, 0), hint="中英")
        add("shift", "ABC" if self.shift else "abc", 0.03, (0, 1), hint="大小写")
        # On the number/symbol layers every key has the same probability, so
        # the ring is spent on equivalent digits.  Deleting a mistyped digit is
        # far more likely than a particular digit, so keep ⌫ one arrow away.
        # Its probability stays low: Enter must still insert a digit/symbol,
        # not delete one.
        add(
            "backspace",
            "⌫",
            0.16 if self.preedit else 0.04,
            (0, 7),
            hint="退格",
            near=self.layer != "letters" and not self.preedit,
            # On the keypad the ring belongs to 2/4/6/8, so ⌫ sits just beyond
            # 6 instead of competing for a cell it can never win.
            fixed=DIGIT_BACKSPACE if self.layer == "digits" else None,
        )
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
        if self.preedit:
            # Continuing the syllable is a one-arrow action even when three
            # candidates would otherwise take every cell in the ring.
            max(out, key=lambda a: a.p).near = True
        return out

    def _digit_actions(self) -> list[Action]:
        out = []
        for i, ch in enumerate(DIGIT_SYMBOLS):
            # Digits first; symbols already in the string after 0-9.
            p = 0.55 if i < 10 else 0.12
            cell = DIGIT_CELLS.get(ch)
            out.append(
                Action(
                    id=f"dig:{ch}",
                    kind="digit" if i < 10 else "symbol",
                    label=ch,
                    p=p,
                    value=ch,
                    fixed=cell_index(*cell) if cell else None,
                )
            )
        return out

    def _symbol_actions(self) -> list[Action]:
        out = []
        for i, ch in enumerate(SYMBOLS):
            out.append(
                Action(
                    id=f"sym:{ch}",
                    kind="symbol",
                    label=ch,
                    p=0.06,
                    value=ch,
                    prior=SYMBOL_PRIOR_CELLS[i % len(SYMBOL_PRIOR_CELLS)],
                )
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
        completions = self._completion_actions()
        source = self._source_actions(total)
        if completions:
            # RIME and the phrase library often propose the same word; the
            # contextual one is more confident, so do not show it twice.
            labels = {a.label for a in completions}
            source = [a for a in source if a.label not in labels]
        # In the ring, all 26 letters stay reachable: suggestions yield before
        # letters do.  An explicit 展开 means the user wants the suggestions,
        # so the cap does not apply there.
        if self.reveal == RING_K:
            max_source = max(0, CELLS - len(functions) - len(completions) - 26)
            source = source[:max_source]
        essential = functions + completions + source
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

        # The full page is a browse mode, so the way out must be cheap:
        #   0 收起 (focus, Enter)   1 下一页 (one arrow right)
        #   8 上一页 (one arrow down)
        # Candidates fill everything else.  ``menu/page_size`` is 37 so a whole
        # RIME page always fits in those 37 cells; a bigger page size would
        # silently skip the candidates that do not fit when 下一页 advances
        # RIME's own menu.
        cells: list[Optional[Action]] = [None] * CELLS
        cells[0] = Action(
            id="fn:collapse",
            kind="function",
            label="收起",
            p=1.0,
            value="collapse",
            hint="返回",
        )
        if not self.is_last_page:
            cells[1] = Action(
                id="fn:page_next",
                kind="function",
                label="下一页",
                p=0.9,
                value="page_next",
                hint="PageDown",
            )
        if self.page_no > 0:
            cells[8] = Action(
                id="fn:page_prev",
                kind="function",
                label="上一页",
                p=0.9,
                value="page_prev",
                hint="PageUp",
            )

        slots = [i for i, cell in enumerate(cells) if cell is None]
        for offset, cand in enumerate(src[: len(slots)]):
            cells[slots[offset]] = Action(
                id=f"{prefix}:{offset}",
                kind=kind,
                label=cand.text,
                p=1.0 / (offset + 1),
                value=cand.text,
                hint=cand.comment or f"{offset + 1}",
                index=offset,
            )
        for cell in slots[len(src) :]:
            cells[cell] = Action(id=f"inert:full:{cell}", kind="inert", label="", inert=True)
        return cells  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------

    def _reflow(self) -> None:
        previous = self._positions
        if self.fullpage:
            self.cells = self._fullpage_actions()
            self.focus = min(self.focus, CELLS - 1)
            self._sticky_action = None
        else:
            actions = self._build_actions()
            pin = self._sticky_action
            if pin and not any(a.id == pin for a in actions):
                # 展开 runs out of steps and becomes 全部; keep the focus on
                # the same behaviour instead of dropping it onto a letter.
                if pin == "fn:expand" and any(a.id == "fn:fullpage" for a in actions):
                    pin = "fn:fullpage"
                else:
                    pin = None
            self._sticky_action = pin
            self.cells = fill_grid(actions, self.focus, previous, pin=pin)
        self._positions = {a.id: i for i, a in enumerate(self.cells) if not a.inert}

    # ------------------------------------------------------------------
    # key handling
    # ------------------------------------------------------------------

    def key(self, name: str) -> None:
        self.last_event = None
        if name in ("up", "down", "left", "right"):
            # Moving away is an explicit choice to leave a repeatable key.
            self._sticky_action = None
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
        # A new activation decides for itself whether it stays pinned; the
        # previous sticky key only survives if it is the one pressed again.
        self._sticky_action = None
        if action.inert:
            return
        if action.kind in ("candidate", "association"):
            self._select(action.index)
        elif action.kind == "completion":
            self._accept_completion(action.value)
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

    def _insert_text(self, text: str) -> None:
        if not text:
            return
        self.committed = (
            self.committed[: self.cursor] + text + self.committed[self.cursor :]
        )
        self.cursor += len(text)

    def _commit_preedit(self) -> None:
        if not self.preedit:
            return
        self.bridge.commit_composition(self.sid)
        text = self.bridge.get_commit(self.sid)
        if text:
            self._insert_text(text)
        self._refresh()

    def _type_letter(self, ch: str) -> None:
        # A new letter changes the candidate set; collapse back to the ring so
        # all 26 letter bubbles stay reachable.
        self.reveal = RING_K
        self.fullpage = False
        if self.mode == "english":
            self._insert_text(ch.upper() if self.shift else ch)
            self._refresh()
            return
        self.bridge.process_key(self.sid, ord(ch.lower()))
        commit = self.bridge.get_commit(self.sid)
        if commit:
            self._insert_text(commit)
        self._refresh()

    def _insert(self, text: str) -> None:
        self._commit_preedit()
        if text in "\n。！？":
            # Learn the sentence before appending its terminator.
            self._record_sentence()
        self._insert_text(text)
        self.reveal = RING_K
        self.fullpage = False
        self._refresh()

    def _select(self, index: int) -> None:
        if index < 0 or index >= len(self.source):
            return
        if self.bridge.select_candidate(self.sid, index):
            text = self.bridge.get_commit(self.sid)
            if text:
                self._insert_text(text)
                self.last_event = Event("commit", text)
        self.reveal = RING_K
        self.fullpage = False
        self._refresh()

    def _accept_completion(self, text: str) -> None:
        self._insert_text(text)
        self._record_sentence()
        self.last_event = Event("complete", text)
        self.reveal = RING_K
        self.fullpage = False
        self._refresh()

    def _record_sentence(self) -> None:
        """Learn the sentence ending at the cursor, for next time."""
        if not self.store:
            return
        tail = self.committed[: self.cursor]
        for separator in ("\n", "。", "！", "？"):
            cut = tail.rfind(separator)
            if cut >= 0:
                tail = tail[cut + 1 :]
        tail = tail.strip()
        if 2 <= len(tail) <= 80:
            self.store.record(tail)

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
                if self.cursor > 0:
                    self.committed = (
                        self.committed[: self.cursor - 1] + self.committed[self.cursor :]
                    )
                    self.cursor -= 1
                self.bridge.clear_composition(self.sid)
                self._refresh()
        elif name == "space":
            if self.preedit:
                self.bridge.process_key(self.sid, XK_space)
                commit = self.bridge.get_commit(self.sid)
                if commit:
                    self._insert_text(commit)
                    self.last_event = Event("commit", commit)
                self.reveal = RING_K
                self.fullpage = False
                self._refresh()
            else:
                self._insert_text(" ")
        elif name == "enter":
            self._commit_preedit()
            self._record_sentence()
            self._insert_text("\n")
            self.reveal = RING_K
            self.fullpage = False
        elif name == "digits":
            self.layer = "digits"
            self.focus = DIGIT_FOCUS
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

        if name in STICKY_FUNCTIONS:
            if name == "backspace" and not self.preedit and self.cursor == 0:
                self._sticky_action = None
            else:
                self._sticky_action = f"fn:{name}"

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
            "cursor": self.cursor,
            "preedit": self.preedit,
            "mode": self.mode,
            "layer": self.layer,
            "shift": self.shift,
            "reveal": self.reveal,
            "fullpage": self.fullpage,
            "candidate_count": self.candidate_count,
            "prediction_count": self.prediction_count,
            "completion_count": len(self.completions),
            "event": self.last_event.to_dict() if self.last_event else None,
        }
