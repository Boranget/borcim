"""Pure projection: ``State + Facts + Config -> 40 cells``.

This is the only producer of bubbles.  It never mutates state and never calls
the outside world; given the same three inputs it returns the same grid, which
is what makes the whole input path testable without RIME.

Sources compete for cells in a fixed order: function keys and completions are
essential, then (in the ring) revealed candidates/associations, then the
layer's keys by weight, then optional punctuation.  The layer's ``min_visible``
guarantees that a ring on the letters layer always holds all 26 letters.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .actions import (
    Action,
    ActionKind,
    Char,
    Function,
    Insert,
    KeyCode,
    Placement,
    Rule,
    Select,
    inert,
)
from .config import Config
from .facts import Facts, SuggestionSource
from .grid import CELLS
from .layers import KeyDef, LayerSpec
from .layout import Projection, layout
from .shortcuts import T9_FUNCTION_DIGITS
from .state import FullPage, Keypad, Layer, Mode, Ring, State


def project(state: State, facts: Facts, config: Config) -> Projection:
    if isinstance(state.view, FullPage):
        return _fullpage(state, facts, config)
    spec = config.layers[state.layer, state.keypad]
    preedit = bool(facts.composition.preedit)
    ring_k = config.ring_k(state.keypad)

    functions = _functions(state, facts, spec, config, preedit)
    completions = _completions(state, facts, spec)
    source = _source(state, facts, spec, config)

    if completions:
        labels = {action.label for action in completions}
        source = [action for action in source if action.label not in labels]

    essential = functions + completions
    if isinstance(state.view, Ring) and state.view.reveal == ring_k:
        room_for_source = CELLS - len(essential) - spec.min_visible
        source = source[: max(0, room_for_source)]
    essential += source

    keys = _keys(state, facts, spec)
    keys.sort(key=lambda action: action.weight, reverse=True)
    room = max(0, CELLS - len(essential))
    primary = keys[:room]
    room -= len(primary)

    optional = _optional(state, spec)
    optional.sort(key=lambda action: action.weight, reverse=True)
    actions = essential + primary + optional[:room]

    repeat = _repeat(state, actions)
    if repeat is not None:
        actions = [
            _focus_it(action) if action.id == repeat else action for action in actions
        ]

    # The grid is anchored where the last real keypress left it.  Arrow moves
    # only move the cursor, so the projection they trigger is identical and
    # bubbles do not jump; the next content command clears the anchor and the
    # cursor cell becomes the anchor again.
    anchor = state.focus if state.anchor is None else state.anchor
    # Stability is feedback: a layout computed from the old grid may itself
    # suggest a slightly different grid.  Settle before showing it, otherwise
    # the *next* keystroke would move bubbles even though nothing changed.
    previous = state.positions
    for _ in range(4):
        projection = layout(actions, anchor, previous, config)
        settled = dict(projection.placed)
        if settled == previous:
            break
        previous = settled
    return replace(projection, focus=state.focus)


def _focus_it(action: Action) -> Action:
    return replace(action, placement=replace(action.placement, focus=Rule.REQUIRE))


def _repeat(state: State, actions: list[Action]) -> str | None:
    if not isinstance(state.view, Ring) or not state.view.repeat:
        return None
    ids = {action.id for action in actions}
    if state.view.repeat in ids:
        return state.view.repeat
    # 展开 runs out of steps and becomes 全部; keep the cursor on the same
    # behaviour rather than dropping it onto a letter.
    if state.view.repeat == "fn:expand" and "fn:fullpage" in ids:
        return "fn:fullpage"
    return None


# ---------------------------------------------------------------------------
# functions
# ---------------------------------------------------------------------------

_LABELS = {
    "backspace": "⌫",
    "space": "空格",
    "enter": "换行",
    "cancel": "取消",
    "collapse": "收起",
    "fullpage": "全部",
    "digits": "123",
    "symbols": "#+=",
    "letters": "abc",
}
_HINTS = {
    "mode": "中英",
    "shift": "大小写",
    "keypad": "键盘",
    "backspace": "退格",
    "digits": "数字",
    "letters": "字母",
    "collapse": "回到环",
    "fullpage": "40 个",
}


def _functions(
    state: State,
    facts: Facts,
    spec: LayerSpec,
    config: Config,
    preedit: bool,
) -> list[Action]:
    source_len = len(facts.composition.source)
    out: list[Action] = []
    for definition in spec.functions:
        name = definition.name
        label = _LABELS.get(name, name)
        weight = 0.05
        ring_rule = Rule.ALLOW
        focus_rule = Rule.ALLOW

        if name == "mode":
            label = "中" if state.mode is Mode.CHINESE else "英"
        elif name == "shift":
            label = "ABC" if state.shift else "abc"
        elif name == "keypad":
            label = "26" if state.keypad is Keypad.T9 else "九键"
            weight = 0.06
        elif name == "backspace":
            focus_rule = Rule.FORBID
            has_text = state.buffer.cursor > 0
            if preedit:
                weight = 0.16
            elif state.layer is not Layer.LETTERS or has_text:
                # Deleting a mistyped character is the most likely recovery
                # after a commit too.  Keep the bubble one arrow away, but
                # never put Enter on it: the current candidate/letter keeps
                # the focus and only ring placement changes.
                weight = 0.16 if has_text else 0.04
                ring_rule = Rule.REQUIRE
            else:
                weight = 0.04
        elif name == "space":
            weight = 0.14 if preedit else 0.05
        elif name == "enter":
            weight = 0.03
        elif name == "cancel":
            if not preedit:
                continue
            weight = 0.02
        elif name == "collapse":
            if not isinstance(state.view, Ring) or state.view.reveal == config.ring_k(state.keypad):
                continue
            weight = 0.06
        elif name == "expand":
            if not _has_more(state, source_len, config):
                continue
            step = next(
                s for s in config.reveal_steps[state.keypad] if s > state.reveal
            )
            label = f"+{step - state.reveal} 候选"
            weight = 0.15
        elif name == "fullpage":
            if not _at_last_step(state, source_len, config):
                continue
            weight = 0.12
        elif name in ("digits", "symbols", "letters"):
            weight = 0.06 if name == "letters" else (0.05 if state.layer is Layer.LETTERS else 0.03)

        hint = _HINTS.get(name, "")
        if state.keypad is Keypad.T9 and state.layer is Layer.LETTERS:
            hint = T9_FUNCTION_DIGITS.get(name, hint)

        cell = definition.home if spec.fix_functions else None
        out.append(
            Action(
                id=f"fn:{name}",
                kind=ActionKind.FUNCTION,
                label=label,
                weight=weight,
                payload=Function(name),
                placement=Placement(
                    cell=cell,
                    focus=focus_rule,
                    home=definition.home,
                    ring=ring_rule,
                    keep=1.0,
                ),
                hint=hint,
            )
        )
    return out


def _has_more(state: State, source_len: int, config: Config) -> bool:
    steps = config.reveal_steps[state.keypad]
    return (
        isinstance(state.view, Ring)
        and state.view.reveal < steps[-1]
        and source_len > state.view.reveal
    )


def _at_last_step(state: State, source_len: int, config: Config) -> bool:
    steps = config.reveal_steps[state.keypad]
    return (
        isinstance(state.view, Ring)
        and state.view.reveal == steps[-1]
        and source_len > state.view.reveal
    )


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------


def _source(
    state: State,
    facts: Facts,
    spec: LayerSpec,
    config: Config,
) -> list[Action]:
    if not spec.sources:
        return []
    composition = facts.composition
    items = composition.source
    n = min(len(items), state.reveal)
    if n <= 0:
        return []

    raw = []
    for i in range(n):
        boost = facts.boosts[i] if i < len(facts.boosts) else 1.0
        raw.append(math.exp(-i / 2.6) * boost)
    total = sum(raw) or 1.0
    mass = config.source_mass.get(state.layer, 0.0)

    kind = ActionKind.CANDIDATE if composition.preedit else ActionKind.ASSOCIATION
    prefix = "cand" if composition.preedit else "assoc"
    out: list[Action] = []
    for i in range(n):
        text = items[i].text
        if not text:
            continue
        out.append(
            Action(
                id=f"{prefix}:{i}",
                kind=kind,
                label=text,
                weight=raw[i] / total * mass,
                payload=Select(i),
                placement=Placement(keep=1.0),
                hint=items[i].comment or str(i + 1),
            )
        )
    return out


def _completions(state: State, facts: Facts, spec: LayerSpec) -> list[Action]:
    if not spec.sources or facts.composition.preedit:
        return []
    out: list[Action] = []
    for i, suggestion in enumerate(facts.suggestions):
        is_ai = suggestion.source is SuggestionSource.AI
        out.append(
            Action(
                id=f"comp:{i}",
                kind=ActionKind.COMPLETION,
                label=suggestion.label,
                weight=suggestion.weight,
                payload=Insert(suggestion.text),
                placement=Placement(
                    focus=Rule.FORBID if (suggestion.starter or is_ai) else Rule.ALLOW,
                    ring=Rule.FORBID if is_ai else Rule.ALLOW,
                    keep=1.0,
                ),
                hint=suggestion.source.value,
            )
        )
    return out


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------


def _weight(key: KeyDef, facts: Facts, spec: LayerSpec) -> float:
    if key.kind is ActionKind.KEY:
        return sum(facts.letters.get(member, 0.0) for member in key.members)
    return spec.fixed_weights.get(key.code, 0.0)


def _key_action(key: KeyDef, weight: float, prefix: str) -> Action:
    payload = KeyCode(key.code) if key.kind is ActionKind.KEY else Char(key.code)
    return Action(
        id=f"{prefix}:{key.code}",
        kind=key.kind,
        label=key.label,
        weight=weight,
        payload=payload,
        placement=Placement(cell=key.cell, home=key.home, keep=0.0),
        hint=key.hint,
    )


_PREFIX = {
    Layer.LETTERS: "letter",
    Layer.DIGITS: "dig",
    Layer.SYMBOLS: "sym",
}


def _keys(state: State, facts: Facts, spec: LayerSpec) -> list[Action]:
    prefix = _PREFIX[spec.layer]
    out = []
    for key in spec.keys:
        action = _key_action(key, _weight(key, facts, spec), prefix)
        if key.kind is ActionKind.KEY and state.shift:
            action = _relabel(action, key.label.upper())
        out.append(action)
    return out


def _optional(state: State, spec: LayerSpec) -> list[Action]:
    return [
        _key_action(key, spec.fixed_weights.get(key.code, 0.0), "punct")
        for key in spec.optional
    ]


def _relabel(action: Action, label: str) -> Action:
    return replace(action, label=label)


# ---------------------------------------------------------------------------
# full page
# ---------------------------------------------------------------------------


def _fullpage(state: State, facts: Facts, config: Config) -> Projection:
    composition = facts.composition
    cells: list[Action | None] = [None] * CELLS
    cells[0] = Action(
        id="fn:collapse",
        kind=ActionKind.FUNCTION,
        label="收起",
        weight=1.0,
        payload=Function("collapse"),
        placement=Placement(focus=Rule.REQUIRE, keep=0.0),
        hint="返回",
    )
    if not composition.last_page:
        cells[1] = Action(
            id="fn:page_next",
            kind=ActionKind.FUNCTION,
            label="下一页",
            weight=0.9,
            payload=Function("page_next"),
            placement=Placement(home=1, keep=0.0),
            hint="PageDown",
        )
    if composition.page_no > 0:
        cells[8] = Action(
            id="fn:page_prev",
            kind=ActionKind.FUNCTION,
            label="上一页",
            weight=0.9,
            payload=Function("page_prev"),
            placement=Placement(home=8, keep=0.0),
            hint="PageUp",
        )

    slots = [cell for cell, action in enumerate(cells) if action is None]
    kind = ActionKind.CANDIDATE if composition.preedit else ActionKind.ASSOCIATION
    prefix = "cand" if composition.preedit else "assoc"
    for offset, candidate in enumerate(composition.source[: len(slots)]):
        cells[slots[offset]] = Action(
            id=f"{prefix}:{offset}",
            kind=kind,
            label=candidate.text,
            weight=1.0 / (offset + 1),
            payload=Select(offset),
            placement=Placement(keep=0.0),
            hint=candidate.comment or str(offset + 1),
        )

    for cell in range(CELLS):
        if cells[cell] is None:
            cells[cell] = inert(cell)

    final = tuple(cells)  # type: ignore[arg-type]
    placed = tuple(
        (action.id, cell) for cell, action in enumerate(final) if not action.inert
    )
    return Projection(cells=final, focus=state.focus, placed=placed)
