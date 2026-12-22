"""The only state transitions: command in, new state plus effects out.

``reduce`` is pure.  It never calls RIME, never touches the buffer's text
directly when the result depends on the composition backend; instead it returns
an ordered list of ``Effect`` values that ``Session`` executes.  That ordering
is what makes "commit the pre-edit, then insert the punctuation" a single
explicit sequence instead of an accident of which helper ran first.

The settle table is the one place that decides what happens to a live
composition when the mode or layer changes.  Every switch is listed; there is
no default that quietly leaves the pre-edit behind.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Union

from .actions import Action, ActionKind
from .config import Config
from .facts import Facts, Suggestion
from .grid import DIGIT_FOCUS, DIRECTIONS, neighbour
from .layout import Projection
from .shortcuts import digit_target
from .state import FullPage, Keypad, Layer, Mode, Ring, State, View
from .text import TERMINATORS, TextBuffer

_DIGIT_KEYS = frozenset("0123456789")


@dataclass(frozen=True)
class Key:
    name: str


@dataclass(frozen=True)
class Click:
    """A click by action id, so a re-layout cannot activate another bubble."""

    action: str


@dataclass(frozen=True)
class SetContext:
    text: str
    cursor: int | None = None


@dataclass(frozen=True)
class AiResult:
    """Async suggestions, valid only for the token they were made for."""

    token: int
    suggestions: tuple[Suggestion, ...]


Command = Union[Key, Click, SetContext, AiResult]


# ---------------------------------------------------------------------------
# effects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Press:
    """Send a key to the composition backend: an input code, backspace or space."""

    key: str
    code: str = ""
    # Uppercase intent is separate from the code: a nine-key digit has no case.
    shifted: bool = False


@dataclass(frozen=True)
class Commit:
    pass


@dataclass(frozen=True)
class Cancel:
    pass


@dataclass(frozen=True)
class Select:
    index: int


@dataclass(frozen=True)
class Insert:
    text: str


@dataclass(frozen=True)
class Delete:
    pass


@dataclass(frozen=True)
class Page:
    direction: int


@dataclass(frozen=True)
class Learn:
    pass


Effect = Union[Press, Commit, Cancel, Select, Insert, Delete, Page, Learn]


@dataclass(frozen=True)
class Event:
    kind: str
    text: str = ""


@dataclass(frozen=True)
class Plan:
    state: State
    effects: tuple[Effect, ...] = ()
    event: Event | None = None


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------


def reduce(
    state: State,
    facts: Facts,
    projection: Projection,
    command: Command,
    config: Config,
) -> Plan:
    # A physical digit key is only an alias for the projected bubble it names.
    # Reusing Click keeps focus, anchor reset and effect ordering identical to
    # Enter on that bubble; when the target is not projected the key is inert.
    if isinstance(command, Key) and command.name in _DIGIT_KEYS:
        target = digit_target(state, projection, command.name)
        if target is None:
            return Plan(state)
        return reduce(state, facts, projection, Click(target), config)

    plan = _reduce(state, facts, projection, command, config)
    if isinstance(command, Key) and command.name in DIRECTIONS:
        # Walking the grid must not reflow it.  The anchor introduced by the
        # move survives until the user actually does something (Enter, a click,
        # a layer switch ...), which then re-centres the layout on the cursor.
        return plan
    return Plan(
        replace(plan.state, anchor=None),
        plan.effects,
        plan.event,
    )


def _reduce(
    state: State,
    facts: Facts,
    projection: Projection,
    command: Command,
    config: Config,
) -> Plan:
    if isinstance(command, SetContext):
        freshest = replace(
            state,
            buffer=TextBuffer.at(command.text, command.cursor),
            view=Ring(config.ring_k(state.keypad), state.focus),
        )
        # The external text is the truth now; a live pre-edit belongs to the
        # old context and must not leak into the next projection.
        effects = (Cancel(),) if facts.composition.preedit else ()
        return Plan(freshest, effects)

    if isinstance(command, Click):
        cell = projection.find(command.action)
        if cell is None:
            # The grid moved since the click was produced; do not guess.
            return Plan(state)
        return activate(
            replace(state, view=_with_focus(state.view, cell)),
            facts,
            projection.cells[cell],
            config,
        )

    if isinstance(command, Key):
        name = command.name
        if name in DIRECTIONS:
            anchor = state.focus if state.anchor is None else state.anchor
            view = _with_focus(state.view, neighbour(state.focus, name))
            return Plan(replace(state, view=view, anchor=anchor))
        if name == "enter":
            return activate(state, facts, projection.focused(), config)
        if name == "escape":
            return _function(state, facts, "cancel", config)
        if name == "backspace":
            return _function(state, facts, "backspace", config)
        if name == "space":
            return _function(state, facts, "space", config)
        raise ValueError(f"unknown key: {name}")

    raise TypeError(f"unknown command: {command!r}")


def activate(state: State, facts: Facts, action: Action, config: Config) -> Plan:
    if action.inert:
        return Plan(state)
    ring = _collapse(state, config)
    kind = action.kind

    if kind in (ActionKind.CANDIDATE, ActionKind.ASSOCIATION):
        return Plan(replace(state, view=ring), (Select(action.payload.index),), Event("commit"))

    if kind is ActionKind.COMPLETION:
        text = action.payload.text
        return Plan(replace(state, view=ring), (Insert(text), Learn()), Event("complete", text))

    if kind is ActionKind.KEY:
        code = action.payload.code
        shifted = state.shift and state.mode is Mode.ENGLISH
        return Plan(replace(state, view=ring), (Press("key", code, shifted),))

    if kind in (ActionKind.DIGIT, ActionKind.SYMBOL):
        ch = action.payload.ch
        effects: list[Effect] = []
        if facts.composition.preedit:
            effects.append(Commit())
        if ch in TERMINATORS:
            effects.append(Learn())
        effects.append(Insert(ch))
        return Plan(replace(state, view=ring), tuple(effects))

    if kind is ActionKind.FUNCTION:
        return _function(state, facts, action.payload.name, config)

    return Plan(state)


def _function(state: State, facts: Facts, name: str, config: Config) -> Plan:
    preedit = bool(facts.composition.preedit)
    ring = _collapse(state, config)

    if name == "mode":
        mode = Mode.ENGLISH if state.mode is Mode.CHINESE else Mode.CHINESE
        effects = (Commit(),) if preedit else ()
        return Plan(replace(state, mode=mode, view=ring), effects)

    if name == "shift":
        return Plan(replace(state, shift=not state.shift, view=_collapse(state, config)))

    if name == "keypad":
        keypad = Keypad.T9 if state.keypad is Keypad.FULL else Keypad.FULL
        effects = (Commit(),) if preedit else ()
        return Plan(
            replace(
                state,
                keypad=keypad,
                view=Ring(config.ring_k(keypad), ring.focus),
            ),
            effects,
        )

    if name == "backspace":
        current = _current(state)
        if preedit:
            return Plan(
                replace(state, view=Ring(current.reveal, current.focus, "fn:backspace")),
                (Press("backspace"),),
            )
        if state.buffer.cursor > 0:
            return Plan(
                replace(state, view=Ring(current.reveal, current.focus, "fn:backspace")),
                (Delete(),),
            )
        return Plan(replace(state, view=Ring(current.reveal, current.focus)))

    if name == "space":
        if preedit:
            return Plan(replace(state, view=ring), (Press("space"),))
        return Plan(replace(state, view=ring), (Insert(" "),))

    if name == "enter":
        effects: list[Effect] = []
        if preedit:
            effects.append(Commit())
        effects.append(Learn())
        effects.append(Insert("\n"))
        return Plan(replace(state, view=ring), tuple(effects))

    if name in ("digits", "symbols", "letters"):
        layer = Layer(name)
        effects = (Commit(),) if preedit else ()
        focus = DIGIT_FOCUS if layer is Layer.DIGITS else ring.focus
        return Plan(
            replace(
                state,
                layer=layer,
                view=Ring(config.ring_k(state.keypad), focus),
            ),
            effects,
        )

    if name == "cancel":
        return Plan(replace(state, view=ring), (Cancel(),))

    if name == "expand":
        step = next(
            s for s in config.reveal_steps[state.keypad] if s > state.reveal
        )
        return Plan(replace(state, view=Ring(step, state.focus, "fn:expand")))

    if name == "fullpage":
        if isinstance(state.view, FullPage):
            return Plan(state)
        return Plan(
            replace(
                state,
                view=FullPage(page=facts.composition.page_no, focus=0, previous=ring),
            )
        )

    if name == "collapse":
        if isinstance(state.view, FullPage):
            return Plan(replace(state, view=state.view.previous))
        return Plan(replace(state, view=Ring(config.ring_k(state.keypad), state.focus)))

    if name == "page_next":
        view = state.view
        if not isinstance(view, FullPage):
            return Plan(state)
        return Plan(
            replace(state, view=FullPage(view.page + 1, 0, view.previous)),
            (Page(1),),
        )
    if name == "page_prev":
        view = state.view
        if not isinstance(view, FullPage):
            return Plan(state)
        return Plan(
            replace(state, view=FullPage(max(0, view.page - 1), 0, view.previous)),
            (Page(-1),),
        )

    raise ValueError(f"unknown function: {name}")


# ---------------------------------------------------------------------------
# view helpers
# ---------------------------------------------------------------------------


def _current(state: State) -> Ring:
    """The current ring, keeping its reveal step."""
    if isinstance(state.view, FullPage):
        return state.view.previous
    return state.view


def _collapse(state: State, config: Config) -> Ring:
    """The canonical small ring at the current focus."""
    return Ring(config.ring_k(state.keypad), state.focus)


def _with_focus(view: View, cell: int) -> View:
    if isinstance(view, FullPage):
        return FullPage(view.page, cell, view.previous)
    # The repeat key keeps its bubble while the cursor walks away: a move is an
    # explicit choice to Enter something else, not a reason to reflow the grid.
    return Ring(view.reveal, cell, view.repeat)
