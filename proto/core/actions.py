"""Actions, payloads and placement.

An action is one bubble.  ``payload`` says what pressing it does, ``placement``
says where it may go and how strongly it wants to stay there.  The five former
boolean flags (``fixed`` / ``pin`` / ``near`` / ``ring_ok`` / ``prior``) collapse
into one explicit policy: a hard ``cell``, a ``focus`` rule, a ``ring`` rule, a
soft ``home`` and a stability weight.

``weight`` is a layout weight, not a probability.  The grid lays bubbles out by
relative weight; every layer normalises its own mass and the numbers do not sum
to one across the page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Union


class ActionKind(str, Enum):
    KEY = "key"
    DIGIT = "digit"
    SYMBOL = "symbol"
    CANDIDATE = "candidate"
    ASSOCIATION = "association"
    COMPLETION = "completion"
    FUNCTION = "function"
    INERT = "inert"


class Rule(str, Enum):
    ALLOW = "allow"
    FORBID = "forbid"
    REQUIRE = "require"


@dataclass(frozen=True)
class KeyCode:
    """The uninterpreted input code a key sends to the composition backend.

    A full keypad sends one lowercase letter; a nine-key group sends its digit.
    The backend, not the domain, decides what the code means.
    """

    code: str


@dataclass(frozen=True)
class Char:
    """A literal digit or symbol key: inserts its character, no composition."""

    ch: str


@dataclass(frozen=True)
class Insert:
    text: str


@dataclass(frozen=True)
class Select:
    index: int


@dataclass(frozen=True)
class Function:
    name: str


Payload = Union[KeyCode, Char, Insert, Select, Function, None]


@dataclass(frozen=True)
class Placement:
    cell: int | None = None
    focus: Rule = Rule.ALLOW
    ring: Rule = Rule.ALLOW
    home: int | None = None
    keep: float = 1.0


@dataclass(frozen=True)
class Action:
    id: str
    kind: ActionKind
    label: str
    weight: float = 0.0
    payload: Payload = None
    placement: Placement = field(default_factory=Placement)
    hint: str = ""

    @property
    def inert(self) -> bool:
        return self.kind is ActionKind.INERT


def inert(index: int) -> Action:
    return Action(
        id=f"inert:{index}",
        kind=ActionKind.INERT,
        label="",
        placement=Placement(focus=Rule.FORBID, ring=Rule.FORBID, keep=0.0),
    )
