"""User input state.

``State`` holds exactly what the user has chosen: the text, the mode, layer and
keypad, the shift flag, and the view (ring or full page).  The 40 cells are *not*
state - they are a projection, rebuilt from ``State + Facts + Config`` every
time.
Two small projection-derived fields do remain: ``anchor`` (the cell the grid is
centred on, so pure cursor moves do not reflow it) and ``placed`` (the previous
placement, which layout stability reads).

Two view shapes make illegal combinations unrepresentable.  A ring has a reveal
step and a focus.  A full page remembers the ring it came from, so collapsing
restores that ring - reveal, focus, and repeat key - instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from .grid import HOME
from .text import TextBuffer

class Mode(str, Enum):
    CHINESE = "chinese"
    ENGLISH = "english"


class Layer(str, Enum):
    LETTERS = "letters"
    DIGITS = "digits"
    SYMBOLS = "symbols"


class Keypad(str, Enum):
    """Which keypad the letters layer uses; it never changes what a key means."""

    FULL = "full"
    T9 = "t9"


# The ring reveals enough cells to be useful without crowding the grid.  The
# nine-key keypad has only eight group keys, so it starts with more candidates
# and a shorter reveal ladder that still keeps every group key on the grid.
RING_K = {Keypad.FULL: 4, Keypad.T9: 10}
REVEAL_STEPS = {
    Keypad.FULL: (4, 10, 16, 22),
    Keypad.T9: (10, 16, 20),
}


@dataclass(frozen=True)
class Ring:
    reveal: int
    focus: int
    # The action whose next press is "the same action again" (backspace,
    # expand).  Projection rules it into the focus cell.
    repeat: str | None = None


@dataclass(frozen=True)
class FullPage:
    page: int
    focus: int
    # The ring 收起 returns to: the canonical small ring at the focus the user
    # had before entering the page, not the expanded ring they came from.
    previous: Ring


View = Ring | FullPage


@dataclass(frozen=True)
class State:
    buffer: TextBuffer = field(default_factory=TextBuffer)
    mode: Mode = Mode.CHINESE
    layer: Layer = Layer.LETTERS
    keypad: Keypad = Keypad.FULL
    shift: bool = False
    view: View = field(default_factory=lambda: Ring(RING_K[Keypad.FULL], HOME))
    # The cell the layout is centred on.  While the user walks the grid with
    # arrows the anchor stays put, so bubbles never move under the cursor; the
    # next content command re-anchors on the focus.  ``None`` means "same as
    # the focus", which is the normal state right after any real keypress.
    anchor: int | None = None
    # Bumped when the committed text changes; async results carry the token
    # they were made for.  Walking the grid or expanding the ring leaves the
    # text alone, so those commands keep the token and the suggestions it
    # already paid for.
    token: int = 0
    # Where the previous projection put each action.  This is the only
    # projection-derived field: layout stability needs the last placement, and
    # keeping it here is what lets ``project`` stay a pure function.  Only
    # ``Session.dispatch`` writes it, always from the projection it just made.
    placed: tuple[tuple[str, int], ...] = ()

    @property
    def focus(self) -> int:
        return self.view.focus

    @property
    def reveal(self) -> int:
        return self.view.reveal if isinstance(self.view, Ring) else 0

    @property
    def positions(self) -> dict[str, int]:
        return dict(self.placed)

    def with_buffer(self, buffer: TextBuffer) -> "State":
        return replace(self, buffer=buffer)

    def next_token(self) -> "State":
        return replace(self, token=self.token + 1)

    def with_view(self, view: View) -> "State":
        return replace(self, view=view)
