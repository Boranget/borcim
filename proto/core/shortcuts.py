"""Physical digit shortcuts resolved against the current projection.

The dot-grid remains the single source of truth: a hardware digit key is only
an alias for a projected action.  ``reduce`` resolves it to the same ``Click``
command a touch/Enter on that bubble would send, so layer rules, full-page
browsing, settle effects and the five-key fallback stay identical.

The phone-keypad policy lives here, in one place:

* ``Layer.DIGITS``: ``0``-``9`` activate the matching fixed digit key;
* nine-key ``Layer.LETTERS``: ``2``-``9`` activate letter groups, ``0`` is
  space and ``1`` opens the symbols layer;
* every other state (full 26-key letters, symbols, full page) has no digit
  shortcut.  A target that is not currently projected is ignored.
"""

from __future__ import annotations

from .layout import Projection
from .layers import T9_GROUPS
from .state import Keypad, Layer, State

_DIGITS = frozenset("0123456789")
_T9_GROUP_DIGITS = frozenset(digit for digit, _ in T9_GROUPS)
# Function name -> physical digit in the nine-key letters layer.  ``project``
# uses the same table to put the digit on the bubble, so the UI hint and the
# key binding cannot drift apart.
T9_FUNCTION_DIGITS = {"space": "0", "symbols": "1"}
_T9_FUNCTION_TARGETS = {
    digit: f"fn:{name}" for name, digit in T9_FUNCTION_DIGITS.items()
}


def digit_target(state: State, projection: Projection, digit: str) -> str | None:
    """Return the projected action id a physical digit key invokes, if any."""
    if len(digit) != 1 or digit not in _DIGITS:
        return None

    target: str | None = None
    if state.layer is Layer.DIGITS:
        target = f"dig:{digit}"
    elif state.keypad is Keypad.T9 and state.layer is Layer.LETTERS:
        if digit in _T9_GROUP_DIGITS:
            target = f"letter:{digit}"
        else:
            target = _T9_FUNCTION_TARGETS.get(digit)

    if target is None:
        return None
    cell = projection.find(target)
    if cell is None or projection.cells[cell].inert:
        return None
    return target
