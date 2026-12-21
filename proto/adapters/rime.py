"""RIME as a composition backend.

Wraps the ctypes bridge behind the domain's ``CompositionBackend`` port: the
domain asks for a composition, never for RIME.  Everything that is RIME's own
business (keysyms, menu pages, the commit buffer) stays on this side of the
boundary.

Two RIME predictor quirks are handled here so the rest of the app only ever
sees associations that belong to the text on screen:

* RIME predicts from the last segment it committed.  Editing committed text
  (backspace, accepting a phrase completion, replacing the buffer) bypasses
  that history, so predictions are withheld unless the text before the cursor
  still ends with the last RIME commit.
* Backspace tells the predictor to clear its association menu, and it then
  stays quiet until the next commit.  When a false start is erased back to
  empty pre-edit, one harmless key plus clear asks RIME to predict again for
  the last commit instead of leaving the user without associations.
"""

from __future__ import annotations

from core import Candidate, Composition

from .rime_bridge import (
    XK_BackSpace,
    XK_Page_Down,
    XK_Page_Up,
    XK_space,
    RimeBridge,
)


class RimeBackend:
    def __init__(self, bridge: RimeBridge, sid: int) -> None:
        self.bridge = bridge
        self.sid = sid
        # The text of the last segment RIME committed in this session.
        self._last_commit: str | None = None
        # Set by a backspace press; consumed by the next composition() call.
        self._refresh_pending = False

    def press(self, key: str, ch: str = "") -> str | None:
        if key == "letter":
            self.bridge.process_key(self.sid, ord(ch.lower()))
        elif key == "backspace":
            self.bridge.process_key(self.sid, XK_BackSpace)
            self._refresh_pending = True
        elif key == "space":
            self.bridge.process_key(self.sid, XK_space)
        else:
            raise ValueError(f"unknown press: {key}")
        return self._remember(self.bridge.get_commit(self.sid))

    def commit(self) -> str | None:
        self.bridge.commit_composition(self.sid)
        return self._remember(self.bridge.get_commit(self.sid))

    def select(self, index: int) -> str | None:
        if not self.bridge.select_candidate(self.sid, index):
            return None
        return self._remember(self.bridge.get_commit(self.sid))

    def cancel(self) -> None:
        self.bridge.clear_composition(self.sid)

    def page(self, direction: int) -> None:
        code = XK_Page_Down if direction > 0 else XK_Page_Up
        self.bridge.process_key(self.sid, code)

    def composition(self, before: str = "") -> Composition:
        refresh = self._refresh_pending
        self._refresh_pending = False

        context = self.bridge.get_context(self.sid)
        if (
            refresh
            and not context.preedit
            and not context.candidates
            and self._matches(before)
        ):
            self._repredict()
            context = self.bridge.get_context(self.sid)

        page = tuple(Candidate(item.text, item.comment) for item in context.candidates)
        if context.preedit:
            return Composition(
                preedit=context.preedit,
                candidates=page,
                page_no=context.page_no,
                last_page=context.is_last_page,
            )
        return Composition(
            predictions=page if self._matches(before) else (),
            page_no=context.page_no,
            last_page=context.is_last_page,
        )

    # ------------------------------------------------------------------
    # predictor bookkeeping
    # ------------------------------------------------------------------

    def _remember(self, text: str | None) -> str | None:
        if text:
            self._last_commit = text
        return text

    def _matches(self, before: str) -> bool:
        """Whether RIME's current predictions belong to ``before``."""
        if self._last_commit is None:
            return before == ""
        return before.endswith(self._last_commit)

    def _repredict(self) -> None:
        """Ask the predictor to offer associations for the last commit again.

        After BackSpace RIME treats the next context update as "delete" and
        skips predicting.  Typing one letter resets that flag; clearing the
        composition then triggers the update with empty pre-edit, so RIME
        rebuilds the association menu for the unchanged commit history.
        """
        self.bridge.process_key(self.sid, ord("a"))
        self.bridge.clear_composition(self.sid)
