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
  still ends with the last RIME commit.  Predictions seen for each committed
  segment are remembered for the session: when backspace removes the last of
  several segments, the associations that belonged to the segment before it
  come back instead of an empty grid.
* Backspace tells the predictor to clear its association menu, and it then
  stays quiet until the next commit.  When a false start is erased back to
  empty pre-edit, one harmless key plus clear asks RIME to predict again for
  the last commit instead of leaving the user without associations.
"""

from __future__ import annotations

from core import Candidate, Composition

from .candidate_context import CandidateContext
from .candidate_ranking import rank_candidates
from .rime_bridge import (
    XK_BackSpace,
    XK_Page_Down,
    XK_Page_Up,
    XK_space,
    RimeBridge,
)


class RimeBackend:
    def __init__(
        self,
        bridge: RimeBridge,
        sid: int,
        candidate_context: CandidateContext | None = None,
    ) -> None:
        self.bridge = bridge
        self.sid = sid
        self._candidate_context = candidate_context
        # The text of the last segment RIME committed in this session.
        self._last_commit: str | None = None
        # Associations RIME offered for each committed segment (first page).
        self._remembered: dict[str, tuple[Candidate, ...]] = {}
        # Set by a backspace press; consumed by the next composition() call.
        self._refresh_pending = False
        # Displayed composition index -> RIME's global menu index.  Candidate
        # ranking reorders a page without changing RIME's own menu, so every
        # selection (and a commit of the top bubble) must translate back.
        self._selection: tuple[int, ...] = ()
        self._preedit_active = False

    def press(
        self, key: str, code: str = "", *, shifted: bool = False
    ) -> str | None:
        if key == "key":
            # Chinese pinyin is case-insensitive, and RIME's schema accepts
            # both pinyin letters and derived nine-key digits directly.
            self.bridge.process_key(self.sid, ord(code.lower()))
            self._clear_selection()
        elif key == "backspace":
            self.bridge.process_key(self.sid, XK_BackSpace)
            self._refresh_pending = True
            self._clear_selection()
        elif key == "space":
            if self._preedit_active and self._selection:
                text = self._select_mapped(0)
                if text is not None:
                    return text
            self.bridge.process_key(self.sid, XK_space)
            self._clear_selection()
        else:
            raise ValueError(f"unknown press: {key}")
        return self._remember(self.bridge.get_commit(self.sid))

    def commit(self) -> str | None:
        if self._preedit_active and self._selection:
            text = self._select_mapped(0)
            if text is not None:
                return text
        self.bridge.commit_composition(self.sid)
        self._clear_selection()
        return self._remember(self.bridge.get_commit(self.sid))

    def select(self, index: int) -> str | None:
        return self._select_mapped(index)

    def _select_mapped(self, index: int) -> str | None:
        original = (
            self._selection[index]
            if 0 <= index < len(self._selection)
            else index
        )
        if not self.bridge.select_candidate(self.sid, original):
            return None
        self._clear_selection()
        return self._remember(self.bridge.get_commit(self.sid))

    def _clear_selection(self) -> None:
        self._selection = ()
        self._preedit_active = False

    def cancel(self) -> None:
        self.bridge.clear_composition(self.sid)
        self._clear_selection()

    def page(self, direction: int) -> None:
        code = XK_Page_Down if direction > 0 else XK_Page_Up
        self.bridge.process_key(self.sid, code)
        self._clear_selection()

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

        raw_page = tuple(
            Candidate(item.text, item.comment) for item in context.candidates
        )
        page, order = rank_candidates(
            raw_page, context=self._candidate_context, before=before
        )
        base = context.page_no * context.page_size
        selection = tuple(base + i for i in order)
        if context.preedit:
            self._selection = selection
            self._preedit_active = True
            return Composition(
                preedit=context.preedit,
                candidates=page,
                page_no=context.page_no,
                last_page=context.is_last_page,
            )
        self._preedit_active = False
        if self._matches(before):
            if self._last_commit is not None and context.page_no == 0 and (
                page or self._last_commit not in self._remembered
            ):
                self._remembered[self._last_commit] = page
            predictions = page
            self._selection = selection
        else:
            predictions = self._remembered_for(before)
            # Remembered associations may not be on RIME's current menu page;
            # there is no trustworthy page-local index to translate.
            self._selection = ()
        return Composition(
            predictions=predictions,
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

    def _remembered_for(self, before: str) -> tuple[Candidate, ...]:
        """Associations of the longest committed suffix of ``before``."""
        best: tuple[Candidate, ...] = ()
        longest = 0
        for text, page in self._remembered.items():
            if len(text) > longest and before.endswith(text):
                best, longest = page, len(text)
        return best

    def _repredict(self) -> None:
        """Ask the predictor to offer associations for the last commit again.

        After BackSpace RIME treats the next context update as "delete" and
        skips predicting.  Typing one letter resets that flag; clearing the
        composition then triggers the update with empty pre-edit, so RIME
        rebuilds the association menu for the unchanged commit history.
        """
        self.bridge.process_key(self.sid, ord("a"))
        self.bridge.clear_composition(self.sid)
