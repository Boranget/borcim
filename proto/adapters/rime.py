"""RIME as a composition backend.

Wraps the ctypes bridge behind the domain's ``CompositionBackend`` port: the
domain asks for a composition, never for RIME.  Everything that is RIME's own
business (keysyms, menu pages, the commit buffer) stays on this side of the
boundary.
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

    def press(self, key: str, ch: str = "") -> str | None:
        if key == "letter":
            self.bridge.process_key(self.sid, ord(ch.lower()))
        elif key == "backspace":
            self.bridge.process_key(self.sid, XK_BackSpace)
        elif key == "space":
            self.bridge.process_key(self.sid, XK_space)
        else:
            raise ValueError(f"unknown press: {key}")
        return self.bridge.get_commit(self.sid)

    def commit(self) -> str | None:
        self.bridge.commit_composition(self.sid)
        return self.bridge.get_commit(self.sid)

    def select(self, index: int) -> str | None:
        if not self.bridge.select_candidate(self.sid, index):
            return None
        return self.bridge.get_commit(self.sid)

    def cancel(self) -> None:
        self.bridge.clear_composition(self.sid)

    def page(self, direction: int) -> None:
        code = XK_Page_Down if direction > 0 else XK_Page_Up
        self.bridge.process_key(self.sid, code)

    def composition(self) -> Composition:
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
            predictions=page,
            page_no=context.page_no,
            last_page=context.is_last_page,
        )
