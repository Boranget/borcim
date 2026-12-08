"""Minimal ctypes wrapper around librime's legacy C API.

The prebuilt ``rime/dist/lib/rime.dll`` (librime 1.18.0, x64) still exports the
legacy entry points (``RimeSetup``, ``RimeCreateSession``, ``RimeProcessKey``,
``RimeGetContext`` ...), so we can talk to it without defining the 60-field
``RimeApi`` function-pointer struct.

Only what the prototype needs is implemented:

* session lifecycle
* ``process_key`` (X11 keysyms)
* ``get_context`` (preedit + current-page candidates)
* ``get_commit`` / ``select_candidate``
* runtime options (``ascii_mode`` ...)
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_int,
    c_size_t,
    c_void_p,
)
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# X11 keysyms (librime uses keysyms, not Android key codes)
# ---------------------------------------------------------------------------

XK_BackSpace = 0xFF08
XK_Return = 0xFF0D
XK_Escape = 0xFF1B
XK_space = 0x20
XK_Page_Up = 0xFF55
XK_Page_Down = 0xFF56
XK_Delete = 0xFFFF


# ---------------------------------------------------------------------------
# ctypes mirrors of rime_api.h
# ---------------------------------------------------------------------------


class RimeTraits(Structure):
    _fields_ = [
        ("data_size", c_int),
        ("shared_data_dir", c_char_p),
        ("user_data_dir", c_char_p),
        ("distribution_name", c_char_p),
        ("distribution_code_name", c_char_p),
        ("distribution_version", c_char_p),
        ("app_name", c_char_p),
        ("modules", POINTER(c_char_p)),
        ("min_log_level", c_int),
        ("log_dir", c_char_p),
        ("prebuilt_data_dir", c_char_p),
        ("staging_dir", c_char_p),
    ]


class RimeComposition(Structure):
    _fields_ = [
        ("length", c_int),
        ("cursor_pos", c_int),
        ("sel_start", c_int),
        ("sel_end", c_int),
        ("preedit", c_char_p),
    ]


class RimeCandidate(Structure):
    _fields_ = [
        ("text", c_char_p),
        ("comment", c_char_p),
        ("reserved", c_void_p),
    ]


class RimeMenu(Structure):
    _fields_ = [
        ("page_size", c_int),
        ("page_no", c_int),
        ("is_last_page", c_int),  # Bool
        ("highlighted_candidate_index", c_int),
        ("num_candidates", c_int),
        ("candidates", POINTER(RimeCandidate)),
        ("select_keys", c_char_p),
    ]


class RimeContext(Structure):
    _fields_ = [
        ("data_size", c_int),
        ("composition", RimeComposition),
        ("menu", RimeMenu),
        ("commit_text_preview", c_char_p),
        ("select_labels", POINTER(c_char_p)),
    ]


class RimeCommit(Structure):
    _fields_ = [
        ("data_size", c_int),
        ("text", c_char_p),
    ]


# ---------------------------------------------------------------------------
# Plain-Python result objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    text: str
    comment: str = ""


@dataclass(frozen=True)
class Context:
    preedit: str
    candidates: list[Candidate]
    page_no: int
    page_size: int
    is_last_page: bool
    highlighted: int
    commit_text_preview: str = ""


def _decode(value: Optional[bytes]) -> str:
    if not value:
        return ""
    return value.decode("utf-8", errors="replace")


def _struct_size(cls) -> int:
    """Value for the ``data_size`` field of a self-versioned struct."""
    return ctypes.sizeof(cls) - ctypes.sizeof(c_int)


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------


class RimeBridge:
    """Thin, synchronous wrapper. One instance per process is enough."""

    def __init__(
        self,
        shared_data_dir: str | Path | None = None,
        user_data_dir: str | Path | None = None,
        log_dir: str | Path | None = None,
        dll_path: str | Path | None = None,
        app_name: str = "rime.borcim",
        distribution_name: str = "borcim",
        distribution_code_name: str = "borcim",
        distribution_version: str = "0.1",
    ) -> None:
        root = Path(__file__).resolve().parents[2]
        self.shared_data_dir = Path(shared_data_dir or root / "rime" / "data")
        self.user_data_dir = Path(user_data_dir or root / "rime" / "user_proto")
        self.log_dir = Path(log_dir or root / "rime" / "logs_proto")
        self.dll_path = Path(dll_path or root / "rime" / "dist" / "lib" / "rime.dll")

        if not self.dll_path.exists():
            raise FileNotFoundError(f"rime.dll not found: {self.dll_path}")
        if not self.shared_data_dir.exists():
            raise FileNotFoundError(f"shared data dir not found: {self.shared_data_dir}")

        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.lib = ctypes.CDLL(str(self.dll_path))
        self._bind()
        self._traits = self._make_traits(
            app_name=app_name,
            distribution_name=distribution_name,
            distribution_code_name=distribution_code_name,
            distribution_version=distribution_version,
        )

        self.lib.RimeSetup(byref(self._traits))
        self.lib.RimeInitialize(byref(self._traits))
        self._initialized = True

        # Deploy if the build is stale; cheap no-op when up to date.
        self.lib.RimeStartMaintenance(0)
        self.lib.RimeJoinMaintenanceThread()

    # -- setup ---------------------------------------------------------

    def _bind(self) -> None:
        lib = self.lib

        lib.RimeSetup.argtypes = [POINTER(RimeTraits)]
        lib.RimeSetup.restype = None

        lib.RimeInitialize.argtypes = [POINTER(RimeTraits)]
        lib.RimeInitialize.restype = None

        lib.RimeFinalize.argtypes = []
        lib.RimeFinalize.restype = None

        lib.RimeStartMaintenance.argtypes = [c_int]
        lib.RimeStartMaintenance.restype = c_int

        lib.RimeJoinMaintenanceThread.argtypes = []
        lib.RimeJoinMaintenanceThread.restype = None

        lib.RimeCreateSession.argtypes = []
        lib.RimeCreateSession.restype = c_size_t

        lib.RimeDestroySession.argtypes = [c_size_t]
        lib.RimeDestroySession.restype = c_int

        lib.RimeProcessKey.argtypes = [c_size_t, c_int, c_int]
        lib.RimeProcessKey.restype = c_int

        lib.RimeGetContext.argtypes = [c_size_t, POINTER(RimeContext)]
        lib.RimeGetContext.restype = c_int

        lib.RimeFreeContext.argtypes = [POINTER(RimeContext)]
        lib.RimeFreeContext.restype = c_int

        lib.RimeGetCommit.argtypes = [c_size_t, POINTER(RimeCommit)]
        lib.RimeGetCommit.restype = c_int

        lib.RimeFreeCommit.argtypes = [POINTER(RimeCommit)]
        lib.RimeFreeCommit.restype = c_int

        lib.RimeSelectCandidate.argtypes = [c_size_t, c_size_t]
        lib.RimeSelectCandidate.restype = c_int

        lib.RimeSetOption.argtypes = [c_size_t, c_char_p, c_int]
        lib.RimeSetOption.restype = None

        lib.RimeGetOption.argtypes = [c_size_t, c_char_p]
        lib.RimeGetOption.restype = c_int

        lib.RimeCommitComposition.argtypes = [c_size_t]
        lib.RimeCommitComposition.restype = c_int

        lib.RimeClearComposition.argtypes = [c_size_t]
        lib.RimeClearComposition.restype = None

    def _make_traits(
        self,
        app_name: str,
        distribution_name: str,
        distribution_code_name: str,
        distribution_version: str,
    ) -> RimeTraits:
        traits = RimeTraits()
        traits.data_size = _struct_size(RimeTraits)
        traits.shared_data_dir = str(self.shared_data_dir).encode("utf-8")
        traits.user_data_dir = str(self.user_data_dir).encode("utf-8")
        traits.distribution_name = distribution_name.encode("utf-8")
        traits.distribution_code_name = distribution_code_name.encode("utf-8")
        traits.distribution_version = distribution_version.encode("utf-8")
        traits.app_name = app_name.encode("utf-8")
        traits.modules = None
        traits.min_log_level = 1
        traits.log_dir = str(self.log_dir).encode("utf-8")
        traits.prebuilt_data_dir = None
        traits.staging_dir = None
        return traits

    # -- session -------------------------------------------------------

    def create_session(self) -> int:
        sid = int(self.lib.RimeCreateSession())
        if not sid:
            raise RuntimeError("RimeCreateSession failed")
        return sid

    def destroy_session(self, sid: int) -> None:
        self.lib.RimeDestroySession(sid)

    # -- input ---------------------------------------------------------

    def process_key(self, sid: int, keycode: int, mask: int = 0) -> bool:
        return bool(self.lib.RimeProcessKey(sid, int(keycode), int(mask)))

    def type_text(self, sid: int, text: str) -> None:
        for ch in text:
            self.process_key(sid, ord(ch))

    def set_option(self, sid: int, name: str, value: bool) -> None:
        self.lib.RimeSetOption(sid, name.encode("utf-8"), 1 if value else 0)

    def get_option(self, sid: int, name: str) -> bool:
        return bool(self.lib.RimeGetOption(sid, name.encode("utf-8")))

    def clear_composition(self, sid: int) -> None:
        self.lib.RimeClearComposition(sid)

    def commit_composition(self, sid: int) -> bool:
        return bool(self.lib.RimeCommitComposition(sid))

    # -- output --------------------------------------------------------

    def get_context(self, sid: int) -> Context:
        ctx = RimeContext()
        ctx.data_size = _struct_size(RimeContext)
        if not self.lib.RimeGetContext(sid, byref(ctx)):
            return Context("", [], 0, 0, True, -1)

        try:
            candidates: list[Candidate] = []
            for i in range(int(ctx.menu.num_candidates)):
                cand = ctx.menu.candidates[i]
                candidates.append(
                    Candidate(
                        text=_decode(cand.text),
                        comment=_decode(cand.comment),
                    )
                )
            return Context(
                preedit=_decode(ctx.composition.preedit),
                candidates=candidates,
                page_no=int(ctx.menu.page_no),
                page_size=int(ctx.menu.page_size),
                is_last_page=bool(ctx.menu.is_last_page),
                highlighted=int(ctx.menu.highlighted_candidate_index),
                commit_text_preview=_decode(ctx.commit_text_preview),
            )
        finally:
            self.lib.RimeFreeContext(byref(ctx))

    def get_commit(self, sid: int) -> Optional[str]:
        commit = RimeCommit()
        commit.data_size = _struct_size(RimeCommit)
        try:
            if not self.lib.RimeGetCommit(sid, byref(commit)):
                return None
            return _decode(commit.text) or None
        finally:
            self.lib.RimeFreeCommit(byref(commit))

    def select_candidate(self, sid: int, index: int) -> bool:
        return bool(self.lib.RimeSelectCandidate(sid, c_size_t(index)))

    def select_and_commit(self, sid: int, index: int) -> Optional[str]:
        if not self.select_candidate(sid, index):
            return None
        return self.get_commit(sid)

    # -- lifecycle -----------------------------------------------------

    def finalize(self) -> None:
        if getattr(self, "_initialized", False):
            self.lib.RimeFinalize()
            self._initialized = False

    def __enter__(self) -> "RimeBridge":
        return self

    def __exit__(self, *exc) -> None:
        self.finalize()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Borcim RIME bridge CLI")
    parser.add_argument("text", help="raw pinyin/ascii keys, e.g. ni")
    parser.add_argument("--select", type=int, default=None, help="candidate index to commit")
    parser.add_argument("--page-down", action="store_true", help="press Page_Down after typing")
    args = parser.parse_args()

    from setup_user_proto import setup_user_proto

    setup_user_proto()

    with RimeBridge() as bridge:
        sid = bridge.create_session()
        try:
            bridge.type_text(sid, args.text)
            if args.page_down:
                bridge.process_key(sid, XK_Page_Down)

            ctx = bridge.get_context(sid)
            print(f"preedit: {ctx.preedit!r}")
            print(f"page: {ctx.page_no}  size: {ctx.page_size}  last: {ctx.is_last_page}")
            for i, cand in enumerate(ctx.candidates):
                comment = f"  # {cand.comment}" if cand.comment else ""
                print(f"  [{i}] {cand.text}{comment}")

            if args.select is not None:
                commit = bridge.select_and_commit(sid, args.select)
                print(f"commit: {commit!r}")
        finally:
            bridge.destroy_session(sid)


if __name__ == "__main__":
    _main()
