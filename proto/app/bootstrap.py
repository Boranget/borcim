"""Composition root: the only place that knows about RIME, files and models.

Everything above is wired here once.  Startup validates the configuration and
the RIME page size, so a mismatch fails loudly at boot instead of silently
dropping candidates at runtime.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from adapters.candidate_context import CandidateContext
from adapters.context_model import ContextModel
from adapters.english import EnglishBackend, EnglishLexicon, EnglishScoring
from adapters.phrase_store import CompletionStore
from adapters.pinyin_model import PinyinLetterModel
from adapters.rime import RimeBackend
from adapters.rime_bridge import RimeBridge
from adapters.scoring import PinyinScoring
from adapters.setup_user_proto import setup_user_proto
from adapters.suggestions import NullSuggestions, PhraseSuggestions
from app.session import ModeServices, Session
from core import Config, Mode, default_config, validate
from core.config import ConfigError

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "proto"
CONFIG_DIR = PROTO / "config"

_PAGE_SIZE = re.compile(r'"?menu/page_size"?\s*:\s*(\d+)')


def check_page_size(config: Config, directory: Path = CONFIG_DIR) -> None:
    """The RIME menu page must equal what the full-page grid can show."""
    for path in sorted(directory.glob("*.yaml")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in _PAGE_SIZE.finditer(text):
            size = int(match.group(1))
            if size != config.fullpage_candidates:
                raise ConfigError(
                    f"{path.name}: menu/page_size {size} != "
                    f"fullpage_candidates {config.fullpage_candidates}"
                )


class Services:
    """Process-wide state; one RIME instance, one model set, many sessions."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or default_config()
        validate(self.config)
        check_page_size(self.config)

        self.bridge: RimeBridge | None = None
        self.model: PinyinLetterModel | None = None
        self.context: ContextModel | None = None
        self.candidate_context: CandidateContext | None = None
        self.store: CompletionStore | None = None
        self.english: EnglishLexicon | None = None
        self._lock = threading.Lock()

    def load(self) -> "Services":
        with self._lock:
            if self.bridge is None:
                setup_user_proto()
                self.bridge = RimeBridge()
                self.model = PinyinLetterModel.from_dict()
                self.context = ContextModel.load()
                self.candidate_context = CandidateContext.shared()
                self.store = CompletionStore()
                self.english = EnglishLexicon.from_data()
        return self

    def open_session(self) -> tuple[Session, int]:
        self.load()
        assert self.bridge is not None
        assert self.english is not None
        sid = self.bridge.create_session()
        english = self.english
        session = Session(
            services={
                Mode.CHINESE: ModeServices(
                    backend=RimeBackend(
                        self.bridge, sid, candidate_context=self.candidate_context
                    ),
                    scoring=PinyinScoring(self.model, self.context),
                    provider=PhraseSuggestions(self.store),
                ),
                Mode.ENGLISH: ModeServices(
                    backend=EnglishBackend(english),
                    scoring=EnglishScoring(english),
                    provider=NullSuggestions(),
                ),
            },
            config=self.config,
        )
        return session, sid

    def close_session(self, sid: int) -> None:
        assert self.bridge is not None
        self.bridge.destroy_session(sid)

    def health(self) -> dict:
        context = self.context
        candidate_context = self.candidate_context
        return {
            "ok": True,
            "rime_initialized": self.bridge is not None,
            "has_grammar": (ROOT / "rime" / "data" / "zh-hans-t-essay-bgw-compact.gram").exists(),
            "has_predict": (ROOT / "rime" / "data" / "predict-official.db").exists(),
            "context_ready": bool(context and context.ready),
            "context_rows": len(context) if context else 0,
            "candidate_context_ready": bool(
                candidate_context and candidate_context.ready
            ),
            "candidate_context_rows": (
                len(candidate_context) if candidate_context else 0
            ),
        }
