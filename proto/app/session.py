"""One session, one transaction.

``Session.dispatch`` is the only entry point that changes state.  A dispatch

1. captures the text the command started from, then asks the pure reducer what
   the command means,
2. executes the ordered effects against the language services of the mode the
   command started in (so switching modes still commits the old pre-edit),
3. bumps the context token only if the committed text actually changed (so
   async results for the old text expire, while cursor moves keep them),
4. rebuilds the facts from the active mode's backend and suggestion pipeline,
5. projects the 40 cells once, and stores their placement for stability.

Nothing else calls the reducer or the projector, and the reducer never calls the
backend itself - that is what keeps "what the user sees" and "what Enter
does" the same version of the world.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from core import (
    AiResult,
    Command,
    Composition,
    Config,
    Facts,
    Layer,
    Mode,
    Projection,
    State,
    Suggestion,
    TextBuffer,
    default_config,
    project,
    recordable,
    reduce,
    validate,
)
from core.reduce import (
    Cancel,
    Commit,
    Delete,
    Effect,
    Event,
    Insert,
    Learn,
    Page,
    Press,
    Select,
)
from ports import CompositionBackend, ScoringModel, SuggestionProvider


@dataclass(frozen=True)
class ModeServices:
    """Everything one input language needs for a transaction."""

    backend: CompositionBackend
    scoring: ScoringModel
    provider: SuggestionProvider


class Session:
    def __init__(
        self,
        *,
        services: Mapping[Mode, ModeServices],
        config: Config | None = None,
        text: str = "",
        cursor: int | None = None,
    ) -> None:
        missing = [mode.value for mode in Mode if mode not in services]
        if missing:
            raise ValueError(f"missing services for modes: {', '.join(missing)}")
        self.services = dict(services)
        self.config = config or default_config()
        validate(self.config)

        self.state = State(buffer=TextBuffer.at(text, cursor))
        self.ai: tuple[int | None, tuple[Suggestion, ...]] = (None, ())
        self.last_event: Event | None = None

        self.facts = Facts()
        self._rebuild()

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def dispatch(self, command: Command) -> Projection:
        if isinstance(command, AiResult):
            if (
                command.token == self.state.token
                and self.state.mode is Mode.CHINESE
            ):
                self.ai = (command.token, tuple(command.suggestions))
                self._rebuild()
            return self.projection

        buffer = self.state.buffer
        services = self._current_services()
        plan = reduce(self.state, self.facts, self.projection, command, self.config)
        self.state = plan.state

        produced: list[str] = []
        for effect in plan.effects:
            text = self._execute(effect, services)
            if text:
                produced.append(text)

        self.last_event = plan.event
        if plan.event is not None and not plan.event.text and produced:
            self.last_event = Event(plan.event.kind, produced[-1])

        if self.state.buffer != buffer:
            # The token names the text an async answer was made for.  A pure
            # view command (an arrow, expand, full page ...) leaves the text
            # alone, so it must not throw away suggestions and request the
            # same context again - that made one arrow key reflow the grid
            # twice: once when the answer was dropped, once when it came back.
            self.state = self.state.next_token()

        self._rebuild()
        return self.projection

    @property
    def ai_token(self) -> int:
        return self.state.token

    @property
    def text(self) -> str:
        return self.state.buffer.text

    @property
    def cursor(self) -> int:
        return self.state.buffer.cursor

    # ------------------------------------------------------------------
    # effects
    # ------------------------------------------------------------------

    def _current_services(self) -> ModeServices:
        return self.services[self.state.mode]

    def _execute(self, effect: Effect, services: ModeServices) -> str | None:
        backend = services.backend
        if isinstance(effect, Press):
            text = backend.press(
                effect.key, effect.code, shifted=effect.shifted
            )
        elif isinstance(effect, Commit):
            text = backend.commit()
        elif isinstance(effect, Select):
            text = backend.select(effect.index)
        elif isinstance(effect, Insert):
            text = effect.text
        elif isinstance(effect, Delete):
            self.state = self.state.with_buffer(self.state.buffer.backspace())
            return None
        elif isinstance(effect, Cancel):
            backend.cancel()
            return None
        elif isinstance(effect, Page):
            backend.page(effect.direction)
            return None
        elif isinstance(effect, Learn):
            sentence = recordable(self.state.buffer)
            if sentence:
                services.provider.record(sentence)
            return None
        else:  # pragma: no cover - the effect union is closed
            raise TypeError(f"unknown effect: {effect!r}")

        if text:
            self.state = self.state.with_buffer(self.state.buffer.insert(text))
        return text

    # ------------------------------------------------------------------
    # facts
    # ------------------------------------------------------------------

    def _rebuild(self) -> None:
        self.facts = self._collect()
        self.projection = project(self.state, self.facts, self.config)
        self.state = replace(self.state, placed=self.projection.placed)

    def _collect(self) -> Facts:
        state = self.state
        buffer = state.buffer
        services = self._current_services()

        if state.layer is Layer.LETTERS:
            composition = services.backend.composition(buffer.before)
        else:
            composition = Composition()

        letters: dict[str, float] = {}
        if state.layer is Layer.LETTERS:
            letters = dict(
                services.scoring.letter_weights(
                    preedit=composition.preedit,
                    before=buffer.before,
                    predictions=composition.predictions,
                )
            )

        suggestions: tuple[Suggestion, ...] = ()
        if state.layer is Layer.LETTERS and not composition.preedit:
            suggestions = self._suggestions(
                services.provider, buffer.before, buffer.after
            )

        boosts: tuple[float, ...] = ()
        if composition.source:
            boosts = tuple(
                services.scoring.source_boosts(
                    buffer.before, tuple(cand.text for cand in composition.source)
                )
            )

        return Facts(
            composition=composition,
            suggestions=suggestions,
            letters=letters,
            boosts=boosts,
        )

    def _suggestions(
        self, provider: SuggestionProvider, before: str, after: str
    ) -> tuple[Suggestion, ...]:
        base: list[Suggestion] = list(provider.suggest(before, after))
        token, items = self.ai
        # The local LLM completer is a Chinese-language model.
        if (
            self.state.mode is Mode.CHINESE
            and token == self.state.token
            and items
        ):
            seen = {item.text for item in base}
            for item in items:
                if len(base) >= self.config.completion_k:
                    break
                if item.text in seen:
                    continue
                base.append(item)
                seen.add(item.text)
        return tuple(base[: self.config.completion_k])
