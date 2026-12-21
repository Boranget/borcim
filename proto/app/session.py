"""One session, one transaction.

``Session.dispatch`` is the only entry point that changes state.  A dispatch

1. captures the text the command started from, then asks the pure reducer what
   the command means,
2. executes the ordered effects against the composition backend,
3. bumps the context token only if the committed text actually changed (so
   async results for the old text expire, while cursor moves keep them),
4. rebuilds the facts from the backend and the suggestion pipeline,
5. projects the 40 cells once, and stores their placement for stability.

Nothing else calls the reducer or the projector, and the reducer never calls
the backend itself - that is what keeps "what the user sees" and "what Enter
does" the same version of the world.
"""

from __future__ import annotations

from dataclasses import replace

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
from core.layers import english_weights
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


class Session:
    def __init__(
        self,
        *,
        backend: CompositionBackend,
        scoring: ScoringModel,
        provider: SuggestionProvider,
        config: Config | None = None,
        text: str = "",
        cursor: int | None = None,
    ) -> None:
        self.backend = backend
        self.scoring = scoring
        self.provider = provider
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
            if command.token == self.state.token:
                self.ai = (command.token, tuple(command.suggestions))
                self._rebuild()
            return self.projection

        buffer = self.state.buffer
        plan = reduce(self.state, self.facts, self.projection, command, self.config)
        self.state = plan.state

        produced: list[str] = []
        for effect in plan.effects:
            text = self._execute(effect)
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

    def _execute(self, effect: Effect) -> str | None:
        if isinstance(effect, Press):
            text = self.backend.press(effect.key, effect.ch)
        elif isinstance(effect, Commit):
            text = self.backend.commit()
        elif isinstance(effect, Select):
            text = self.backend.select(effect.index)
        elif isinstance(effect, Insert):
            text = effect.text
        elif isinstance(effect, Delete):
            self.state = self.state.with_buffer(self.state.buffer.backspace())
            return None
        elif isinstance(effect, Cancel):
            self.backend.cancel()
            return None
        elif isinstance(effect, Page):
            self.backend.page(effect.direction)
            return None
        elif isinstance(effect, Learn):
            sentence = recordable(self.state.buffer)
            if sentence:
                self.provider.record(sentence)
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

        if state.layer is not Layer.LETTERS or state.mode is not Mode.CHINESE:
            composition = Composition()
        else:
            composition = self.backend.composition(buffer.before)

        letters: dict[str, float] = {}
        if state.layer is Layer.LETTERS:
            if state.mode is Mode.ENGLISH:
                letters = english_weights(buffer.before)
            else:
                letters = dict(
                    self.scoring.letter_weights(
                        preedit=composition.preedit,
                        before=buffer.before,
                        predictions=composition.predictions,
                    )
                )

        suggestions: tuple[Suggestion, ...] = ()
        if (
            state.layer is Layer.LETTERS
            and state.mode is Mode.CHINESE
            and not composition.preedit
        ):
            suggestions = self._suggestions(buffer.before, buffer.after)

        boosts: tuple[float, ...] = ()
        if composition.source:
            boosts = tuple(
                self.scoring.source_boosts(
                    buffer.before, tuple(cand.text for cand in composition.source)
                )
            )

        return Facts(
            composition=composition,
            suggestions=suggestions,
            letters=letters,
            boosts=boosts,
        )

    def _suggestions(self, before: str, after: str) -> tuple[Suggestion, ...]:
        base: list[Suggestion] = list(self.provider.suggest(before, after))
        token, items = self.ai
        if token == self.state.token and items:
            seen = {item.text for item in base}
            for item in items:
                if len(base) >= self.config.completion_k:
                    break
                if item.text in seen:
                    continue
                base.append(item)
                seen.add(item.text)
        return tuple(base[: self.config.completion_k])
