"""Typed snapshots for the wire.

One message shape, versioned.  The frontend switches on ``type`` and can never
confuse an error for a state update.
"""

from __future__ import annotations

from app.session import Session
from core import Action, FullPage

PROTOCOL = 1


def cell(action: Action, index: int) -> dict:
    return {
        "cell": index,
        "id": action.id,
        "kind": action.kind.value,
        "label": action.label,
        "weight": round(action.weight, 4),
        "hint": action.hint,
        "inert": action.inert,
    }


def snapshot(session: Session, event: dict | None = None) -> dict:
    facts = session.facts
    state = session.state
    projection = session.projection
    return {
        "cells": [cell(action, i) for i, action in enumerate(projection.cells)],
        "focus": projection.focus,
        "committed": state.buffer.text,
        "cursor": state.buffer.cursor,
        "preedit": facts.composition.preedit,
        "mode": state.mode.value,
        "layer": state.layer.value,
        "keypad": state.keypad.value,
        "shift": state.shift,
        "reveal": state.reveal,
        "fullpage": isinstance(state.view, FullPage),
        "counts": {
            "candidates": len(facts.composition.candidates),
            "predictions": len(facts.composition.predictions),
            "completions": len(facts.suggestions),
        },
        "event": event,
    }
