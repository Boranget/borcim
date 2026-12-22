"""The pure domain: text, state, layers, layout, projection, reduce.

Nothing in this package performs I/O, imports RIME, reads files, or starts
threads.  ``Session`` (in ``app``) is the composition root that connects it to
the outside world.
"""

from .actions import Action, ActionKind, Insert, KeyCode, Placement, Rule, Select
from .config import Config, ConfigError, default_config, validate
from .facts import Candidate, Composition, Facts, Suggestion, SuggestionSource
from .grid import CELLS
from .layout import Projection, layout
from .project import project
from .reduce import (
    AiResult,
    Click,
    Command,
    Event,
    Key,
    Plan,
    SetContext,
    reduce,
)
from .state import FullPage, Keypad, Layer, Mode, Ring, State
from .shortcuts import digit_target
from .text import TextBuffer, at_sentence_start, recordable

__all__ = [
    "Action",
    "ActionKind",
    "AiResult",
    "CELLS",
    "Candidate",
    "Click",
    "Command",
    "Composition",
    "Config",
    "ConfigError",
    "Event",
    "Facts",
    "FullPage",
    "Insert",
    "Key",
    "KeyCode",
    "Keypad",
    "Layer",
    "Mode",
    "Placement",
    "Plan",
    "Projection",
    "Ring",
    "Rule",
    "Select",
    "SetContext",
    "State",
    "Suggestion",
    "SuggestionSource",
    "TextBuffer",
    "at_sentence_start",
    "default_config",
    "digit_target",
    "layout",
    "project",
    "recordable",
    "reduce",
    "validate",
]
