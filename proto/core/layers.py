"""Layer data.

A layer is data, not a branch.  Each ``LayerSpec`` lists the keys on the layer,
the optional keys that may fill leftover cells, the function keys that belong to
it, whether RIME candidates and completions may appear, and how many keys must
always stay visible.  ``validate_layers`` runs at startup and refuses to boot on
a layer that cannot fit, so a symbol can never be silently dropped again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .actions import ActionKind
from .grid import CELLS, cell_index
from .state import Layer
from .text import at_sentence_start

ENGLISH_FREQ = {
    "e": 12.7,
    "t": 9.1,
    "a": 8.2,
    "o": 7.5,
    "i": 7.0,
    "n": 6.7,
    "s": 6.3,
    "h": 6.1,
    "r": 6.0,
    "d": 4.3,
    "l": 4.0,
    "c": 2.8,
    "u": 2.8,
    "m": 2.4,
    "w": 2.4,
    "f": 2.2,
    "g": 2.0,
    "y": 2.0,
    "p": 1.9,
    "b": 1.5,
    "v": 1.0,
    "k": 0.8,
    "j": 0.15,
    "x": 0.15,
    "q": 0.10,
    "z": 0.07,
}

ENGLISH_MASS = 0.85
ENGLISH_STARTERS = "tiashw"


def english_weights(before: str) -> dict[str, float]:
    """Relative letter weights for English typing, normalised to ``ENGLISH_MASS``."""
    total = sum(ENGLISH_FREQ.values())
    probs = {ch: value / total for ch, value in ENGLISH_FREQ.items()}
    if at_sentence_start(before):
        for ch in ENGLISH_STARTERS:
            probs[ch] = probs.get(ch, 0.0) * 1.35
    scale = sum(probs.values())
    return {ch: value / scale * ENGLISH_MASS for ch, value in probs.items()}


@dataclass(frozen=True)
class KeyDef:
    ch: str
    kind: ActionKind
    cell: int | None = None
    home: int | None = None


@dataclass(frozen=True)
class FunctionDef:
    name: str
    home: int | None = None


@dataclass(frozen=True)
class LayerSpec:
    layer: Layer
    keys: tuple[KeyDef, ...]
    functions: tuple[FunctionDef, ...] = ()
    optional: tuple[KeyDef, ...] = ()
    sources: bool = False
    min_visible: int = 0
    fix_functions: bool = False
    fixed_weights: Mapping[str, float] = field(default_factory=dict)


class LayerError(ValueError):
    """A layer that cannot be projected without losing keys."""


# ---------------------------------------------------------------------------
# letters
# ---------------------------------------------------------------------------

LETTERS = tuple("abcdefghijklmnopqrstuvwxyz")

# Punctuation that fills leftover cells on the letters layer.
PUNCTUATION_WEIGHTS = {
    "，": 0.06,
    "。": 0.06,
    "？": 0.025,
    "！": 0.02,
    "、": 0.015,
    "：": 0.015,
    "；": 0.012,
}

LETTER_FUNCTIONS = (
    FunctionDef("mode", cell_index(0, 0)),
    FunctionDef("shift", cell_index(0, 1)),
    FunctionDef("backspace", cell_index(0, 7)),
    FunctionDef("space", cell_index(4, 3)),
    FunctionDef("enter", cell_index(4, 7)),
    FunctionDef("digits", cell_index(4, 0)),
    FunctionDef("symbols", cell_index(4, 1)),
    FunctionDef("cancel", cell_index(2, 0)),
    FunctionDef("collapse", cell_index(0, 2)),
    FunctionDef("expand", None),
    FunctionDef("fullpage", None),
)

# ---------------------------------------------------------------------------
# digits
# ---------------------------------------------------------------------------

# 0-9 on a phone keypad, arithmetic and punctuation around it.  Every key has a
# fixed cell: a user who knows where 5 is must never have to read the grid.
DIGIT_CELLS: dict[str, tuple[int, int]] = {
    "1": (0, 2),
    "2": (0, 3),
    "3": (0, 4),
    "4": (1, 2),
    "5": (1, 3),
    "6": (1, 4),
    "7": (2, 2),
    "8": (2, 3),
    "9": (2, 4),
    "0": (3, 3),
    "+": (0, 5),
    "-": (0, 6),
    "*": (0, 7),
    "/": (1, 5),
    "=": (1, 6),
    "%": (1, 7),
    ".": (2, 5),
    ",": (2, 6),
    ":": (2, 7),
    ";": (3, 0),
    "$": (3, 4),
    "@": (3, 5),
    "#": (3, 6),
    "&": (3, 7),
    "(": (4, 2),
    ")": (4, 4),
}

DIGIT_KEYS = tuple(DIGIT_CELLS)
DIGIT_WEIGHTS = {
    ch: (0.55 if ch.isdigit() else 0.12) for ch in DIGIT_KEYS
}
DIGIT_FUNCTIONS = (
    FunctionDef("mode", cell_index(0, 0)),
    FunctionDef("shift", cell_index(0, 1)),
    # Just beyond 6, two arrows from 5: deleting a mistyped digit is common but
    # Enter must still insert the digit under the cursor.
    FunctionDef("backspace", cell_index(1, 1)),
    FunctionDef("space", cell_index(4, 3)),
    FunctionDef("enter", cell_index(4, 7)),
    FunctionDef("letters", cell_index(4, 0)),
    FunctionDef("symbols", cell_index(4, 1)),
)

# ---------------------------------------------------------------------------
# symbols
# ---------------------------------------------------------------------------

# 40 cells minus 7 function keys = 33 symbols, and every one of them fits.
SYMBOLS = tuple("，。？！、：；“”‘’（）《》【】…—·～￥+-*/=@#$%&_")

_SYMBOL_HOMES = (
    (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
    (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
    (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7),
    (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7),
    (4, 2), (4, 4), (4, 5), (4, 6),
)

SYMBOL_WEIGHTS = {ch: 0.06 for ch in SYMBOLS}
SYMBOL_FUNCTIONS = (
    FunctionDef("mode", cell_index(0, 0)),
    FunctionDef("shift", cell_index(0, 1)),
    FunctionDef("backspace", cell_index(0, 7)),
    FunctionDef("space", cell_index(4, 3)),
    FunctionDef("enter", cell_index(4, 7)),
    FunctionDef("letters", cell_index(4, 0)),
    FunctionDef("digits", cell_index(4, 1)),
)


# ---------------------------------------------------------------------------
# specs
# ---------------------------------------------------------------------------


def default_layers() -> dict[Layer, LayerSpec]:
    letters = LayerSpec(
        layer=Layer.LETTERS,
        keys=tuple(KeyDef(ch, ActionKind.LETTER) for ch in LETTERS),
        optional=tuple(
            KeyDef(ch, ActionKind.SYMBOL) for ch in PUNCTUATION_WEIGHTS
        ),
        functions=LETTER_FUNCTIONS,
        sources=True,
        min_visible=len(LETTERS),
        fixed_weights=dict(PUNCTUATION_WEIGHTS),
    )
    digits = LayerSpec(
        layer=Layer.DIGITS,
        keys=tuple(
            KeyDef(ch, ActionKind.DIGIT if ch.isdigit() else ActionKind.SYMBOL,
                   cell=cell_index(*row_col))
            for ch, row_col in DIGIT_CELLS.items()
        ),
        functions=DIGIT_FUNCTIONS,
        sources=False,
        min_visible=len(DIGIT_KEYS),
        fix_functions=True,
        fixed_weights=dict(DIGIT_WEIGHTS),
    )
    symbols = LayerSpec(
        layer=Layer.SYMBOLS,
        keys=tuple(
            KeyDef(ch, ActionKind.SYMBOL, home=cell_index(*_SYMBOL_HOMES[i]))
            for i, ch in enumerate(SYMBOLS)
        ),
        functions=SYMBOL_FUNCTIONS,
        sources=False,
        min_visible=len(SYMBOLS),
        fixed_weights=dict(SYMBOL_WEIGHTS),
    )
    return {spec.layer: spec for spec in (letters, digits, symbols)}


def validate_layers(layers: Mapping[Layer, LayerSpec], cells: int = CELLS) -> None:
    """Raise ``LayerError`` unless every layer can be projected in full."""
    if set(layers) != set(Layer):
        raise LayerError(f"layers must cover {[m.value for m in Layer]}")

    for layer, spec in layers.items():
        name = layer.value
        if len(spec.keys) + len(spec.functions) > cells:
            raise LayerError(
                f"{name}: {len(spec.keys)} keys + {len(spec.functions)} functions "
                f"do not fit in {cells} cells"
            )
        if spec.min_visible > len(spec.keys):
            raise LayerError(f"{name}: min_visible exceeds the key count")
        if spec.sources and not spec.keys:
            raise LayerError(f"{name}: a source layer needs keys to fall back to")

        ids = [f"key:{key.ch}" for key in spec.keys]
        ids += [f"opt:{key.ch}" for key in spec.optional]
        ids += [f"fn:{fn.name}" for fn in spec.functions]
        if len(ids) != len(set(ids)):
            raise LayerError(f"{name}: duplicate ids")

        fixed = [key.cell for key in spec.keys if key.cell is not None]
        fixed += [
            fn.home for fn in spec.functions if spec.fix_functions and fn.home is not None
        ]
        if len(fixed) != len(set(fixed)):
            raise LayerError(f"{name}: two keys share a fixed cell")
        if any(not 0 <= cell < cells for cell in fixed):
            raise LayerError(f"{name}: fixed cell out of range")

        for home in [key.home for key in spec.keys] + [
            fn.home for fn in spec.functions
        ]:
            if home is not None and not 0 <= home < cells:
                raise LayerError(f"{name}: home cell {home} out of range")

        for key in spec.keys:
            if key.kind is not ActionKind.LETTER and key.ch not in spec.fixed_weights:
                raise LayerError(f"{name}: key {key.ch!r} has no weight")

    letters = layers[Layer.LETTERS]
    if [key.ch for key in letters.keys] != list(LETTERS):
        raise LayerError("letters layer must hold a-z exactly once")

    for layer in (Layer.DIGITS, Layer.SYMBOLS):
        chars = [key.ch for key in layers[layer].keys]
        if len(chars) != len(set(chars)):
            raise LayerError(f"{layer.value}: duplicate character")
        if any(key.cell is None for key in layers[layer].keys) and layer is Layer.DIGITS:
            raise LayerError("digits layer keys must all have a fixed cell")
