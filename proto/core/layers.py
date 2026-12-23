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
from .state import Keypad, Layer


@dataclass(frozen=True)
class KeyDef:
    # ``code`` is what the backend receives; ``label`` is what the bubble shows
    # and ``members`` are the language letters this key stands for.
    code: str
    kind: ActionKind
    label: str
    members: tuple[str, ...] = ()
    hint: str = ""
    cell: int | None = None
    home: int | None = None


@dataclass(frozen=True)
class FunctionDef:
    name: str
    home: int | None = None


@dataclass(frozen=True)
class LayerSpec:
    layer: Layer
    keypad: Keypad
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

# The phone keypad is the one fixed input layout: 2-9 each stand for a group.
T9_GROUPS: tuple[tuple[str, str], ...] = (
    ("2", "abc"),
    ("3", "def"),
    ("4", "ghi"),
    ("5", "jkl"),
    ("6", "mno"),
    ("7", "pqrs"),
    ("8", "tuv"),
    ("9", "wxyz"),
)

FULL_LETTER_KEYS = tuple(
    KeyDef(code=ch, kind=ActionKind.KEY, label=ch, members=(ch,))
    for ch in LETTERS
)
T9_LETTER_KEYS = tuple(
    KeyDef(
        code=digit,
        kind=ActionKind.KEY,
        label=letters,
        members=tuple(letters),
        hint=digit,
    )
    for digit, letters in T9_GROUPS
)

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
    FunctionDef("keypad", None),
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
# Mode and case only change letters, so they stay on the letters layer.  On
# digits/symbols they would be hidden state toggles, and ``abc`` (shift) would
# even share its label with the ``abc`` (letters) way back.  Only ``letters``
# returns from this layer.
DIGIT_FUNCTIONS = (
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
    FunctionDef("backspace", cell_index(0, 7)),
    FunctionDef("space", cell_index(4, 3)),
    FunctionDef("enter", cell_index(4, 7)),
    FunctionDef("letters", cell_index(4, 0)),
    FunctionDef("digits", cell_index(4, 1)),
)


# ---------------------------------------------------------------------------
# specs
# ---------------------------------------------------------------------------


def default_layers() -> dict[tuple[Layer, Keypad], LayerSpec]:
    layers: dict[tuple[Layer, Keypad], LayerSpec] = {}
    for keypad, letter_keys in (
        (Keypad.FULL, FULL_LETTER_KEYS),
        (Keypad.T9, T9_LETTER_KEYS),
    ):
        layers[(Layer.LETTERS, keypad)] = LayerSpec(
            layer=Layer.LETTERS,
            keypad=keypad,
            keys=letter_keys,
            optional=tuple(
                KeyDef(code=ch, kind=ActionKind.SYMBOL, label=ch)
                for ch in PUNCTUATION_WEIGHTS
            ),
            functions=LETTER_FUNCTIONS,
            sources=True,
            min_visible=len(letter_keys),
            fixed_weights=dict(PUNCTUATION_WEIGHTS),
        )
        layers[(Layer.DIGITS, keypad)] = LayerSpec(
            layer=Layer.DIGITS,
            keypad=keypad,
            keys=tuple(
                KeyDef(
                    code=ch,
                    kind=ActionKind.DIGIT if ch.isdigit() else ActionKind.SYMBOL,
                    label=ch,
                    cell=cell_index(*row_col),
                )
                for ch, row_col in DIGIT_CELLS.items()
            ),
            functions=DIGIT_FUNCTIONS,
            sources=False,
            min_visible=len(DIGIT_KEYS),
            fix_functions=True,
            fixed_weights=dict(DIGIT_WEIGHTS),
        )
        layers[(Layer.SYMBOLS, keypad)] = LayerSpec(
            layer=Layer.SYMBOLS,
            keypad=keypad,
            keys=tuple(
                KeyDef(
                    code=ch,
                    kind=ActionKind.SYMBOL,
                    label=ch,
                    home=cell_index(*_SYMBOL_HOMES[i]),
                )
                for i, ch in enumerate(SYMBOLS)
            ),
            functions=SYMBOL_FUNCTIONS,
            sources=False,
            min_visible=len(SYMBOLS),
            fixed_weights=dict(SYMBOL_WEIGHTS),
        )
    return layers


def validate_layers(
    layers: Mapping[tuple[Layer, Keypad], LayerSpec], cells: int = CELLS
) -> None:
    """Raise ``LayerError`` unless every layer and keypad can be projected."""
    expected = {(layer, keypad) for layer in Layer for keypad in Keypad}
    if set(layers) != expected:
        raise LayerError(
            "layers must cover every layer and keypad: "
            + ", ".join(f"{layer.value}/{keypad.value}" for layer, keypad in sorted(
                expected, key=lambda item: (item[0].value, item[1].value)
            ))
        )

    for (layer, keypad), spec in layers.items():
        name = f"{layer.value}/{keypad.value}"
        if spec.layer is not layer or spec.keypad is not keypad:
            raise LayerError(f"{name}: spec does not match its layer and keypad")
        if len(spec.keys) + len(spec.functions) > cells:
            raise LayerError(
                f"{name}: {len(spec.keys)} keys + {len(spec.functions)} functions "
                f"do not fit in {cells} cells"
            )
        if spec.min_visible > len(spec.keys):
            raise LayerError(f"{name}: min_visible exceeds the key count")
        if spec.sources and not spec.keys:
            raise LayerError(f"{name}: a source layer needs keys to fall back to")

        ids = [f"key:{key.code}" for key in spec.keys]
        ids += [f"opt:{key.code}" for key in spec.optional]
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

        for key in list(spec.keys) + list(spec.optional):
            if key.kind is not ActionKind.KEY and key.code not in spec.fixed_weights:
                raise LayerError(f"{name}: key {key.code!r} has no weight")

    for keypad in Keypad:
        spec = layers[(Layer.LETTERS, keypad)]
        if not spec.sources:
            raise LayerError(f"letters/{keypad.value}: must source candidates")
        if any(key.kind is not ActionKind.KEY for key in spec.keys):
            raise LayerError(f"letters/{keypad.value}: every key must be an input key")
        codes = [key.code for key in spec.keys]
        if len(codes) != len(set(codes)):
            raise LayerError(f"letters/{keypad.value}: duplicate key code")
        if any(not key.label or not key.members for key in spec.keys):
            raise LayerError(f"letters/{keypad.value}: every key needs a label and members")
        members = [member for key in spec.keys for member in key.members]
        if members != list(LETTERS):
            raise LayerError(f"letters/{keypad.value}: keys must cover a-z exactly once")

    for keypad in Keypad:
        for layer in (Layer.DIGITS, Layer.SYMBOLS):
            spec = layers[(layer, keypad)]
            chars = [key.code for key in spec.keys]
            if len(chars) != len(set(chars)):
                raise LayerError(f"{layer.value}/{keypad.value}: duplicate character")
            if any(key.cell is None for key in spec.keys) and layer is Layer.DIGITS:
                raise LayerError(
                    f"digits/{keypad.value}: digits layer keys must all have a fixed cell"
                )
