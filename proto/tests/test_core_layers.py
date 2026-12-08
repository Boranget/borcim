"""Layer data and startup validation."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from core.actions import ActionKind  # noqa: E402
from core.config import Config, ConfigError, default_config, validate  # noqa: E402
from core.grid import CELLS, cell_index  # noqa: E402
from core.layers import (  # noqa: E402
    DIGIT_CELLS,
    LETTERS,
    SYMBOLS,
    KeyDef,
    default_layers,
    validate_layers,
)
from core.state import Layer  # noqa: E402


class DefaultLayerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.layers = default_layers()

    def test_default_config_is_valid(self) -> None:
        validate(default_config())

    def test_letters_are_complete(self) -> None:
        letters = self.layers[Layer.LETTERS]
        self.assertEqual([key.ch for key in letters.keys], list(LETTERS))
        self.assertEqual(len(letters.keys), 26)

    def test_every_layer_fits(self) -> None:
        for layer, spec in self.layers.items():
            with self.subTest(layer=layer.value):
                self.assertLessEqual(len(spec.keys) + len(spec.functions), CELLS)

    def test_symbols_fill_the_layer_exactly(self) -> None:
        symbols = self.layers[Layer.SYMBOLS]
        self.assertEqual(len(symbols.keys), 33)
        self.assertEqual(len(set(key.ch for key in symbols.keys)), 33)
        self.assertEqual(len(symbols.keys) + len(symbols.functions), CELLS)
        homes = [key.home for key in symbols.keys]
        self.assertEqual(len(homes), len(set(homes)))

    def test_digit_keypad_is_fixed(self) -> None:
        digits = self.layers[Layer.DIGITS]
        self.assertEqual(len(digits.keys), 26)
        cells = [key.cell for key in digits.keys]
        self.assertTrue(all(cell is not None for cell in cells))
        self.assertEqual(len(cells), len(set(cells)))
        for key in digits.keys:
            row, col = DIGIT_CELLS[key.ch]
            self.assertEqual(key.cell, cell_index(row, col))

    def test_only_the_letters_layer_sources(self) -> None:
        self.assertTrue(self.layers[Layer.LETTERS].sources)
        self.assertFalse(self.layers[Layer.DIGITS].sources)
        self.assertFalse(self.layers[Layer.SYMBOLS].sources)


class ValidationTest(unittest.TestCase):
    def test_reveal_steps_must_start_at_the_ring(self) -> None:
        with self.assertRaises(ConfigError):
            validate(Config(reveal_steps=(10, 16)))

    def test_reveal_steps_must_increase(self) -> None:
        with self.assertRaises(ConfigError):
            validate(Config(reveal_steps=(4, 16, 10)))

    def test_fullpage_must_fit(self) -> None:
        with self.assertRaises(ConfigError):
            validate(Config(fullpage_candidates=CELLS))

    def test_layer_overflow_is_rejected(self) -> None:
        layers = default_layers()
        symbols = layers[Layer.SYMBOLS]
        extra = replace(symbols, keys=symbols.keys + (KeyDef("！", ActionKind.SYMBOL),))
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, Layer.SYMBOLS: extra}))

    def test_duplicate_fixed_cell_is_rejected(self) -> None:
        layers = default_layers()
        digits = layers[Layer.DIGITS]
        first = digits.keys[0]
        second = replace(digits.keys[1], cell=first.cell)
        broken = replace(digits, keys=(first, second) + digits.keys[2:])
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, Layer.DIGITS: broken}))

    def test_missing_cell_on_the_keypad_is_rejected(self) -> None:
        layers = default_layers()
        digits = layers[Layer.DIGITS]
        broken = replace(
            digits, keys=(replace(digits.keys[0], cell=None),) + digits.keys[1:]
        )
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, Layer.DIGITS: broken}))

    def test_letters_layer_must_hold_a_to_z(self) -> None:
        layers = default_layers()
        letters = layers[Layer.LETTERS]
        broken = replace(letters, keys=letters.keys[:-1])
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, Layer.LETTERS: broken}))

    def test_validate_layers_is_directly_callable(self) -> None:
        with self.assertRaises(ValueError):
            validate_layers({Layer.LETTERS: default_layers()[Layer.LETTERS]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
