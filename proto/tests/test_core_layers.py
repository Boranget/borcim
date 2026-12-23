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
    T9_GROUPS,
    KeyDef,
    default_layers,
    validate_layers,
)
from core.state import Keypad, Layer  # noqa: E402


class DefaultLayerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.layers = default_layers()

    def test_default_config_is_valid(self) -> None:
        validate(default_config())

    def test_letters_are_complete_on_every_keypad(self) -> None:
        for keypad in Keypad:
            with self.subTest(keypad=keypad.value):
                letters = self.layers[(Layer.LETTERS, keypad)]
                self.assertEqual(
                    [member for key in letters.keys for member in key.members],
                    list(LETTERS),
                )
                self.assertTrue(all(key.kind is ActionKind.KEY for key in letters.keys))
        full = self.layers[(Layer.LETTERS, Keypad.FULL)]
        self.assertEqual([key.code for key in full.keys], list(LETTERS))
        self.assertEqual(len(full.keys), 26)

    def test_t9_groups_are_the_phone_keypad(self) -> None:
        t9 = self.layers[(Layer.LETTERS, Keypad.T9)]
        self.assertEqual(len(t9.keys), 8)
        self.assertEqual(
            [(key.code, key.label, key.members, key.hint) for key in t9.keys],
            [(digit, letters, tuple(letters), digit) for digit, letters in T9_GROUPS],
        )
        self.assertEqual(t9.min_visible, 8)

    def test_every_layer_fits(self) -> None:
        for (layer, keypad), spec in self.layers.items():
            with self.subTest(layer=layer.value, keypad=keypad.value):
                self.assertLessEqual(len(spec.keys) + len(spec.functions), CELLS)

    def test_symbols_fill_the_layer_exactly(self) -> None:
        for keypad in Keypad:
            symbols = self.layers[(Layer.SYMBOLS, keypad)]
            self.assertEqual(len(symbols.keys), 33)
            self.assertEqual(len(set(key.code for key in symbols.keys)), 33)
            self.assertLessEqual(len(symbols.keys) + len(symbols.functions), CELLS)
            self.assertEqual(
                [fn.name for fn in symbols.functions],
                ["backspace", "space", "enter", "letters", "digits"],
            )
            homes = [key.home for key in symbols.keys]
            self.assertEqual(len(homes), len(set(homes)))

    def test_mode_and_shift_only_appear_on_the_letters_layer(self) -> None:
        for keypad in Keypad:
            with self.subTest(keypad=keypad.value):
                for layer in (Layer.DIGITS, Layer.SYMBOLS):
                    names = [fn.name for fn in self.layers[(layer, keypad)].functions]
                    self.assertNotIn("mode", names)
                    self.assertNotIn("shift", names)
                    self.assertIn("letters", names)
                letter_names = [
                    fn.name
                    for fn in self.layers[(Layer.LETTERS, keypad)].functions
                ]
                self.assertIn("mode", letter_names)
                self.assertIn("shift", letter_names)
                digit_names = [
                    fn.name
                    for fn in self.layers[(Layer.DIGITS, keypad)].functions
                ]
                self.assertEqual(
                    digit_names,
                    ["backspace", "space", "enter", "letters", "symbols"],
                )

    def test_digit_keypad_is_fixed(self) -> None:
        for keypad in Keypad:
            digits = self.layers[(Layer.DIGITS, keypad)]
            self.assertEqual(len(digits.keys), 26)
            cells = [key.cell for key in digits.keys]
            self.assertTrue(all(cell is not None for cell in cells))
            self.assertEqual(len(cells), len(set(cells)))
            for key in digits.keys:
                row, col = DIGIT_CELLS[key.code]
                self.assertEqual(key.cell, cell_index(row, col))

    def test_only_the_letters_layer_sources(self) -> None:
        for keypad in Keypad:
            self.assertTrue(self.layers[(Layer.LETTERS, keypad)].sources)
            self.assertFalse(self.layers[(Layer.DIGITS, keypad)].sources)
            self.assertFalse(self.layers[(Layer.SYMBOLS, keypad)].sources)


class ValidationTest(unittest.TestCase):
    def test_reveal_steps_must_start_above_zero(self) -> None:
        steps = dict(default_config().reveal_steps)
        steps[Keypad.FULL] = (0, 10, 16)
        with self.assertRaises(ConfigError):
            validate(Config(reveal_steps=steps))

    def test_reveal_steps_must_increase(self) -> None:
        steps = dict(default_config().reveal_steps)
        steps[Keypad.T9] = (10, 16, 10)
        with self.assertRaises(ConfigError):
            validate(Config(reveal_steps=steps))

    def test_reveal_steps_must_cover_every_keypad(self) -> None:
        steps = dict(default_config().reveal_steps)
        steps.pop(Keypad.T9)
        with self.assertRaises(ConfigError):
            validate(Config(reveal_steps=steps))

    def test_fullpage_must_fit(self) -> None:
        with self.assertRaises(ConfigError):
            validate(Config(fullpage_candidates=CELLS))

    def test_layer_overflow_is_rejected(self) -> None:
        layers = default_layers()
        key = (Layer.SYMBOLS, Keypad.FULL)
        symbols = layers[key]
        extra = replace(
            symbols, keys=symbols.keys + (KeyDef("！", ActionKind.SYMBOL, "！"),)
        )
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, key: extra}))

    def test_duplicate_fixed_cell_is_rejected(self) -> None:
        layers = default_layers()
        key = (Layer.DIGITS, Keypad.FULL)
        digits = layers[key]
        first = digits.keys[0]
        second = replace(digits.keys[1], cell=first.cell)
        broken = replace(digits, keys=(first, second) + digits.keys[2:])
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, key: broken}))

    def test_missing_cell_on_the_keypad_is_rejected(self) -> None:
        layers = default_layers()
        key = (Layer.DIGITS, Keypad.FULL)
        digits = layers[key]
        broken = replace(
            digits, keys=(replace(digits.keys[0], cell=None),) + digits.keys[1:]
        )
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, key: broken}))

    def test_letters_layer_must_hold_a_to_z(self) -> None:
        layers = default_layers()
        key = (Layer.LETTERS, Keypad.FULL)
        letters = layers[key]
        broken = replace(letters, keys=letters.keys[:-1])
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, key: broken}))

    def test_t9_must_also_hold_a_to_z(self) -> None:
        layers = default_layers()
        key = (Layer.LETTERS, Keypad.T9)
        t9 = layers[key]
        first = replace(t9.keys[0], members=t9.keys[0].members[:-1])
        broken = replace(t9, keys=(first,) + t9.keys[1:])
        with self.assertRaises(ConfigError):
            validate(Config(layers={**layers, key: broken}))

    def test_missing_keypad_layer_is_rejected(self) -> None:
        layers = default_layers()
        layers.pop((Layer.LETTERS, Keypad.T9))
        with self.assertRaises(ValueError):
            validate_layers(layers)

    def test_validate_layers_is_directly_callable(self) -> None:
        with self.assertRaises(ValueError):
            validate_layers(
                {(Layer.LETTERS, Keypad.FULL): default_layers()[(Layer.LETTERS, Keypad.FULL)]}
            )

    def test_spec_must_match_its_keypad(self) -> None:
        layers = default_layers()
        key = (Layer.LETTERS, Keypad.T9)
        layers[key] = replace(layers[key], keypad=Keypad.FULL)
        with self.assertRaises(ValueError):
            validate_layers(layers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
