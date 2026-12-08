"""Text truth and the single sentence-boundary definition."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from core.text import (  # noqa: E402
    TextBuffer,
    at_sentence_start,
    ends_sentence,
    recordable,
    sentence_head,
)


class TextBufferTest(unittest.TestCase):
    def test_cursor_must_stay_inside(self) -> None:
        with self.assertRaises(ValueError):
            TextBuffer("abc", 4)
        with self.assertRaises(ValueError):
            TextBuffer("abc", -1)

    def test_at_clamps(self) -> None:
        self.assertEqual(TextBuffer.at("abc", 99).cursor, 3)
        self.assertEqual(TextBuffer.at("abc", -5).cursor, 0)
        self.assertEqual(TextBuffer.at("abc").cursor, 3)

    def test_insert_moves_the_caret(self) -> None:
        buffer = TextBuffer.at("ab", 1).insert("X")
        self.assertEqual(buffer.text, "aXb")
        self.assertEqual(buffer.cursor, 2)

    def test_backspace_deletes_before_the_caret(self) -> None:
        self.assertEqual(TextBuffer.at("abc", 2).backspace().text, "ac")
        self.assertEqual(TextBuffer.at("abc", 2).backspace().cursor, 1)
        self.assertEqual(TextBuffer.at("abc", 0).backspace().text, "abc")

    def test_slices(self) -> None:
        buffer = TextBuffer.at("hello", 2)
        self.assertEqual(buffer.before, "he")
        self.assertEqual(buffer.after, "llo")


class BoundaryTest(unittest.TestCase):
    def test_terminators_end_a_sentence(self) -> None:
        for ch in "。！？!?…\n\r":
            with self.subTest(ch=ch):
                self.assertTrue(ends_sentence("好" + ch))

    def test_clause_marks_do_not(self) -> None:
        for ch in "，、；：,;:":
            with self.subTest(ch=ch):
                self.assertFalse(ends_sentence("好" + ch))
                self.assertFalse(at_sentence_start("好" + ch))

    def test_sentence_start(self) -> None:
        self.assertTrue(at_sentence_start(""))
        self.assertTrue(at_sentence_start("你好。"))
        self.assertTrue(at_sentence_start("你好！"))
        self.assertFalse(at_sentence_start("你好，"))
        self.assertFalse(at_sentence_start("你好"))

    def test_sentence_head(self) -> None:
        self.assertEqual(sentence_head("我想看电影"), "我想看电影")
        self.assertEqual(sentence_head("你好。我想看电影"), "我想看电影")
        self.assertEqual(sentence_head("你好。"), "")

    def test_recordable(self) -> None:
        self.assertEqual(recordable(TextBuffer.at("你好。我想看电影")), "我想看电影")
        self.assertIsNone(recordable(TextBuffer.at("你好。")))
        self.assertIsNone(recordable(TextBuffer.at("好。")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
