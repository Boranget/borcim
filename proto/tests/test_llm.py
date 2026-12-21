"""LLM completion helpers: cleaning, debounce, latest-context-wins."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTO))

from adapters.qwen import AsyncCompleter, _clean  # noqa: E402
from adapters.phrase_store import Suggestion  # noqa: E402


class TestClean(unittest.TestCase):
    def test_keeps_short_chinese_phrase(self) -> None:
        self.assertEqual(_clean("去公园\n我明天去", "我明天下午"), "去公园")

    def test_cuts_at_punctuation(self) -> None:
        self.assertEqual(_clean("怎么样？____", "今天天气"), "怎么样")

    def test_rejects_echo_and_non_chinese(self) -> None:
        self.assertEqual(_clean("我想看", "我想看"), "")
        self.assertEqual(_clean("hello", "你好"), "")
        self.assertEqual(_clean("5点去", "明天"), "")
        self.assertEqual(_clean("好的", "好的谢谢"), "")

    def test_single_character_continuation_is_kept(self) -> None:
        # After 今天天气, "好" is worth a whole pinyin syllable.
        self.assertEqual(_clean("好", "今天天气"), "好")
        self.assertEqual(_clean("的", "我想"), "的")


class FakeCompleter:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def suggest(self, before: str, after: str = "", limit: int = 3) -> list[Suggestion]:
        self.calls.append(before)
        time.sleep(0.02)
        return [Suggestion(f"{before}!", f"{before}!", 0.1, "AI")]


class TestAsyncCompleter(unittest.TestCase):
    def test_only_the_latest_context_is_delivered(self) -> None:
        fake = FakeCompleter()
        results: list[tuple[str, list[Suggestion]]] = []
        done = threading.Event()

        def on_result(context: str, items: list[Suggestion]) -> None:
            results.append((context, items))
            done.set()

        worker = AsyncCompleter(fake, on_result, debounce=0.05)
        try:
            for context in ("我", "我明", "我明天"):
                worker.request(context)
            self.assertTrue(done.wait(2.0))
            time.sleep(0.3)
        finally:
            worker.stop()
        self.assertEqual([r[0] for r in results], ["我明天"])
        self.assertNotIn("我", fake.calls)
        self.assertNotIn("我明", fake.calls)

    def test_stop_while_a_context_is_waiting_ends_the_worker(self) -> None:
        fake = FakeCompleter()
        worker = AsyncCompleter(fake, lambda *_: None, debounce=0.2)
        worker.request("first")
        for _ in range(100):
            if worker._queue.empty():
                break
            time.sleep(0.005)
        self.assertTrue(worker._queue.empty(), "worker should have taken 'first'")
        worker.request("second")
        worker.stop()
        worker._thread.join(1.0)
        self.assertFalse(worker._thread.is_alive())
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
