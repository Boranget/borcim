"""End-to-end check that the whole flow is reachable with five keys only.

Every action below is performed with arrow keys and Enter; nothing is clicked.
"""

from __future__ import annotations

import sys
import unittest
from collections import deque
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from engine import InputEngine  # noqa: E402
from layout import CELLS, cell_xy, neighbour  # noqa: E402
from pinyin_model import PinyinLetterModel  # noqa: E402
from rime_bridge import RimeBridge  # noqa: E402
from setup_user_proto import setup_user_proto  # noqa: E402

DIRECTIONS = ("up", "down", "left", "right")
DELTA = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def path_to(engine: InputEngine, target: int) -> list[str]:
    """Shortest arrow sequence from the current focus to ``target``."""
    start = engine.focus
    if start == target:
        return []
    seen = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for direction in DIRECTIONS:
            nxt = neighbour(cell, direction)
            if nxt in seen:
                continue
            seen[nxt] = (cell, direction)
            if nxt == target:
                queue.clear()
                path = []
                node = nxt
                while seen[node] is not None:
                    node, step = seen[node]
                    path.append(step)
                return list(reversed(path))
            queue.append(nxt)
    raise AssertionError(f"no path {start} -> {target}")


def find(engine: InputEngine, action_id: str) -> int:
    for i, action in enumerate(engine.cells):
        if action.id == action_id:
            return i
    raise AssertionError(f"{action_id} not on grid: {[a.id for a in engine.cells]}")


def steer(engine: InputEngine, action_id: str) -> None:
    """Reach a bubble with arrows and confirm it with Enter."""
    for direction in path_to(engine, find(engine, action_id)):
        engine.key(direction)
    engine.key("enter")


class TestFiveKeysOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        setup_user_proto()
        cls.model = PinyinLetterModel.from_dict()
        cls.bridge = RimeBridge()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.bridge.finalize()

    def setUp(self) -> None:
        self.sid = self.bridge.create_session()
        self.engine = InputEngine(self.bridge, self.sid, self.model)

    def tearDown(self) -> None:
        self.bridge.destroy_session(self.sid)

    def test_type_commit_and_associate_with_arrows(self) -> None:
        for ch in "nihao":
            steer(self.engine, f"letter:{ch}")
            row, col = cell_xy(self.engine.focus)
            self.assertTrue(0 <= row < 5 and 0 <= col < 8)

        self.assertEqual(self.engine.preedit, "ni hao")
        top = self.engine.candidates[0].text
        self.assertEqual(self.engine.cells[self.engine.focus].id, "cand:0")

        # Enter on cand:0 commits the best candidate.
        self.engine.key("enter")
        self.assertEqual(self.engine.committed, top)
        self.assertFalse(self.engine.preedit)

        # Association bubbles compete for the ring around the focus.
        assoc = next((a for a in self.engine.cells if a.kind == "association"), None)
        self.assertIsNotNone(assoc, "predict should surface associations on the grid")
        steer(self.engine, assoc.id)
        self.assertTrue(self.engine.committed.startswith(top))
        self.assertGreater(len(self.engine.committed), len(top))

    def test_every_arrow_move_keeps_focus_in_bounds(self) -> None:
        for _ in range(60):
            for direction in DIRECTIONS:
                self.engine.key(direction)
                index = self.engine.focus
                self.assertGreaterEqual(index, 0)
                self.assertLess(index, CELLS)
                col, row = cell_xy(index)
                self.assertTrue(0 <= col < 8)
                self.assertTrue(0 <= row < 5)

    def test_focus_always_holds_most_likely_candidate(self) -> None:
        for ch in "shi":
            steer(self.engine, f"letter:{ch}")
        best = self.engine.candidates[0].text
        self.assertEqual(self.engine.cells[self.engine.focus].label, best)


if __name__ == "__main__":
    unittest.main(verbosity=2)
