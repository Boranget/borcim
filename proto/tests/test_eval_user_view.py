"""The user-view regression tool, independent of RIME."""

from __future__ import annotations

import contextlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "proto", ROOT / "proto" / "tools", ROOT / "proto" / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import eval_user_view as uv  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Mode  # noqa: E402
from fakes import FakeBackend, FakeProvider, FakeScoring  # noqa: E402


def build(chinese_words=None) -> Session:
    return Session(
        services={
            Mode.CHINESE: ModeServices(
                backend=FakeBackend(words=chinese_words or {}),
                scoring=FakeScoring(),
                provider=FakeProvider(),
            ),
            Mode.ENGLISH: ModeServices(
                backend=FakeBackend(words={"hi": ("hi",)}),
                scoring=FakeScoring(),
                provider=FakeProvider(),
            ),
        }
    )


class PublicViewTest(unittest.TestCase):
    def test_public_state_strips_private_projection_fields(self) -> None:
        session = build(chinese_words={"ni": ("你",)})
        state = uv.public_state(session)
        self.assertEqual(list(state), list(uv.PUBLIC_STATE_KEYS))
        self.assertNotIn("counts", state)
        self.assertNotIn("event", state)
        self.assertTrue(state["cells"])
        for cell in state["cells"]:
            self.assertEqual(list(cell), list(uv.PUBLIC_CELL_KEYS))
            self.assertNotIn("id", cell)
            self.assertNotIn("weight", cell)

    def test_connection_accepts_only_key_messages(self) -> None:
        session = build()
        conn = uv.ViewConnection(session)
        before = conn.receive_json()
        with self.assertRaises(ValueError):
            conn.send_json({"type": "click", "action": "letter:n"})
        with self.assertRaises(ValueError):
            conn.send_json({"type": "key", "key": 1})
        with self.assertRaises(ValueError):
            conn.send_json({"type": "key", "key": ""})
        conn.send_json({"type": "key", "key": "2"})
        self.assertEqual(conn.receive_json(), before)

    def test_user_navigates_and_picks_candidate_from_public_cells(self) -> None:
        session = build(chinese_words={"64": ("泥", "你")})
        user = uv.User(uv.ViewConnection(session))
        uv.switch_keypad(user, "t9")
        user.key("6")
        user.key("4")
        self.assertEqual(user.state["preedit"], "64")
        self.assertTrue(uv.pick_candidate(user, "你"))
        self.assertEqual(user.state["committed"], "你")
        self.assertGreater(user.keys, 2)
        self.assertGreater(user.arrows, 0)

    def test_key_budget_stops_runaway_scenarios(self) -> None:
        user = uv.User(uv.ViewConnection(build()), max_keys=1)
        user.key("2")
        with self.assertRaises(uv.KeyBudgetExceeded):
            user.key("3")
        self.assertEqual(user.keys, 1)


class RunnerTest(unittest.TestCase):
    def test_registry_names_are_unique_and_known_scenarios_selectable(self) -> None:
        names = [scenario.name for scenario in uv.SCENARIOS]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("wrong-candidate", uv.SCENARIOS_BY_NAME)
        self.assertIn("full26-digit", uv.SCENARIOS_BY_NAME)

    def test_full26_digit_noop_scenario_passes_on_fake_session(self) -> None:
        @contextlib.contextmanager
        def make_user():
            yield uv.User(uv.ViewConnection(build()))

        scenario = uv.SCENARIOS_BY_NAME["full26-digit"]
        result = uv.run_scenario(scenario, make_user)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.keys, 1)
        self.assertEqual(result.digit_keys, 1)

    def test_digit_and_symbol_scenarios_check_clean_controls_on_fake_session(self) -> None:
        @contextlib.contextmanager
        def make_user():
            yield uv.User(uv.ViewConnection(build()))

        for name in ("digit-layer", "t9-symbols"):
            with self.subTest(scenario=name):
                result = uv.run_scenario(uv.SCENARIOS_BY_NAME[name], make_user)
                self.assertTrue(result.ok, result.error)
                self.assertIn("layer", result.final)

    def test_failed_scenario_reports_error_trace_and_final_state(self) -> None:
        def fail(user: uv.User) -> None:
            user.notes.append("about to fail")
            user.trace.append("some action")
            raise AssertionError("boom")

        @contextlib.contextmanager
        def make_user():
            yield uv.User(uv.ViewConnection(build()))

        result = uv.run_scenario(uv.Scenario("bad", "failure path", fail), make_user)
        self.assertFalse(result.ok)
        self.assertIn("AssertionError: boom", result.error or "")
        self.assertEqual(result.notes, ["about to fail"])
        self.assertEqual(result.trace, ["some action"])
        self.assertEqual(result.final["committed"], "")
        report = uv.report_dict([result])
        self.assertFalse(report["ok"])
        self.assertEqual(report["summary"]["passed"], 0)

    def test_corpus_rows_expand_to_full_and_t9_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "titles.tsv"
            path.write_text(
                "# target\ttag\tsource\n八仙！\tfilm:2026\tsrc\n\n逐玉\ttv\n无标签\n",
                encoding="utf-8",
            )
            scenarios = uv.load_target_scenarios(path)
        self.assertEqual(
            [scenario.name for scenario in scenarios],
            [
                "title-01-full",
                "title-01-t9",
                "title-02-full",
                "title-02-t9",
                "title-03-full",
                "title-03-t9",
            ],
        )
        self.assertIn("八仙！", scenarios[0].title)
        self.assertIn("（film:2026）", scenarios[0].title)
        self.assertIn("九键数字键", scenarios[1].title)
        self.assertIn("逐玉", scenarios[3].title)
        self.assertIn("（tv）", scenarios[3].title)
        self.assertEqual(scenarios[4].title, "26 键：无标签")
        self.assertEqual(scenarios[5].title, "九键数字键：无标签")

    def test_empty_corpus_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.tsv"
            path.write_text("# only comments\n\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                uv.load_target_scenarios(path)
            with self.assertRaises(ValueError):
                uv.load_target_scenarios(Path(tmp) / "missing.tsv")

    def test_corpus_scenario_runs_through_public_view_on_fake_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "titles.tsv"
            path.write_text("你\tfilm:test\tsrc\n", encoding="utf-8")
            scenarios = uv.load_target_scenarios(path)

        @contextlib.contextmanager
        def make_user():
            yield uv.User(
                uv.ViewConnection(
                    build(chinese_words={"ni": ("你",), "64": ("你",)})
                )
            )

        for scenario in scenarios:
            result = uv.run_scenario(scenario, make_user)
            self.assertTrue(result.ok, f"{scenario.name}: {result.error}")
            self.assertEqual(result.final["committed"], "你")
            if scenario.name.endswith("-t9"):
                self.assertGreater(result.digit_keys, 0)
            else:
                self.assertEqual(result.digit_keys, 0)


if __name__ == "__main__":
    unittest.main()
