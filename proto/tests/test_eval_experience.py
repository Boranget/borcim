"""The nine-key evaluation driver helpers, independent of RIME."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "proto", ROOT / "proto" / "tools", ROOT / "proto" / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import eval_experience as ee  # noqa: E402
from adapters.candidate_context import CandidateContext  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Click, Mode  # noqa: E402
from core.state import Keypad  # noqa: E402
from fakes import FakeBackend, FakeProvider, FakeScoring  # noqa: E402


def build(after=None) -> Session:
    return Session(
        services={
            Mode.CHINESE: ModeServices(
                backend=FakeBackend(words={"ni": ("你",)}, after=after),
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


class T9CodeTest(unittest.TestCase):
    def test_phone_groups_and_case(self) -> None:
        self.assertEqual(ee.t9_code("wifi"), "9434")
        self.assertEqual(ee.t9_code("Hello"), "43556")
        self.assertEqual(ee.t9_code("hdmi"), "4364")
        self.assertEqual(ee.t9_code("a-b 9!"), "22")
        self.assertEqual(ee.t9_code("nba"), "622")

    def test_every_letter_maps_to_a_phone_digit(self) -> None:
        self.assertEqual(set(ee.t9_code("abcdefghijklmnopqrstuvwxyz")), set("23456789"))


class AssociationObservationTest(unittest.TestCase):
    def type_ni(self, session: Session) -> None:
        session.dispatch(Click("letter:n"))
        session.dispatch(Click("letter:i"))

    def test_matching_next_word_counts_as_a_hit(self) -> None:
        session = build(after={"你": ("好", "们")})
        self.type_ni(session)
        session.dispatch(Click("cand:0"))
        driver = ee.TimedDriver(session)
        ee.observe_associations(driver, "你好")
        self.assertEqual(driver.association_offers, 1)
        self.assertEqual(driver.association_hits, 1)

    def test_offered_but_non_matching_word_is_not_a_hit(self) -> None:
        session = build(after={"你": ("好", "们")})
        self.type_ni(session)
        session.dispatch(Click("cand:0"))
        driver = ee.TimedDriver(session)
        ee.observe_associations(driver, "你吗")
        self.assertEqual(driver.association_offers, 1)
        self.assertEqual(driver.association_hits, 0)

    def test_no_remaining_text_or_no_associations_is_ignored(self) -> None:
        session = build(after={"你": ("好",)})
        self.type_ni(session)
        session.dispatch(Click("cand:0"))
        driver = ee.TimedDriver(session)
        ee.observe_associations(driver, "你")
        self.assertEqual(driver.association_offers, 0)

        bare = build()
        self.type_ni(bare)
        bare.dispatch(Click("cand:0"))
        driver = ee.TimedDriver(bare)
        ee.observe_associations(driver, "你好")
        self.assertEqual(driver.association_offers, 0)


class LayoutIsolationTest(unittest.TestCase):
    def test_each_layout_gets_its_own_user_dir_and_bridge(self) -> None:
        created: list[Path] = []
        bridges: list[object] = []

        class FakeBridge:
            def __init__(self, *, user_data_dir: Path, log_dir: Path | None = None):
                self.user_dir = user_data_dir
                self.finalized = False
                bridges.append(self)

            def finalize(self) -> None:
                self.finalized = True

        with tempfile.TemporaryDirectory() as tmp:
            counter = {"n": 0}

            def isolated() -> Path:
                counter["n"] += 1
                root = Path(tmp) / f"run{counter['n']}"
                user_dir = root / "user_proto"
                user_dir.mkdir(parents=True)
                created.append(user_dir)
                return user_dir

            with (
                mock.patch.object(ee, "isolated_user_proto", side_effect=isolated),
                mock.patch.object(ee, "RimeBridge", FakeBridge),
                mock.patch.object(ee.PinyinLetterModel, "from_dict", return_value=None),
                mock.patch.object(ee.ContextModel, "load", return_value=None),
                mock.patch.object(
                    ee.CandidateContext, "shared", return_value=CandidateContext()
                ),
                mock.patch.object(ee.EnglishLexicon, "from_data", return_value=None),
            ):
                reports = ee.run(
                    [],
                    keypads=(Keypad.FULL, Keypad.T9),
                    digits=True,
                )

            self.assertEqual(set(reports), {"full", "t9"})
            self.assertEqual(len(created), 2)
            self.assertEqual(len(bridges), 2)
            self.assertNotEqual(created[0], created[1])
            self.assertEqual(
                [bridge.user_dir for bridge in bridges],  # type: ignore[attr-defined]
                created,
            )
            self.assertTrue(all(bridge.finalized for bridge in bridges))  # type: ignore[attr-defined]
            self.assertTrue(all(not path.parent.exists() for path in created))


if __name__ == "__main__":
    unittest.main()
