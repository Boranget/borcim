"""The nine-key evaluation driver helpers, independent of RIME."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "proto", ROOT / "proto" / "tools", ROOT / "proto" / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import eval_experience as ee  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Click, Mode  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
