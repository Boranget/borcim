"""Tests for the Sogou vocabulary pipeline (no network or corpus needed)."""

from __future__ import annotations

import gzip
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto" / "tools"))
sys.path.insert(0, str(ROOT / "proto"))

import build_vocab as bv  # noqa: E402
import fetch_vocab as fv  # noqa: E402
from adapters import setup_user_proto as sup  # noqa: E402

VALID = {"ni", "hao", "dian", "ying", "bi", "li", "yuan", "shen", "wo", "men", "mai", "cai"}


class TestParsing(unittest.TestCase):
    def test_parse_skips_header_and_malformed_rows(self) -> None:
        text = (
            "\ufeff# 词库名称: 测试\n"
            "# 分类: 影视\n"
            "你好\tni hao\t100\n"
            "电影\tdian ying\t90\n"
            "broken row without tabs\n"
            "坏行\tdian ying\tnot-a-number\n"
            "多列\tni hao\t1\textra\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_text(text, encoding="utf-8")
            rows = bv.parse(path)
        self.assertEqual(rows, [("你好", "ni hao", 100), ("电影", "dian ying", 90)])

    def test_parse_falls_back_to_gbk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gbk.txt"
            path.write_bytes("你好\tni hao\t5\n".encode("gbk"))
            rows = bv.parse(path)
        self.assertEqual(rows, [("你好", "ni hao", 5)])

    def test_normalise_code(self) -> None:
        self.assertEqual(bv.normalise_code("Lü  YOU"), "lv you")
        self.assertEqual(bv.normalise_code(" lv\tyou "), "lv you")

    def test_is_word(self) -> None:
        self.assertTrue(bv.is_word("你好"))
        self.assertTrue(bv.is_word("哔哩·哔哩"))
        self.assertFalse(bv.is_word("abc"))
        self.assertFalse(bv.is_word("你好1"))

    def test_valid_reading_checks_length_and_syllables(self) -> None:
        self.assertTrue(bv.valid_reading("你好", "ni hao", VALID))
        self.assertFalse(bv.valid_reading("你好", "ni", VALID))
        self.assertFalse(bv.valid_reading("你好", "ni xyz", VALID))
        self.assertFalse(bv.valid_reading("你好", "ni hao hao", VALID))


class TestEntries(unittest.TestCase):
    def test_common_entries_keep_frequency_and_drop_invalid(self) -> None:
        freq = {"你好": 500, "电影": 300, "火星词": 400, "短": 900, "英文": 900}
        with mock.patch.object(bv, "pinyin", side_effect=lambda w: {"你好": "ni hao", "电影": "dian ying", "火星词": "huo xing ci", "短": "duan", "英文": "ying wen"}[w]):
            entries, stats = bv.common_entries(freq, VALID)
        words = {word: weight for word, _, weight in entries}
        self.assertEqual(words, {"你好": 500, "电影": 300})
        self.assertEqual(stats["dropped"], 2)  # 火星词 and 英文 use unknown syllables

    def test_domain_entries_pick_the_common_reading_and_weight(self) -> None:
        rows = [
            ("你好", "ni hao", 1),
            ("你好", "ni hao", 1),
            ("电影", "dian ying", 1),
            ("电影", "dian yi", 1),
            ("哔哩哔哩", "bi li bi li", 1),
        ]
        with mock.patch.object(bv, "source_rows", return_value=[(Path("a.txt"), rows)]):
            entries, stats = bv.domain_entries(VALID, {"电影": 70})
        by_word = {word: (code, weight) for word, code, weight in entries}
        self.assertEqual(by_word["电影"], ("dian ying", 70))
        self.assertEqual(by_word["你好"], ("ni hao", bv.DOMAIN_WEIGHT))
        self.assertEqual(by_word["哔哩哔哩"], ("bi li bi li", bv.DOMAIN_WEIGHT))
        self.assertEqual(stats["files"], 1)

    def test_base_entries_keep_curated_words_at_a_low_weight(self) -> None:
        text = (
            "---\n"
            "name: luna_pinyin\n"
            "...\n"
            "你\tni\n"
            "你好\tni hao\n"
            "买菜\tmai cai\n"
            "坏词\tni xyz\n"
            "英文词\tying wen\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.dict.yaml"
            path.write_text(text, encoding="utf-8")
            with mock.patch.object(bv, "DICT", path):
                entries = bv.base_entries(VALID)
        self.assertEqual(
            entries,
            [("你好", "ni hao", bv.BASE_WEIGHT), ("买菜", "mai cai", bv.BASE_WEIGHT)],
        )

    def test_build_merges_without_losing_the_stronger_weight(self) -> None:
        freq = {"你好": 500}
        domain = [("你好", "ni hao", 2), ("电影", "dian ying", 2)]
        with (
            mock.patch.object(bv, "jieba_freq", return_value=freq),
            mock.patch.object(bv, "pinyin", return_value="ni hao"),
            mock.patch.object(bv, "base_entries", return_value=[("买菜", "mai cai", bv.BASE_WEIGHT)]),
            mock.patch.object(bv, "source_rows", return_value=[(Path("a.txt"), domain)]),
        ):
            entries, stats = bv.build(VALID)
        self.assertEqual(
            entries,
            [
                ("你好", "ni hao", 500),
                ("买菜", "mai cai", bv.BASE_WEIGHT),
                ("电影", "dian ying", bv.DOMAIN_WEIGHT),
            ],
        )
        self.assertEqual(stats["unique"], 3)

    def test_emit_json_roundtrip(self) -> None:
        entries = [("你好", "ni hao", 500), ("电影", "dian ying", 2)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json.gz"
            bv.emit_json(entries, path)
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        self.assertEqual(data["entries"], [list(e) for e in entries])
        self.assertEqual(data["meta"]["count"], 2)


class TestFetch(unittest.TestCase):
    def test_wanted_dirs_include_file_parents(self) -> None:
        dirs = fv.wanted_dirs()
        self.assertIn("娱乐休闲/电影电视", dirs)
        self.assertIn("娱乐休闲/流行音乐", dirs)  # only named files live there
        self.assertEqual(len(dirs), len(set(dirs)))

    def test_extract_keeps_only_wanted_directories(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("repo-master/娱乐休闲/电影电视/影视.txt", "你好\tni hao\t1\n")
            archive.writestr("repo-master/娱乐休闲/电影电视/说明.md", "ignore me")
            archive.writestr("repo-master/办公/文档.txt", "电影\tdian ying\t1\n")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with zipfile.ZipFile(buffer) as archive:
                count = fv.extract(archive, dest, ["娱乐休闲/电影电视"])
            self.assertEqual(count, 1)
            written = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
        self.assertEqual(written, ["娱乐休闲/电影电视/影视.txt"])


class TestInstall(unittest.TestCase):
    def _install(self, tmp: Path, enabled: str) -> Path:
        vocab = tmp / "vocab.json.gz"
        with gzip.open(vocab, "wt", encoding="utf-8") as fh:
            json.dump(
                {"entries": [["你好", "ni hao", 500], ["电影", "dian ying", 2]]}, fh
            )
        table = tmp / "borcim.extra.dict.yaml"
        with (
            mock.patch.object(sup, "DST", tmp),
            mock.patch.object(sup, "VOCAB", vocab),
            mock.patch.dict(os.environ, {"BORCIM_VOCAB": enabled}),
        ):
            sup.install_vocab()
        return table

    def test_install_vocab_writes_the_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table = self._install(Path(tmp), "1")
            text = table.read_text(encoding="utf-8")
        self.assertIn("name: borcim.extra", text)
        self.assertIn("sort: by_weight", text)
        self.assertIn("你好\tni hao\t500", text)
        self.assertIn("电影\tdian ying\t2", text)

    def test_install_vocab_can_be_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table = self._install(Path(tmp), "0")
            lines = table.read_text(encoding="utf-8").splitlines()
        self.assertIn("name: borcim.extra", lines)
        self.assertFalse(any("\t" in line for line in lines))

    def test_install_vocab_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table = self._install(Path(tmp), "1")
            first = table.stat().st_mtime_ns
            table.write_text("stale\n", encoding="utf-8")
            self._install(Path(tmp), "1")
            self.assertIn("你好\tni hao\t500", table.read_text(encoding="utf-8"))
            self.assertGreaterEqual(table.stat().st_mtime_ns, first)


if __name__ == "__main__":
    unittest.main()
