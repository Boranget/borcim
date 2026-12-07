"""Build the word list behind ``borcim.extra.dict.yaml``.

Two sources are merged:

* **Everyday words** come from jieba's frequency table (349k words with corpus
  counts).  The stock luna_pinyin table has no weights, so RIME ranks word
  candidates by Unicode order and composes 医院 as 义园.  Giving common words
  their real frequency fixes that without hand-writing a lexicon.
* **Domain words** come from Sogou cell dictionaries mirrored at
  ``zispace/ciku-ime-sogou``.  They are stored as ``text<TAB>pinyin<TAB>rank``,
  so the pinyin is already correct.  The rank column is the *alphabetical*
  position for most of these files, so it is useless for picking the good
  entries: the manifest below names whole dictionaries instead.

The stock dictionary's own multi-character words are carried over at a low
weight, so a curated word whose jieba count is tiny (买菜) still beats a rare
domain entry for the same code.  A word that appears in several sources keeps
the highest weight, and pinyin comes from pypinyin (which resolves polyphones
such as 银行/行业) or from the cell dictionary.

Usage::

    python -X utf8 proto/tools/build_vocab.py --stats
    python -X utf8 proto/tools/build_vocab.py
    python -X utf8 proto/tools/build_vocab.py --emit-dict /tmp/extra.dict.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

try:  # build-time only; the runtime reads the generated table
    import jieba
    from pypinyin import lazy_pinyin
except ImportError:  # pragma: no cover - documented fallback
    jieba = None
    lazy_pinyin = None

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "ciku"
DICT = ROOT / "rime" / "data" / "luna_pinyin.dict.yaml"
OUT = ROOT / "proto" / "data" / "vocab.json.gz"

# The mirror is mostly small fan dictionaries (one file per film, game, anime,
# star), plus a few big general lists.  Small files are precise and cheap, so
# they are all included; the big ones are named here because their tails are
# mostly single-use names.
DIRS = (
    "娱乐休闲/电影电视",
    "娱乐休闲/明星",
    "娱乐休闲/流行音乐",
    "娱乐休闲/动漫",
    "电子游戏/网络游戏",
    "生活百科/日常",
    "生活百科/饮食",
    "城市信息/全国",
)
SMALL_FILE_LIMIT = 500

# Whole dictionaries to install even though they are large.  A directory
# includes every ``*.txt`` under it.  These are the living-room side of the
# mirror: what people search for on a TV (titles, stars, songs, anime, places,
# food) rather than office or medical terminology.  Add a path here and rebuild
# to extend the keyboard.
FILES = (
    "娱乐休闲/电影电视/影视.txt",
    "娱乐休闲/电影电视/电视剧名大全.txt",
    "娱乐休闲/明星/明星【官方推荐】.txt",
    "娱乐休闲/明星/歌手人名大全【官方推荐】.txt",
    "娱乐休闲/动漫/二次元必备词库【官方推荐】.txt",
    "娱乐休闲/动漫/动漫声优大全.txt",
    "娱乐休闲/流行音乐/流行歌曲.txt",
    "娱乐休闲/流行音乐/中文流行歌名.txt",
    "娱乐休闲/流行音乐/百度500歌曲及歌手.txt",
    "生活百科/日常/日常大词典.txt",
    "生活百科/饮食/饮食大全【官方推荐】.txt",
    "生活百科/饮食/中华美食.txt",
    "城市信息/全国/全国景区大全.txt",
    "城市信息/全国/中国高等教育名录数据.txt",
    "城市信息/全国/中国医院大全【官方推荐】.txt",
    "电子游戏/网络游戏/原神.txt",
    "电子游戏/网络游戏/【原神】游戏词库.txt",
)

MAX_WORD = 16
MIN_WORD = 2
COMMON_LIMIT = 45_000
COMMON_MIN_FREQ = 20

# Words that only live in a cell dictionary get a weight below the stock
# dictionary's curated words.  They are candidates, not guesses: for the same
# code a word luna_pinyin already lists wins, so 买菜 is not buried under 卖菜.
DOMAIN_WEIGHT = 1
# luna_pinyin has no word frequencies, but its multi-character rows are a
# curated IME list; keeping them just above the domain band preserves words
# that jieba's corpus happens to count only a handful of times (买菜).
BASE_WEIGHT = 2


def syllables() -> set[str]:
    """Valid pinyin syllables, taken from the single-character entries."""
    out: set[str] = set()
    with DICT.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or len(parts[0]) != 1:
                continue
            out.update(parts[1].split(" "))
    return {s for s in out if s and s.isascii() and s.isalpha()}


def is_word(text: str) -> bool:
    return all("\u4e00" <= ch <= "\u9fff" or ch in "·・—－" for ch in text)


def normalise_code(code: str) -> str:
    return " ".join(code.replace("ü", "v").split()).lower()


def pinyin(word: str) -> str | None:
    if lazy_pinyin is None:
        return None
    return normalise_code(" ".join(lazy_pinyin(word)))


def jieba_freq() -> dict[str, int]:
    """Word -> corpus count from the jieba dictionary shipped with the package."""
    if jieba is None:
        return {}
    path = Path(jieba.__file__).with_name("dict.txt")
    if not path.exists():
        return {}
    out: dict[str, int] = {}
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return out


def parse(path: Path) -> list[tuple[str, str, int]]:
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("gbk", "replace")
    rows: list[tuple[str, str, int]] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        word, code, weight = parts
        try:
            value = int(weight)
        except ValueError:
            continue
        rows.append((word.strip(), normalise_code(code), value))
    return rows


def valid_reading(word: str, code: str, valid: set[str]) -> bool:
    tokens = code.split(" ")
    return len(tokens) == len(word) and all(t in valid for t in tokens)


def source_rows() -> list[tuple[Path, list[tuple[str, str, int]]]]:
    """Files to install, with their parsed rows (each file is read once)."""
    out: list[tuple[Path, list]] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        if not path.is_file() or path in seen:
            return
        rows = parse(path)
        if rows:
            seen.add(path)
            out.append((path, rows))

    for name in DIRS:
        directory = CACHE / name
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*.txt")):
            if path in seen:
                continue
            rows = parse(path)
            if rows and len(rows) <= SMALL_FILE_LIMIT:
                seen.add(path)
                out.append((path, rows))
    for entry in FILES:
        path = CACHE / entry
        if path.is_dir():
            for child in sorted(path.rglob("*.txt")):
                add(child)
        else:
            add(path)
    return out


def base_entries(valid: set[str]) -> list[tuple[str, str, int]]:
    """Multi-character words from the stock dictionary, at ``BASE_WEIGHT``."""
    out: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    with DICT.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or "\t" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            word = parts[0]
            if word in seen or not (MIN_WORD <= len(word) <= MAX_WORD):
                continue
            if not is_word(word):
                continue
            code = normalise_code(parts[1])
            if not valid_reading(word, code, valid):
                continue
            seen.add(word)
            out.append((word, code, BASE_WEIGHT))
    return out


def common_entries(freq: dict[str, int], valid: set[str]) -> tuple[list, Counter]:
    stats: Counter = Counter()
    ranked = [
        (word, count)
        for word, count in freq.items()
        if MIN_WORD <= len(word) <= MAX_WORD
        and count >= COMMON_MIN_FREQ
        and is_word(word)
    ]
    ranked.sort(key=lambda item: -item[1])
    entries: list[tuple[str, str, int]] = []
    for word, count in ranked[: COMMON_LIMIT * 2]:
        code = pinyin(word)
        if code and valid_reading(word, code, valid):
            entries.append((word, code, count))
        else:
            stats["dropped"] += 1
        if len(entries) >= COMMON_LIMIT:
            break
    stats["kept"] = len(entries)
    return entries, stats


def domain_entries(valid: set[str], freq: dict[str, int]) -> tuple[list, Counter]:
    stats: Counter = Counter()
    readings: dict[str, Counter[str]] = {}
    for path, rows in source_rows():
        stats["files"] += 1
        for word, code, _ in rows:
            if not (MIN_WORD <= len(word) <= MAX_WORD) or not is_word(word):
                continue
            readings.setdefault(word, Counter())[code] += 1
    picked: list[tuple[str, str, int]] = []
    for word, codes in readings.items():
        code = next((c for c, _ in codes.most_common() if valid_reading(word, c, valid)), None)
        if code is None:
            stats["dropped"] += 1
            continue
        picked.append((word, code, freq.get(word, DOMAIN_WEIGHT)))
    stats["candidates"] = len(picked)
    return picked, stats


def build(valid: set[str]) -> tuple[list[tuple[str, str, int]], Counter]:
    freq = jieba_freq()
    stats: Counter = Counter(jieba_words=len(freq))
    common, common_stats = common_entries(freq, valid)
    base = base_entries(valid)
    domain, domain_stats = domain_entries(valid, freq)
    stats["common"] = common_stats["kept"]
    stats["base"] = len(base)
    stats["domain"] = len(domain)
    stats["domain_files"] = domain_stats["files"]
    stats["domain_dropped"] = domain_stats["dropped"]

    words: dict[str, tuple[str, str, int]] = {}
    for word, code, weight in common:
        words[word] = (word, code, weight)
    for word, code, weight in base:
        words.setdefault(word, (word, code, weight))
    for word, code, weight in domain:
        current = words.get(word)
        if current is None or weight > current[2]:
            words[word] = (word, code, weight)
    entries = sorted(words.values(), key=lambda e: (-e[2], e[0]))
    stats["unique"] = len(entries)
    return entries, stats


def emit_json(entries, path: Path) -> None:
    payload = {
        "meta": {
            "format": 1,
            "sources": list(FILES),
            "common_limit": COMMON_LIMIT,
            "count": len(entries),
        },
        "entries": [list(e) for e in entries],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KiB)")


def emit_dict(entries, path: Path) -> None:
    lines = [
        "---",
        "name: borcim.extra",
        'version: "1"',
        "sort: by_weight",
        "columns:",
        "  - text",
        "  - code",
        "  - weight",
        "...",
        "",
    ]
    lines += [f"{word}\t{code}\t{weight}" for word, code, weight in entries]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="word list for the RIME table")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--emit-dict", type=Path, metavar="PATH")
    args = parser.parse_args()

    valid = syllables()
    print(f"{len(valid)} pinyin syllables")
    entries, stats = build(valid)
    print(" ".join(f"{k}={v}" for k, v in stats.items()))
    if args.stats:
        return
    emit_json(entries, OUT)
    if args.emit_dict:
        emit_dict(entries, args.emit_dict)


if __name__ == "__main__":
    main()
