"""Measure where a word lands in the candidate list for its own pinyin.

This is the vocabulary counterpart of ``eval_first_letters.py``: it answers
"does installing the domain word list cost anything for everyday typing, and
what does it buy for domain words?".

Usage::

    python -X utf8 proto/tools/eval_vocab.py
    $env:BORCIM_VOCAB='0'; python -X utf8 proto/tools/eval_vocab.py

Stop the server first: RIME keeps a lock on the user directory.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from adapters.rime_bridge import RimeBridge  # noqa: E402
from adapters.setup_user_proto import setup_user_proto  # noqa: E402

DICT = ROOT / "rime" / "data" / "luna_pinyin.dict.yaml"

# Everyday words: the keyboard must not get worse for these.  The pinyin is
# looked up in the stock dictionary, so this list only needs the characters.
# 买菜 is deliberately kept although no source has it (jieba counts it 3 times,
# the 2015 mirror never lists it): it marks the boundary of the vocabulary.
COMMON = """
你好 我们 今天 明天 现在 什么 怎么 可以 知道 觉得 时候 已经 因为 所以
但是 如果 喜欢 电影 音乐 电话 电视 吃饭 睡觉 上班 下班 天气 朋友 孩子
妈妈 爸爸 谢谢 对不起 再见 学校 公司 手机 电脑 漂亮 高兴 生气 回家
喝水 开车 买菜 做饭 洗澡 上班 下班 周末 旅游 医院 银行 超市 快递
""".split()

# Domain words that a living-room keyboard should know.
DOMAIN = """
庆余年 甄嬛传 赵丽颖 肖战 周杰伦 稻香 火影忍者 咒术回战 奥特曼
英雄联盟 王者荣耀 原神 哔哩哔哩 长安十二时辰 流浪地球 三体 狂飙
螺蛳粉 五香牛肉 潮汕牛肉火锅 孤勇者
""".split()


def base_readings() -> dict[str, str]:
    """Word -> pinyin for the words the stock dictionary actually lists."""
    out: dict[str, str] = {}
    with DICT.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or len(parts[0]) < 2:
                continue
            out.setdefault(parts[0], parts[1])
    return out


def char_syllables() -> dict[str, str]:
    """Character -> dominant syllable, from the single-character rows.

    luna_pinyin lists each reading with a probability in the third column
    (``我 wo 99.93%``); taking the most likely one keeps 行 xing and 长 chang
    from becoming hang/zhang.
    """
    best: dict[str, tuple[float, str]] = {}
    with DICT.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or "\t" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or len(parts[0]) != 1:
                continue
            code = parts[1].split()[0] if parts[1].split() else ""
            if not code:
                continue
            weight = 1.0
            if len(parts) >= 3:
                try:
                    weight = float(parts[2].strip().rstrip("%"))
                except ValueError:
                    pass
            if weight > best.get(parts[0], (-1.0, ""))[0]:
                best[parts[0]] = (weight, code)
    return {ch: code for ch, (_, code) in best.items()}


def vocab_readings() -> dict[str, str]:
    import gzip
    import json

    path = ROOT / "proto" / "data" / "vocab.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    return {word: code for word, code, _ in data.get("entries", ())}


def compose(word: str, chars: dict[str, str]) -> str | None:
    tokens = [chars.get(ch) for ch in word]
    if any(t is None for t in tokens):
        return None
    return " ".join(tokens)


def readings_for(words: list[str]) -> dict[str, str]:
    listed = base_readings()
    vocab = vocab_readings()
    chars = char_syllables()
    out: dict[str, str] = {}
    for word in words:
        code = vocab.get(word) or listed.get(word) or compose(word, chars)
        if code:
            out[word] = code
    return out


def measure(bridge: RimeBridge, sid: int, words: list[str], readings: dict[str, str]):
    ranks: list[int] = []
    missing: list[str] = []
    for word in words:
        code = readings.get(word)
        if not code:
            missing.append(word)
            continue
        bridge.clear_composition(sid)
        bridge.type_text(sid, code.replace(" ", ""))
        texts = [c.text for c in bridge.get_context(sid).candidates]
        rank = texts.index(word) if word in texts else None
        ranks.append(rank if rank is not None else 999)
        print(f"  {word:8s} {code:18s} rank={rank}")
    return ranks, missing


def summary(label: str, ranks: list[int]) -> None:
    if not ranks:
        return
    top1 = sum(1 for r in ranks if r == 0)
    ring = sum(1 for r in ranks if r <= 5)
    print(
        f"{label}: n={len(ranks)} top1={top1} ring<=5={ring} "
        f"mean={statistics.mean(ranks):.2f} median={statistics.median(ranks)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    setup_user_proto()
    bridge = RimeBridge()
    sid = bridge.create_session()

    common = COMMON[: args.limit] if args.limit else COMMON
    domain = DOMAIN[: args.limit] if args.limit else DOMAIN
    readings = readings_for(common + domain)
    print("common")
    common_ranks, _ = measure(bridge, sid, common, readings)
    print("domain")
    domain_ranks, missing = measure(bridge, sid, domain, readings)
    bridge.finalize()

    summary("common", common_ranks)
    summary("domain", domain_ranks)
    if missing:
        print("no reading in luna_pinyin:", " ".join(missing))


if __name__ == "__main__":
    main()
