"""Create a disposable copy of the RIME user dir for experiments.

The prototype must never write to ``rime/user`` (the real user dictionary).
Instead we copy it once to ``rime/user_proto`` and point the bridge there.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RIME = ROOT / "rime"
SRC = RIME / "user"
DST = RIME / "user_proto"
CONFIG = ROOT / "proto" / "config"
VOCAB = ROOT / "proto" / "data" / "vocab.json.gz"
VOCAB_TABLE = "borcim.extra.dict.yaml"

# Binary resources RIME resolves from the user dir. They are downloaded into
# rime/data/ (git-ignored) and copied on setup.
ASSETS = {
    "predict-official.db": "predict.db",
    "zh-hans-t-essay-bgw-compact.gram": "zh-hans-t-essay-bgw.gram",
}


def _table_header() -> list[str]:
    return [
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


def install_vocab() -> None:
    """Expand the shipped word list into a RIME table in the user dir.

    The list is a 3.4 MB gzip in the repo; RIME wants plain text, so the table
    is generated once per install.  It is skipped when the bytes are already
    current, which also keeps the build cache valid (RIME rebuilds when the
    table's mtime moves ahead of the compiled table).

    ``BORCIM_VOCAB=0`` writes an empty table for A/B runs.
    """
    dst = DST / VOCAB_TABLE
    lines = _table_header()
    enabled = os.environ.get("BORCIM_VOCAB", "1") not in {"0", "false", "off"}
    if enabled and VOCAB.exists():
        with gzip.open(VOCAB, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        lines += [
            f"{word}\t{code}\t{weight}"
            for word, code, weight in data.get("entries", ())
        ]
    text = "\n".join(lines) + "\n"
    if dst.exists():
        try:
            if dst.read_text(encoding="utf-8") == text:
                return
        except OSError:
            pass
    dst.write_text(text, encoding="utf-8")


def install_assets() -> None:
    for src_name, dst_name in ASSETS.items():
        src = RIME / "data" / src_name
        dst = DST / dst_name
        if not src.exists():
            continue
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        shutil.copy2(src, dst)


def install_configs() -> None:
    """Copy prototype patches into the user dir.

    RIME only reads ``*.custom.yaml`` from the user directory, so the
    versioned copies live under ``proto/config`` and get installed here.  The
    import wrapper is a plain ``.dict.yaml`` and is copied for the same reason.
    """
    for pattern in ("*.custom.yaml", "*.dict.yaml"):
        for src in CONFIG.glob(pattern):
            shutil.copy2(src, DST / src.name)
    install_assets()
    install_vocab()


def setup_user_proto(force: bool = False) -> Path:
    if DST.exists() and not force:
        install_configs()
        return DST
    if DST.exists():
        shutil.rmtree(DST)
    if not SRC.exists():
        raise FileNotFoundError(f"source user dir not found: {SRC}")

    shutil.copytree(SRC, DST)
    install_configs()

    # Point sync at the copy so the two user dirs don't cross-contaminate.
    installation = DST / "installation.yaml"
    if installation.exists():
        lines: list[str] = []
        sync_dir = (DST / "sync").as_posix()
        for line in installation.read_text(encoding="utf-8").splitlines():
            if line.startswith("sync_dir:"):
                lines.append(f'sync_dir: "{sync_dir}"')
            else:
                lines.append(line)
        installation.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Start with a clean learner; RIME recreates it on first use.
    userdb = DST / "luna_pinyin.userdb"
    if userdb.exists():
        shutil.rmtree(userdb)

    return DST


def isolated_user_proto() -> Path:
    """A throw-away, clean RIME user dir for tests and evaluations.

    ``rime/user_proto`` keeps its learner between runs on purpose.  A test or
    experiment that selects a fixed candidate index must not write into that
    shared learner, otherwise rare characters are promoted for every later
    run.  Copying the prepared directory without any ``*.userdb`` gives every
    test class the same clean starting point.
    """
    setup_user_proto()
    root = Path(tempfile.mkdtemp(prefix="borcim-rime-"))
    dst = root / "user_proto"
    shutil.copytree(
        DST,
        dst,
        ignore=shutil.ignore_patterns("*.userdb", "*.userdb.*", "sync"),
    )
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare rime/user_proto")
    parser.add_argument("--force", action="store_true", help="re-copy from rime/user")
    args = parser.parse_args()
    print(setup_user_proto(force=args.force))


if __name__ == "__main__":
    main()
