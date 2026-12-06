"""Create a disposable copy of the RIME user dir for experiments.

The prototype must never write to ``rime/user`` (the real user dictionary).
Instead we copy it once to ``rime/user_proto`` and point the bridge there.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RIME = ROOT / "rime"
SRC = RIME / "user"
DST = RIME / "user_proto"
CONFIG = ROOT / "proto" / "config"

# Binary resources RIME resolves from the user dir. They are downloaded into
# rime/data/ (git-ignored) and copied on setup.
ASSETS = {
    "predict-official.db": "predict.db",
    "zh-hans-t-essay-bgw-compact.gram": "zh-hans-t-essay-bgw.gram",
}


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
    versioned copies live under ``proto/config`` and get installed here.
    """
    for src in CONFIG.glob("*.custom.yaml"):
        shutil.copy2(src, DST / src.name)
    install_assets()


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare rime/user_proto")
    parser.add_argument("--force", action="store_true", help="re-copy from rime/user")
    args = parser.parse_args()
    print(setup_user_proto(force=args.force))


if __name__ == "__main__":
    main()
