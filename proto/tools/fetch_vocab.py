"""Download the Sogou cell-dictionary mirror that ``build_vocab.py`` reads.

The mirror (``zispace/ciku-ime-sogou``) is a plain git repository with one
``.txt`` file per dictionary, grouped into Chinese-named directories.  Only a
handful of directories matter for the keyboard, so the fast path is a sparse,
blob-less clone.  When git cannot reach GitHub directly, the same directories
are extracted from the repository zip through a mirror host.

The result lands in ``.cache/ciku`` (git-ignored); ``build_vocab.py`` then
turns it into ``proto/data/vocab.json.gz``.

Usage::

    python -X utf8 proto/tools/fetch_vocab.py
    python -X utf8 proto/tools/fetch_vocab.py --force
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_vocab as vocab  # noqa: E402

REPO = "zispace/ciku-ime-sogou"
BRANCH = "master"

# Direct HTTPS fails on some networks; the proxy works for both git and HTTP.
PROXIES = ("https://ghfast.top/", "")
ZIP = "https://codeload.github.com/{repo}/zip/refs/heads/{branch}"


def wanted_dirs() -> list[str]:
    """Directories to check out: the whole-directory sources plus file parents."""
    dirs = list(vocab.DIRS)
    for entry in vocab.FILES:
        parent = str(Path(entry).parent).replace("\\", "/")
        if parent not in dirs:
            dirs.append(parent)
    return dirs


def clone(dest: Path) -> bool:
    """Sparse clone through the first proxy that answers."""
    dirs = wanted_dirs()
    for proxy in PROXIES:
        url = f"{proxy}https://github.com/{REPO}.git" if proxy else f"https://github.com/{REPO}.git"
        cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            url,
            str(dest),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            detail = (result.stderr.strip().splitlines() or ["unknown error"])[-1]
            print(f"clone failed via {proxy or 'github'}: {detail}")
            continue
        sparse = subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", *dirs],
            capture_output=True,
            text=True,
        )
        if sparse.returncode == 0:
            return True
        print(f"sparse-checkout failed: {sparse.stderr.strip()}")
        return False
    return False


def extract(archive: zipfile.ZipFile, dest: Path, dirs: list[str]) -> int:
    """Write the ``.txt`` files under ``dirs`` out of a repository zip."""
    prefixes = tuple(d + "/" for d in dirs)
    count = 0
    for info in archive.infolist():
        # Archive names look like "ciku-ime-sogou-master/<path>".
        _, _, relative = info.filename.partition("/")
        if not relative.endswith(".txt") or not relative.startswith(prefixes):
            continue
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(info))
        count += 1
    return count


def download_zip(dest: Path) -> bool:
    """Fallback: pull the repository zip and keep only the wanted directories."""
    dirs = wanted_dirs()
    for proxy in PROXIES:
        url = f"{proxy}{ZIP.format(repo=REPO, branch=BRANCH)}"
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                payload = response.read()
        except Exception as error:  # noqa: BLE001 - any network error falls through
            print(f"zip failed via {url}: {error}")
            continue
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            count = extract(archive, dest, dirs)
        print(f"extracted {count} dictionaries from {url}")
        return count > 0
    return False


def count_files(dest: Path) -> int:
    return sum(1 for _ in dest.rglob("*.txt")) if dest.exists() else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="fetch the Sogou dictionary mirror")
    parser.add_argument("--force", action="store_true", help="delete .cache/ciku first")
    args = parser.parse_args()

    dest = vocab.CACHE
    if args.force and dest.exists():
        import shutil

        shutil.rmtree(dest)
    if count_files(dest) > 0:
        print(f"{dest} already has {count_files(dest)} dictionaries")
        return

    dest.mkdir(parents=True, exist_ok=True)
    if not clone(dest):
        import shutil

        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        if not download_zip(dest):
            raise SystemExit("could not fetch the mirror")
    print(f"{count_files(dest)} dictionaries in {dest}")


if __name__ == "__main__":
    main()
