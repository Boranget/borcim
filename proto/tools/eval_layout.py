"""Measure how much the bubble grid moves between keystrokes.

The layout is probability-driven, so the grid is expected to reflow when the
likely next actions change.  On a TV that costs more than on a PC: the user is
looking at a 3 m away screen and every bubble that jumps is a moment of
re-orientation.  This tool walks realistic five-key sequences and reports

* **churn**: share of cells whose action changed since the previous keystroke;
* **moves**: actions that kept existing but changed cell;
* **focus travel**: Manhattan distance the focus moved (0 when typing).

Run it before/after a layout change to see whether a tweak made the grid
calmer or jumpier::

    python -X utf8 proto/tools/eval_layout.py
    python -X utf8 proto/tools/eval_layout.py --verbose
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from app.bootstrap import Services  # noqa: E402
from app.session import Session  # noqa: E402
from core import Click, Key  # noqa: E402
from core.grid import CELLS, cell_xy  # noqa: E402

# Each step is an action id, or "enter"/an arrow key for the physical keys.
SEQUENCES: dict[str, list[str]] = {
    "type nihao": [f"letter:{ch}" for ch in "nihao"],
    "type jintiantianqi": [f"letter:{ch}" for ch in "jintiantianqi"],
    "expand 4->full": [
        "letter:n",
        "fn:expand",
        "fn:expand",
        "fn:expand",
        "fn:fullpage",
        "fn:collapse",
    ],
    "digits 1-5-0": ["fn:digits", "dig:1", "dig:5", "dig:0", "fn:letters"],
    "symbols": ["fn:symbols", "sym:，", "sym:。", "fn:letters"],
    # Pure navigation must never move a bubble; this row should stay at 0.
    "walk the grid": ["left", "up", "right", "right", "down", "down", "left", "up"],
}


def press(session: Session, step: str) -> bool:
    if step in ("up", "down", "left", "right", "enter"):
        session.dispatch(Key(step))
        return True
    if session.projection.find(step) is None:
        return False
    session.dispatch(Click(step))
    return True


def churn(before: list[str], after: list[str]) -> tuple[int, int]:
    changed = sum(1 for a, b in zip(before, after) if a != b)
    before_pos = {action: i for i, action in enumerate(before) if action != "·"}
    after_pos = {action: i for i, action in enumerate(after) if action != "·"}
    moved = sum(
        1
        for action, cell in before_pos.items()
        if action in after_pos and after_pos[action] != cell
    )
    return changed, moved


def ids_of(session: Session) -> list[str]:
    # Every empty cell looks the same, so an inert action changing its slot is
    # not something the user can perceive.
    return ["·" if a.inert else a.id for a in session.projection.cells]


def run_sequence(
    session: Session, steps: list[str], verbose: bool
) -> dict[str, float]:
    ids = ids_of(session)
    focus = session.state.focus
    changed_total = moved_total = travel_total = 0
    pressed = 0
    for step in steps:
        if not press(session, step):
            if verbose:
                print(f"    skipped {step} (not on grid)")
            continue
        pressed += 1
        new_ids = ids_of(session)
        changed, moved = churn(ids, new_ids)
        if verbose:
            print(
                f"    {step:18s} churn {changed:2d}/{CELLS}  moves {moved:2d}"
                f"  focus {cell_xy(focus)}->{cell_xy(session.state.focus)}"
            )
        changed_total += changed
        moved_total += moved
        travel_total += abs(cell_xy(focus)[0] - cell_xy(session.state.focus)[0]) + abs(
            cell_xy(focus)[1] - cell_xy(session.state.focus)[1]
        )
        ids, focus = new_ids, session.state.focus
    return {
        "keys": pressed,
        "churn": changed_total / max(1, pressed),
        "moves": moved_total / max(1, pressed),
        "travel": travel_total / max(1, pressed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    services = Services()
    print(
        f"{'sequence':22s} {'keys':>4s} {'churn/key':>10s} "
        f"{'moves/key':>10s} {'travel/key':>10s}"
    )
    totals = {"keys": 0, "churn": 0.0, "moves": 0.0, "travel": 0.0}
    for name, steps in SEQUENCES.items():
        session, sid = services.open_session()
        try:
            if args.verbose:
                print(f"  {name}")
            row = run_sequence(session, steps, args.verbose)
        finally:
            services.close_session(sid)
        print(
            f"{name:22s} {row['keys']:4d} {row['churn']:10.1f} "
            f"{row['moves']:10.1f} {row['travel']:10.1f}"
        )
        totals["keys"] += row["keys"]
        for key in ("churn", "moves", "travel"):
            totals[key] += row[key] * row["keys"]

    keys = max(1, int(totals["keys"]))
    print(
        f"{'all':22s} {int(totals['keys']):4d} {totals['churn'] / keys:10.1f} "
        f"{totals['moves'] / keys:10.1f} {totals['travel'] / keys:10.1f}"
    )


if __name__ == "__main__":
    main()
