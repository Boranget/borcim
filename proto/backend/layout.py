"""Bubble-grid layout: assign actions to 40 cells around a movable focus.

The grid is 8 columns x 5 rows. Every cell is a candidate slot. The action
under the focus is the cheapest to activate (0 arrow presses), the four
orthogonal neighbours cost one arrow press, and so on.

Assignment is a linear sum problem:

    cost(action, cell) =
        w_prox  * p        * distance(cell, focus)
      + w_stab  * (1 - p)^3 * displacement(action, cell)
      + w_prior *          distance(cell, prior(action))

The first term is expected travel cost: a likely action is cheap to reach, so
high-probability actions gravitate to the focus. The stability term is
weighted by ``(1 - p)^3``, so low-probability actions (including function keys)
stay put while likely ones are free to move. Function keys additionally have
soft positional priors - they are nudged, never pinned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

ROWS = 5
COLS = 8
CELLS = ROWS * COLS

W_PROX = 1.0
W_STAB = 0.20
W_PRIOR = 0.55


@dataclass
class Action:
    id: str
    kind: str  # letter | digit | symbol | candidate | association | function | inert
    label: str
    p: float = 0.0
    value: str = ""
    hint: str = ""
    index: int = -1
    prior: Optional[tuple[int, int]] = None
    inert: bool = False
    # Keep this action in one of the four cells around the focus even if three
    # candidates have higher p.  The engine marks the best next letter while
    # composing; otherwise candidates can occupy the whole ring and continuing
    # a syllable costs two or three arrows.
    near: bool = False
    # Suggestions from the async model are guesses, not certainties: they may
    # take any free cell but must not push letters/candidates out of the ring.
    ring_ok: bool = True
    # A cell index the action must occupy (the numeric keypad).  Fixed actions
    # are placed first, keep their cell through every reflow, and never compete
    # for the focus cell; this is the one exception to the soft-prior design.
    fixed: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "p": round(self.p, 4),
            "hint": self.hint,
            "index": self.index,
            "inert": self.inert,
        }


def cell_xy(index: int) -> tuple[int, int]:
    return divmod(index, COLS)


def cell_index(row: int, col: int) -> int:
    return row * COLS + col


def distance(a: int, b: int) -> int:
    ar, ac = cell_xy(a)
    br, bc = cell_xy(b)
    return abs(ar - br) + abs(ac - bc)


def _hungarian(cost: list[list[float]]) -> list[int]:
    """Minimum-cost assignment for a square matrix.

    Jonker-Volgenant style shortest augmenting path implementation
    (O(n^3), potentials). Returns ``assignment[row] = col``.
    """
    n = len(cost)
    assert n and all(len(row) == n for row in cost)

    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            row = cost[i0 - 1]
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j]:
            assignment[p[j] - 1] = j - 1
    return assignment


def fill_grid(
    actions: Iterable[Action],
    focus: int,
    previous: Optional[dict[str, int]] = None,
    pin: Optional[str] = None,
) -> list[Action]:
    """Return a 40-element cell list, or raise if there are too many actions.

    The highest-probability action is forced into the focus cell. Pressing
    Enter is then always the cheapest way to take the single most likely next
    step; the remaining 39 actions compete for the other cells.

    ``pin`` names an action that must stay in the focus cell instead, even if
    it is not the most likely one.  The engine uses it after a repeatable
    function key (backspace, expand): the key keeps its cell and the user can
    press Enter again without hunting for it.
    """
    actions = list(actions)
    if len(actions) > CELLS:
        raise ValueError(f"too many actions for grid: {len(actions)}")
    actions = actions + [
        Action(id=f"inert:{i}", kind="inert", label="", inert=True)
        for i in range(CELLS - len(actions))
    ]
    previous = previous or {}

    fixed_actions = [a for a in actions if a.fixed is not None and not a.inert]
    fixed_cells = {a.fixed for a in fixed_actions}
    if len(fixed_cells) != len(fixed_actions):
        raise ValueError("two actions share a fixed cell")
    if any(not (0 <= cell < CELLS) for cell in fixed_cells):
        raise ValueError("fixed cell out of range")

    pinned = next((a for a in actions if pin and a.id == pin and not a.inert), None)
    best: Optional[Action] = None
    for action in actions:
        # Model guesses may not take the focus cell: Enter must stay the cheap
        # way to confirm the candidate/letter the user is actually aiming at.
        if action.inert or not action.ring_ok or action.fixed is not None:
            continue
        if best is None or action.p > best.p:
            best = action
    if best is None:
        for action in actions:
            if action.inert or action.fixed is not None:
                continue
            if best is None or action.p > best.p:
                best = action

    # The keypad owns its cells: if the focus already sits on one of them, that
    # key is the one Enter presses; otherwise the best free action moves in.
    chosen = next((a for a in fixed_actions if a.fixed == focus), None)
    if chosen is None:
        chosen = pinned if pinned is not None and pinned.fixed is None else best
    if chosen is None:
        forced = []
        rest = [a for a in actions if a.fixed is None]
        rest_cells = [c for c in range(CELLS) if c not in fixed_cells]
    else:
        forced = [(chosen, focus)]
        rest = [a for a in actions if a is not chosen and a.fixed is None]
        rest_cells = [c for c in range(CELLS) if c != focus and c not in fixed_cells]

    def cell_cost(action: Action, cell: int, ai: int = 0) -> float:
        p = max(0.0, min(1.0, action.p))
        d = distance(cell, focus)
        disp = 0
        old = previous.get(action.id)
        if old is not None:
            disp = distance(cell, old)
        prior = 0
        if action.prior is not None:
            prior = distance(cell, cell_index(*action.prior))
        # Letters/digits/symbols are expected to reorder by probability.
        # Giving them the stability term made zero-probability letters hold
        # the four cells around the focus, pushing the actual best candidates
        # two arrows away.  Functions and suggestions keep it.
        keeps_position = action.kind not in ("letter", "digit", "symbol")
        # Model guesses must not take a ring cell even when the ring has a slot
        # left over (e.g. the focused action uses one of the four neighbours).
        ring_penalty = 100.0 if (not action.ring_ok and d <= 1) else 0.0
        # Tiny deterministic tie-break: keeps re-layouts stable.
        eps = (ai * 37 + cell * 11) * 1e-7
        return (
            W_PROX * p * d
            + (W_STAB * (1.0 - p) ** 3 * disp if keeps_position else 0.0)
            + W_PRIOR * prior
            + ring_penalty
            + eps
        )

    # The four cells around the focus are the only ones that cost a single
    # arrow.  Reserve them for the four most likely actions, assigned among
    # themselves by the same cost.  Without this a low-probability function
    # key with a strong prior could sit next to the focus while a top
    # candidate was two arrows away.
    ring_cells = [c for c in ring(focus) if c in rest_cells]
    ranked = sorted(
        (a for a in rest if not a.inert), key=lambda a: a.p, reverse=True
    )
    ring_pool = [a for a in ranked if a.ring_ok]
    ring_must = [a for a in ring_pool if a.near][: len(ring_cells)]
    promote = ring_must + [
        a for a in ring_pool if not a.near
    ][: len(ring_cells) - len(ring_must)]
    ring_forced: list[tuple[Action, int]] = []
    if ring_cells and promote:
        target_cells = ring_cells[: len(promote)]
        matrix = [
            [cell_cost(action, cell, i) for cell in target_cells]
            for i, action in enumerate(promote)
        ]
        for i, slot in enumerate(_hungarian(matrix)):
            ring_forced.append((promote[i], target_cells[slot]))
        promoted = {id(a) for a in promote}
        used = set(target_cells)
        rest = [a for a in rest if id(a) not in promoted]
        rest_cells = [c for c in rest_cells if c not in used]

    def solve(subset: list[Action], cells: list[int]) -> list[int]:
        cost = [
            [cell_cost(action, cell, ai) for cell in cells]
            for ai, action in enumerate(subset)
        ]
        return _hungarian(cost)

    assignment = solve(rest, rest_cells)

    cells: list[Action] = [actions[0]] * CELLS  # placeholder, overwritten
    for action in fixed_actions:
        cells[action.fixed] = action  # type: ignore[index]
    for action, cell in forced:
        cells[cell] = action
    for action, cell in ring_forced:
        cells[cell] = action
    for action, cell in zip(rest, assignment):
        cells[rest_cells[cell]] = action
    return cells


def neighbour(focus: int, direction: str) -> int:
    row, col = cell_xy(focus)
    if direction == "up":
        row = max(0, row - 1)
    elif direction == "down":
        row = min(ROWS - 1, row + 1)
    elif direction == "left":
        col = max(0, col - 1)
    elif direction == "right":
        col = min(COLS - 1, col + 1)
    return cell_index(row, col)


def ring(focus: int) -> list[int]:
    out = []
    for direction in ("up", "down", "left", "right"):
        cell = neighbour(focus, direction)
        if cell != focus and cell not in out:
            out.append(cell)
    return out
