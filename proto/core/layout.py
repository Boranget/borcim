"""Pure bubble layout: actions in, 40 cells out.

Four phases, in this fixed order:

1. hard cells - the digit keypad and fixed function keys own their cells;
2. focus - a ``REQUIRE`` action (a repeat key) wins, else the highest weight
   action that is not ``FORBID``; a fixed key already at the focus keeps it;
3. ring - the four cells around the focus go to the highest weight actions
   whose ``ring`` rule allows it, ``REQUIRE`` first;
4. everything else by minimum-cost assignment.

Cost is ``w_prox * weight * distance(focus) +
w_stab * keep * (1 - weight)^3 * displacement + w_prior * distance(home)``.
``keep`` is zero for letters/digits/symbols (they are meant to reorder by
weight) and one for functions and suggestions (they should stay put).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .actions import Action, Rule, inert
from .config import Config
from .grid import CELLS, distance, ring

INF = float("inf")


@dataclass(frozen=True)
class Projection:
    """The 40 cells plus the focus, exactly as the user sees them."""

    cells: tuple[Action, ...]
    focus: int
    placed: tuple[tuple[str, int], ...]

    def action_at(self, cell: int) -> Action:
        return self.cells[cell]

    def focused(self) -> Action:
        return self.cells[self.focus]

    def find(self, action_id: str) -> int | None:
        for cell, action in enumerate(self.cells):
            if action.id == action_id:
                return cell
        return None


def _hungarian(cost: Sequence[Sequence[float]]) -> list[int]:
    """Minimum-cost assignment for a square matrix (shortest augmenting path)."""
    n = len(cost)
    assert n and all(len(row) == n for row in cost)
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


def _assign(cost: list[list[float]]) -> list[int]:
    """Assign each row to a distinct column, padding the smaller side."""
    rows = len(cost)
    if rows == 0:
        return []
    cols = len(cost[0])
    if rows == cols:
        return _hungarian(cost)
    size = max(rows, cols)
    square = [
        [cost[r][c] if r < rows and c < cols else 0.0 for c in range(size)]
        for r in range(size)
    ]
    return _hungarian(square)[:rows]


def layout(
    actions: Sequence[Action],
    focus: int,
    previous: Mapping[str, int],
    config: Config,
) -> Projection:
    pool = [a for a in actions if not a.inert]
    if len(pool) > CELLS:
        raise ValueError(f"too many actions for the grid: {len(pool)} > {CELLS}")
    if not 0 <= focus < CELLS:
        raise ValueError(f"focus {focus} outside the grid")

    cells: list[Action | None] = [None] * CELLS

    fixed: dict[int, Action] = {}
    for action in pool:
        cell = action.placement.cell
        if cell is None:
            continue
        if cell in fixed:
            raise ValueError(f"two actions share cell {cell}")
        fixed[cell] = action
        cells[cell] = action

    rest = [a for a in pool if a.placement.cell is None]

    chosen: Action | None = fixed.get(focus)
    if chosen is None:
        allowed = [a for a in rest if a.placement.focus is not Rule.FORBID]
        required = [a for a in allowed if a.placement.focus is Rule.REQUIRE]
        pick = required or allowed
        if pick:
            chosen = max(pick, key=lambda a: a.weight)
    if chosen is not None and chosen.placement.cell is None:
        cells[focus] = chosen
        rest = [a for a in rest if a is not chosen]

    def cost(action: Action, cell: int, index: int) -> float:
        weight = max(0.0, min(1.0, action.weight))
        travel = distance(cell, focus)
        old = previous.get(action.id)
        stay = distance(cell, old) if old is not None else 0
        home = action.placement.home
        prior = distance(cell, home) if home is not None else 0
        penalty = (
            100.0
            if action.placement.ring is Rule.FORBID and travel <= 1
            else 0.0
        )
        tie = (index * 37 + cell * 11) * 1e-7
        return (
            config.w_prox * weight * travel
            + config.w_stab * action.placement.keep * (1.0 - weight) ** 3 * stay
            + config.w_prior * prior
            + penalty
            + tie
        )

    # Phase 3: reserve the ring for the most likely actions.
    ring_cells = [c for c in ring(focus) if cells[c] is None]
    if ring_cells and rest:
        allowed = [a for a in rest if a.placement.ring is not Rule.FORBID]
        required = [a for a in allowed if a.placement.ring is Rule.REQUIRE]
        required.sort(key=lambda a: a.weight, reverse=True)
        others = [a for a in allowed if a.placement.ring is not Rule.REQUIRE]
        others.sort(key=lambda a: a.weight, reverse=True)
        promote = (required + others)[: len(ring_cells)]
        if promote:
            matrix = [
                [cost(action, cell, i) for cell in ring_cells]
                for i, action in enumerate(promote)
            ]
            for row, column in enumerate(_assign(matrix)):
                cells[ring_cells[column]] = promote[row]
            promoted = {id(a) for a in promote}
            rest = [a for a in rest if id(a) not in promoted]

    # Phase 4: everything else.
    rest_cells = [c for c in range(CELLS) if cells[c] is None]
    if rest:
        matrix = [
            [cost(action, cell, i) for cell in rest_cells]
            for i, action in enumerate(rest)
        ]
        for row, column in enumerate(_assign(matrix)):
            cells[rest_cells[column]] = rest[row]

    for cell in range(CELLS):
        if cells[cell] is None:
            cells[cell] = inert(cell)

    final = tuple(cells)  # type: ignore[arg-type]
    placed = tuple(
        (action.id, cell) for cell, action in enumerate(final) if not action.inert
    )
    return Projection(cells=final, focus=focus, placed=placed)
