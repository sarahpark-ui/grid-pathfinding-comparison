"""Grid generation and four-direction neighbor helpers."""

from collections.abc import Sequence
import math
import random
from numbers import Real

Coordinate = tuple[int, int]
Grid = list[list[int]]

_DIRECTIONS: tuple[Coordinate, ...] = (
    (-1, 0),  # up
    (0, 1),   # right
    (1, 0),   # down
    (0, -1),  # left
)


def generate_grid(size: int, obstacle_ratio: float, seed: int) -> Grid:
    """Create a square grid with reproducibly placed obstacles.

    ``obstacle_ratio`` is a fraction in the inclusive range [0, 1].
    The obstacle count is ``round(size * size * obstacle_ratio)`` using
    Python's round-to-even behavior. Start and goal cells are protected.
    """
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError("size must be an integer")
    if size < 1:
        raise ValueError("size must be at least 1")
    if isinstance(obstacle_ratio, bool) or not isinstance(obstacle_ratio, Real):
        raise TypeError("obstacle_ratio must be a real number")
    if not math.isfinite(float(obstacle_ratio)) or not 0 <= obstacle_ratio <= 1:
        raise ValueError("obstacle_ratio must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    obstacle_count = round(size * size * obstacle_ratio)
    start = (0, 0)
    goal = (size - 1, size - 1)
    candidates = [
        (row, column)
        for row in range(size)
        for column in range(size)
        if (row, column) != start and (row, column) != goal
    ]
    if obstacle_count > len(candidates):
        raise ValueError(
            "rounded obstacle count cannot fit while keeping start and goal clear"
        )

    grid = [[0 for _ in range(size)] for _ in range(size)]
    for row, column in random.Random(seed).sample(candidates, obstacle_count):
        grid[row][column] = 1
    return grid


def get_neighbors(
    grid: Sequence[Sequence[int]], position: Coordinate
) -> list[Coordinate]:
    """Return traversable four-direction neighbors in up-right-down-left order.

    An out-of-bounds position raises ``ValueError``. A blocked current cell has
    no traversable neighbors and returns an empty list.
    """
    if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes)):
        raise TypeError("grid must be a sequence of rows")
    size = len(grid)
    if size == 0:
        raise ValueError("grid must not be empty")
    if not isinstance(position, tuple) or len(position) != 2:
        raise TypeError("position must be a (row, column) tuple")
    row, column = position
    if (
        isinstance(row, bool)
        or not isinstance(row, int)
        or isinstance(column, bool)
        or not isinstance(column, int)
    ):
        raise TypeError("position coordinates must be integers")
    if not 0 <= row < size or not 0 <= column < size:
        raise ValueError("position is outside the grid")

    def cell_at(cell_row: int, cell_column: int) -> int:
        cells = grid[cell_row]
        if len(cells) != size:
            raise ValueError("grid must be square")
        cell = cells[cell_column]
        if type(cell) is not int or cell not in (0, 1):
            raise ValueError("grid cells must be integers 0 or 1")
        return cell

    if cell_at(row, column) == 1:
        return []

    neighbors = []
    for row_offset, column_offset in _DIRECTIONS:
        neighbor_row = row + row_offset
        neighbor_column = column + column_offset
        if 0 <= neighbor_row < size and 0 <= neighbor_column < size:
            if cell_at(neighbor_row, neighbor_column) == 0:
                neighbors.append((neighbor_row, neighbor_column))
    return neighbors
