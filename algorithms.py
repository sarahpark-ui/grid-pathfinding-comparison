"""Pathfinding algorithms and their shared result type."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count

from grid import Coordinate, get_neighbors


@dataclass(frozen=True)
class SearchResult:
    """Common result shape for pathfinding algorithms."""

    reachable: bool
    path: tuple[Coordinate, ...] | None
    path_length: int | None
    explored_count: int


def _validate_search_inputs(
    grid: Sequence[Sequence[int]],
    start: Coordinate,
    goal: Coordinate | None = None,
) -> tuple[int, Coordinate]:
    if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes)):
        raise TypeError("grid must be a sequence of rows")
    size = len(grid)
    if size == 0:
        raise ValueError("grid must not be empty")
    for row in grid:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise TypeError("grid rows must be sequences")
        if len(row) != size:
            raise ValueError("grid must be square")
        if any(type(cell) is not int or cell not in (0, 1) for cell in row):
            raise ValueError("grid cells must be integers 0 or 1")

    if goal is None:
        goal = (size - 1, size - 1)

    def validate_coordinate(position: Coordinate, name: str) -> None:
        if not isinstance(position, tuple) or len(position) != 2:
            raise TypeError(f"{name} must be a (row, column) tuple")
        row, column = position
        if (
            isinstance(row, bool)
            or not isinstance(row, int)
            or isinstance(column, bool)
            or not isinstance(column, int)
        ):
            raise TypeError(f"{name} coordinates must be integers")
        if not 0 <= row < size or not 0 <= column < size:
            raise ValueError(f"{name} is outside the grid")

    validate_coordinate(start, "start")
    validate_coordinate(goal, "goal")
    if grid[start[0]][start[1]] == 1 or grid[goal[0]][goal[1]] == 1:
        raise ValueError("start and goal must be traversable")

    return size, goal


def _reconstruct_path(
    start: Coordinate,
    goal: Coordinate,
    parents: dict[Coordinate, Coordinate],
) -> tuple[Coordinate, ...]:
    path = [goal]
    while path[-1] != start:
        path.append(parents[path[-1]])
    path.reverse()
    return tuple(path)


def bfs(
    grid: Sequence[Sequence[int]],
    start: Coordinate = (0, 0),
    goal: Coordinate | None = None,
) -> SearchResult:
    """Find a shortest four-direction path using breadth-first search.

    A vertex is marked visited when enqueued, so it enters the queue at most
    once. The explored count includes each dequeued vertex, including the goal.
    """
    _, goal = _validate_search_inputs(grid, start, goal)

    queue = deque([start])
    visited = {start}
    parents: dict[Coordinate, Coordinate] = {}
    explored_count = 0

    while queue:
        current = queue.popleft()
        explored_count += 1
        if current == goal:
            path = _reconstruct_path(start, goal, parents)
            return SearchResult(
                reachable=True,
                path=path,
                path_length=len(path) - 1,
                explored_count=explored_count,
            )

        for neighbor in get_neighbors(grid, current):
            if neighbor not in visited:
                visited.add(neighbor)
                parents[neighbor] = current
                queue.append(neighbor)

    return SearchResult(
        reachable=False,
        path=None,
        path_length=None,
        explored_count=explored_count,
    )


def dijkstra(
    grid: Sequence[Sequence[int]],
    start: Coordinate = (0, 0),
    goal: Coordinate | None = None,
) -> SearchResult:
    """Find a shortest four-direction path using Dijkstra's algorithm.

    Heap entries are ordered by (distance, insertion sequence). Ties therefore
    follow neighbor insertion order, which is fixed by ``get_neighbors``.
    Stale entries are skipped before they contribute to the explored count.
    """
    _, goal = _validate_search_inputs(grid, start, goal)

    insertion_order = count()
    frontier = [(0, next(insertion_order), start)]
    distances = {start: 0}
    parents: dict[Coordinate, Coordinate] = {}
    explored_count = 0

    while frontier:
        distance, _, current = heappop(frontier)
        if distance != distances.get(current):
            continue

        explored_count += 1
        if current == goal:
            path = _reconstruct_path(start, goal, parents)
            return SearchResult(
                reachable=True,
                path=path,
                path_length=len(path) - 1,
                explored_count=explored_count,
            )

        for neighbor in get_neighbors(grid, current):
            candidate_distance = distance + 1
            known_distance = distances.get(neighbor)
            if known_distance is None or candidate_distance < known_distance:
                distances[neighbor] = candidate_distance
                parents[neighbor] = current
                heappush(
                    frontier,
                    (candidate_distance, next(insertion_order), neighbor),
                )

    return SearchResult(
        reachable=False,
        path=None,
        path_length=None,
        explored_count=explored_count,
    )
