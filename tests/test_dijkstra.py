import unittest

from algorithms import SearchResult, bfs, dijkstra


class DijkstraTests(unittest.TestCase):
    def test_finds_shortest_path_on_open_grid(self):
        result = dijkstra([[0, 0, 0], [0, 0, 0], [0, 0, 0]])

        self.assertIsInstance(result, SearchResult)
        self.assertTrue(result.reachable)
        self.assertEqual(result.path[0], (0, 0))
        self.assertEqual(result.path[-1], (2, 2))
        self.assertEqual(result.path_length, 4)

    def test_routes_around_obstacles(self):
        grid = [
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 0],
        ]

        result = dijkstra(grid)

        self.assertTrue(result.reachable)
        self.assertEqual(
            result.path,
            ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2)),
        )
        self.assertEqual(result.path_length, 4)

    def test_returns_unreachable_result_when_goal_is_isolated(self):
        grid = [
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ]

        result = dijkstra(grid)

        self.assertFalse(result.reachable)
        self.assertIsNone(result.path)
        self.assertIsNone(result.path_length)
        self.assertEqual(result.explored_count, 1)

    def test_start_equal_to_goal_has_zero_length_path(self):
        result = dijkstra(
            [[0, 0], [0, 0]],
            start=(1, 1),
            goal=(1, 1),
        )

        self.assertTrue(result.reachable)
        self.assertEqual(result.path, ((1, 1),))
        self.assertEqual(result.path_length, 0)
        self.assertEqual(result.explored_count, 1)

    def test_path_contains_only_valid_moves_through_open_cells(self):
        grid = [
            [0, 0, 1, 0],
            [1, 0, 1, 0],
            [0, 0, 0, 0],
            [0, 1, 1, 0],
        ]
        result = dijkstra(grid)

        self.assertTrue(result.reachable)
        self.assertEqual(result.path[0], (0, 0))
        self.assertEqual(result.path[-1], (3, 3))
        self.assertEqual(result.path_length, len(result.path) - 1)
        for (row_a, column_a), (row_b, column_b) in zip(
            result.path, result.path[1:]
        ):
            self.assertEqual(abs(row_a - row_b) + abs(column_a - column_b), 1)
            self.assertEqual(grid[row_b][column_b], 0)

    def test_explored_count_counts_valid_pops_including_goal(self):
        result = dijkstra([[0, 0], [0, 0]])

        self.assertEqual(result.explored_count, 4)

    def test_tied_priorities_follow_stable_insertion_order(self):
        grid = [[0, 0], [0, 0]]

        first = dijkstra(grid)
        second = dijkstra(grid)

        self.assertEqual(first.path, ((0, 0), (0, 1), (1, 1)))
        self.assertEqual(first.path, second.path)

    def test_reachability_and_path_length_match_bfs(self):
        maps = (
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            [[0, 1, 0], [0, 1, 0], [0, 0, 0]],
            [[0, 1, 0], [1, 1, 0], [0, 0, 0]],
        )

        for grid in maps:
            with self.subTest(grid=grid):
                bfs_result = bfs(grid)
                dijkstra_result = dijkstra(grid)

                self.assertEqual(dijkstra_result.reachable, bfs_result.reachable)
                self.assertEqual(dijkstra_result.path_length, bfs_result.path_length)


if __name__ == "__main__":
    unittest.main()
