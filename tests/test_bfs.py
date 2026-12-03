import unittest

from algorithms import SearchResult, bfs


class BfsTests(unittest.TestCase):
    def test_finds_shortest_path_on_open_grid(self):
        result = bfs([[0, 0, 0], [0, 0, 0], [0, 0, 0]])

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

        result = bfs(grid)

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

        result = bfs(grid)

        self.assertFalse(result.reachable)
        self.assertIsNone(result.path)
        self.assertIsNone(result.path_length)
        self.assertEqual(result.explored_count, 1)

    def test_start_equal_to_goal_has_zero_length_path(self):
        result = bfs(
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
        result = bfs(grid)

        self.assertTrue(result.reachable)
        self.assertEqual(result.path[0], (0, 0))
        self.assertEqual(result.path[-1], (3, 3))
        self.assertEqual(result.path_length, len(result.path) - 1)
        for (row_a, column_a), (row_b, column_b) in zip(
            result.path, result.path[1:]
        ):
            self.assertEqual(abs(row_a - row_b) + abs(column_a - column_b), 1)
            self.assertEqual(grid[row_b][column_b], 0)

    def test_explored_count_counts_dequeued_vertices_including_goal(self):
        result = bfs([[0, 0], [0, 0]])

        self.assertEqual(result.explored_count, 4)


if __name__ == "__main__":
    unittest.main()
