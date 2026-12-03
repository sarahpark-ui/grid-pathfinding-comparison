import unittest

from grid import generate_grid, get_neighbors


class GenerateGridTests(unittest.TestCase):
    def test_generates_square_grid_with_binary_cells(self):
        grid = generate_grid(size=8, obstacle_ratio=0.25, seed=3)

        self.assertEqual(len(grid), 8)
        self.assertTrue(all(len(row) == 8 for row in grid))
        self.assertTrue(all(cell in (0, 1) for row in grid for cell in row))

    def test_places_rounded_obstacle_count_from_total_grid_cells(self):
        size = 10
        ratio = 0.15
        grid = generate_grid(size=size, obstacle_ratio=ratio, seed=11)

        self.assertEqual(sum(cell == 1 for row in grid for cell in row), round(size**2 * ratio))

    def test_rounds_half_values_to_even(self):
        grid = generate_grid(size=2, obstacle_ratio=0.375, seed=0)

        self.assertEqual(sum(cell == 1 for row in grid for cell in row), 2)

    def test_keeps_start_and_goal_clear(self):
        grid = generate_grid(size=10, obstacle_ratio=0.3, seed=7)

        self.assertEqual(grid[0][0], 0)
        self.assertEqual(grid[-1][-1], 0)

    def test_same_seed_generates_same_grid(self):
        first = generate_grid(size=20, obstacle_ratio=0.3, seed=42)
        second = generate_grid(size=20, obstacle_ratio=0.3, seed=42)

        self.assertEqual(first, second)

    def test_zero_obstacle_ratio_creates_open_grid(self):
        grid = generate_grid(size=6, obstacle_ratio=0, seed=99)

        self.assertTrue(all(cell == 0 for row in grid for cell in row))

    def test_generates_all_specified_experiment_sizes(self):
        for size in (50, 100, 200, 400):
            with self.subTest(size=size):
                grid = generate_grid(size=size, obstacle_ratio=0.15, seed=0)
                self.assertEqual(len(grid), size)
                self.assertEqual(len(grid[0]), size)
                self.assertEqual(
                    sum(cell == 1 for row in grid for cell in row),
                    round(size**2 * 0.15),
                )

    def test_rejects_invalid_size_ratio_seed_and_unplaceable_count(self):
        with self.assertRaises(ValueError):
            generate_grid(size=0, obstacle_ratio=0.1, seed=0)
        with self.assertRaises(TypeError):
            generate_grid(size=True, obstacle_ratio=0.1, seed=0)
        with self.assertRaises(ValueError):
            generate_grid(size=5, obstacle_ratio=-0.1, seed=0)
        with self.assertRaises(ValueError):
            generate_grid(size=5, obstacle_ratio=1.0, seed=0)
        with self.assertRaises(TypeError):
            generate_grid(size=5, obstacle_ratio="0.1", seed=0)
        with self.assertRaises(TypeError):
            generate_grid(size=5, obstacle_ratio=0.1, seed=1.5)


class GetNeighborsTests(unittest.TestCase):
    def test_respects_boundaries_obstacles_and_direction_order(self):
        grid = [
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]

        self.assertEqual(get_neighbors(grid, (0, 0)), [(1, 0)])
        self.assertEqual(
            get_neighbors(grid, (1, 1)),
            [(1, 2), (2, 1), (1, 0)],
        )
        self.assertEqual(get_neighbors(grid, (2, 2)), [(1, 2), (2, 1)])
        self.assertEqual(get_neighbors(grid, (0, 1)), [])

    def test_rejects_invalid_positions(self):
        grid = [[0, 0], [0, 0]]

        with self.assertRaises(ValueError):
            get_neighbors(grid, (-1, 0))
        with self.assertRaises(TypeError):
            get_neighbors(grid, (True, 0))
        with self.assertRaises(TypeError):
            get_neighbors(grid, [0, 0])


if __name__ == "__main__":
    unittest.main()
