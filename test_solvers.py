import unittest
from solvers import bisection, newton_raphson


class TestNumericalSolvers(unittest.TestCase):
    def test_bisection_cubic(self):
        f = lambda x: x**3 - x - 2
        root, _ = bisection(f, 1.0, 2.0, tol=1e-6)
        self.assertAlmostEqual(root, 1.5213797, places=5)

    def test_newton_raphson_cubic(self):
        f = lambda x: x**3 - x - 2
        df = lambda x: 3 * x**2 - 1
        root, _ = newton_raphson(f, df, 1.5, tol=1e-6)
        self.assertAlmostEqual(root, 1.5213797, places=5)

    def test_invalid_interval(self):
        f = lambda x: x**2 + 1
        with self.assertRaises(ValueError):
            bisection(f, -1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
