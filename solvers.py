import math
from typing import Callable, Tuple


def bisection(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> Tuple[float, int]:
    """Finds a root of func in [a, b] using the Bisection method."""
    if func(a) * func(b) >= 0:
        raise ValueError("Function must have opposite signs at interval endpoints.")

    for iteration in range(1, max_iter + 1):
        mid = (a + b) / 2.0
        f_mid = func(mid)
        if abs(f_mid) < tol or (b - a) / 2.0 < tol:
            return mid, iteration
        if func(a) * f_mid < 0:
            b = mid
        else:
            a = mid

    return (a + b) / 2.0, max_iter


def newton_raphson(
    func: Callable[[float], float],
    dfunc: Callable[[float], float],
    x0: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> Tuple[float, int]:
    """Finds a root of func starting at x0 using the Newton-Raphson method."""
    x = x0
    for iteration in range(1, max_iter + 1):
        fx = func(x)
        dfx = dfunc(x)
        if abs(dfx) < 1e-12:
            raise ZeroDivisionError("Derivative near zero; method failed to converge.")
        x_next = x - fx / dfx
        if abs(x_next - x) < tol:
            return x_next, iteration
        x = x_next

    return x, max_iter


if __name__ == "__main__":
    # Example: Solve f(x) = x^3 - x - 2 = 0
    f = lambda x: x**3 - x - 2
    df = lambda x: 3 * x**2 - 1

    root_bis, iter_bis = bisection(f, 1.0, 2.0)
    root_nr, iter_nr = newton_raphson(f, df, 1.5)

    print(f"Bisection root: {root_bis:.6f} (iterations: {iter_bis})")
    print(f"Newton-Raphson root: {root_nr:.6f} (iterations: {iter_nr})")
