"""Experiments for Exercise 7, Task 2."""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from my_lu import (
    back_subst,
    forward_subst,
    gauss_solve_pivot,
    lu_nopivot,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "exercise_07_output"


def random_matrix(n, rng):
    """Return a random, diagonally dominant matrix."""
    matrix = rng.standard_normal((n, n))
    matrix[np.diag_indices(n)] += n
    return matrix


def lu_vectorized(matrix):
    """LU without pivoting, updating all rows below each pivot at once."""
    n = matrix.shape[0]
    upper = np.array(matrix, dtype=float, copy=True)
    lower = np.eye(n)
    for k in range(n - 1):
        multipliers = upper[k + 1 :, k] / upper[k, k]
        lower[k + 1 :, k] = multipliers
        upper[k + 1 :, k:] -= multipliers[:, None] * upper[k, k:]
        upper[k + 1 :, k] = 0.0
    return lower, upper


def elapsed(function, *args, repeats=3):
    """Return the median runtime over a few runs."""
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def slope(sizes, timings):
    return np.polyfit(np.log(sizes), np.log(timings), 1)[0]


def run_scaling(rng):
    small_sizes = np.arange(20, 201, 20)
    loop_times = []
    vector_times = []
    substitution_times = []

    for n in small_sizes:
        matrix = random_matrix(int(n), rng)
        loop_l, loop_u = lu_nopivot(matrix)
        vector_l, vector_u = lu_vectorized(matrix)
        if not np.allclose(loop_l, vector_l) or not np.allclose(loop_u, vector_u):
            raise AssertionError(f"Vectorized LU differs from loop LU for N={n}")

        loop_times.append(elapsed(lu_nopivot, matrix))
        vector_times.append(elapsed(lu_vectorized, matrix))
        rhs = rng.standard_normal(n)
        substitution_times.append(
            elapsed(forward_subst, loop_l, rhs)
            + elapsed(back_subst, loop_u, rhs)
        )

    scipy_sizes = np.array([100, 200, 350, 600, 1000, 1600, 2500, 3500, 5000])
    scipy_times = []
    scipy_solve_times = []
    for n in scipy_sizes:
        matrix = random_matrix(int(n), rng)
        rhs = rng.standard_normal(n)
        factors, pivots = lu_factor(matrix, check_finite=False)
        scipy_times.append(elapsed(lu_factor, matrix))
        scipy_solve_times.append(
            elapsed(lu_solve, (factors, pivots), rhs, repeats=3)
        )
        print(f"SciPy N={n}: factorization {scipy_times[-1]:.4g} s")
        del matrix, factors, pivots, rhs

    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.loglog(small_sizes, loop_times, "o-", label="my_lu.lu_nopivot")
    axis.loglog(small_sizes, vector_times, "s-", label="NumPy row updates")
    axis.loglog(scipy_sizes, scipy_times, "^-", label="scipy.linalg.lu_factor")
    axis.set(
        xlabel="Matrix size N",
        ylabel="Factorization time [s]",
        title="LU factorization scaling (Tasks 2a and 2b)",
    )
    axis.grid(True, which="both", linestyle=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2a_2b_lu_timing.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.loglog(small_sizes, substitution_times, "o-", label="Forward + back substitution")
    axis.loglog(scipy_sizes, scipy_solve_times, "s-", label="scipy.linalg.lu_solve")
    axis.set(
        xlabel="Matrix size N",
        ylabel="Solve time [s]",
        title="Solve step after LU factorization",
    )
    axis.grid(True, which="both", linestyle=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2a_solve_timing.png", dpi=180)
    plt.close(figure)

    scipy_at_200 = scipy_times[np.where(scipy_sizes == 200)[0][0]]
    print("\nMeasured log-log slopes (small-N range):")
    print(f"  loop LU:       {slope(small_sizes, loop_times):.2f}")
    print(f"  row updates:   {slope(small_sizes, vector_times):.2f}")
    print(f"  substitutions: {slope(small_sizes, substitution_times):.2f}")
    print(f"  SciPy LU:      {slope(scipy_sizes, scipy_times):.2f}")
    print(f"  SciPy speedup over loop LU at N=200: {loop_times[-1] / scipy_at_200:.1f}x")
    print(f"  Row-update speedup over loop LU at N=200: {loop_times[-1] / vector_times[-1]:.1f}x")


def run_repeated_solves(rng):
    n = 1000
    matrix = random_matrix(n, rng)
    right_hand_sides = rng.standard_normal((100, n))

    factors = lu_factor(matrix, check_finite=False)
    direct_times = []
    reused_times = []
    direct_total = 0.0
    reused_total = elapsed(
        lambda: lu_factor(matrix, check_finite=False)
    )
    direct_check = np.linalg.solve(matrix, right_hand_sides[0])
    reused_check = lu_solve(factors, right_hand_sides[0], check_finite=False)
    if not np.allclose(direct_check, reused_check):
        raise AssertionError("Reused LU solve differs from np.linalg.solve")

    for rhs in right_hand_sides:
        start = time.perf_counter()
        np.linalg.solve(matrix, rhs)
        direct_total += time.perf_counter() - start
        direct_times.append(direct_total)

        start = time.perf_counter()
        lu_solve(factors, rhs, check_finite=False)
        reused_total += time.perf_counter() - start
        reused_times.append(reused_total)

    k_values = np.arange(1, 101)
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.plot(k_values, direct_times, label="k × np.linalg.solve")
    axis.plot(k_values, reused_times, label="one LU factor + k × lu_solve")
    axis.set(
        xlabel="Number of right-hand sides k",
        ylabel="Cumulative time [s]",
        title="Repeated solves for one N=1000 matrix",
    )
    axis.grid(True, linestyle=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2c_repeated_rhs_timing.png", dpi=180)
    plt.close(figure)

    print(
        f"\nTask 2c, k=100: np.linalg.solve {direct_times[-1]:.4g} s; "
        f"reused LU {reused_times[-1]:.4g} s; "
        f"speedup {direct_times[-1] / reused_times[-1]:.1f}x"
    )


def run_pivoting_experiment():
    epsilons = 10.0 ** (-np.arange(1, 21, dtype=float))
    errors_without_pivoting = []
    errors_with_pivoting = []

    for epsilon in epsilons:
        matrix = np.array([[epsilon, 1.0], [1.0, 1.0]])
        rhs = np.array([1.0, 2.0])
        exact = np.array(
            [1.0 / (1.0 - epsilon), (1.0 - 2.0 * epsilon) / (1.0 - epsilon)]
        )

        lower, upper = lu_nopivot(matrix)
        x_without_pivoting = back_subst(upper, forward_subst(lower, rhs))
        x_with_pivoting = gauss_solve_pivot(matrix, rhs)
        norm = np.linalg.norm(exact)
        errors_without_pivoting.append(
            np.linalg.norm(x_without_pivoting - exact) / norm
        )
        errors_with_pivoting.append(np.linalg.norm(x_with_pivoting - exact) / norm)

    figure, axis = plt.subplots(figsize=(8, 5.5))
    roundoff_floor = np.finfo(float).eps
    axis.loglog(
        epsilons,
        np.maximum(errors_without_pivoting, roundoff_floor),
        "o-",
        label="Without pivoting",
    )
    axis.loglog(
        epsilons,
        np.maximum(errors_with_pivoting, roundoff_floor),
        "s-",
        label="Partial pivoting",
    )
    axis.invert_xaxis()
    axis.set(
        xlabel="ε",
        ylabel="Relative error in x",
        title="Effect of pivoting on the ε system",
    )
    axis.grid(True, which="both", linestyle=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2d_pivoting_error.png", dpi=180)
    plt.close(figure)

    print("\nTask 2d relative errors:")
    print(" epsilon       without pivoting    partial pivoting")
    for epsilon, no_pivot, pivoted in zip(
        epsilons, errors_without_pivoting, errors_with_pivoting
    ):
        print(f" {epsilon:9.1e}   {no_pivot:16.4e}   {pivoted:16.4e}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261125)
    run_scaling(rng)
    run_repeated_solves(rng)
    run_pivoting_experiment()
    print(f"\nPlots saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
