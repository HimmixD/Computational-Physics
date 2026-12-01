"""Experiments for Exercise 7, Task 2."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve_triangular

from my_lu import (
    back_subst,
    forward_subst,
    gauss_solve_pivot,
    lu_nopivot,
    lu_solve_nopivot,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "exercise_07_output"


def lu_vectorized(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """No-pivot LU using a vectorized rank-one trailing-matrix update."""
    n = A.shape[0]
    U = np.array(A, dtype=float, copy=True)
    L = np.eye(n)
    for k in range(n - 1):
        multipliers = U[k + 1 :, k] / U[k, k]
        L[k + 1 :, k] = multipliers
        U[k + 1 :, k:] -= multipliers[:, None] * U[k, k:]
    return L, U


def lu_blocked(A: np.ndarray, block_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """No-pivot blocked LU; trailing blocks are updated by optimized BLAS."""
    n = A.shape[0]
    U = np.array(A, dtype=float, copy=True)
    L = np.eye(n)

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        width = stop - start

        # Factor the diagonal block with vectorized elimination.
        for offset in range(width - 1):
            pivot = start + offset
            multipliers = U[pivot + 1 : stop, pivot] / U[pivot, pivot]
            L[pivot + 1 : stop, pivot] = multipliers
            U[pivot + 1 : stop, pivot] = 0.0
            U[pivot + 1 : stop, pivot + 1 : stop] -= (
                multipliers[:, None] * U[pivot, pivot + 1 : stop]
            )

        if stop == n:
            continue

        diagonal_l = L[start:stop, start:stop]
        diagonal_u = U[start:stop, start:stop]

        # Solve L11 U12 = A12 and L21 U11 = A21 without forming inverses.
        upper_right = solve_triangular(
            diagonal_l,
            U[start:stop, stop:],
            lower=True,
            unit_diagonal=True,
            check_finite=False,
        )
        lower_left = solve_triangular(
            diagonal_u.T,
            U[stop:, start:stop].T,
            lower=True,
            check_finite=False,
        ).T

        U[start:stop, stop:] = upper_right
        L[stop:, start:stop] = lower_left
        U[stop:, start:stop] = 0.0
        U[stop:, stop:] -= lower_left @ upper_right

    return L, U


def random_diagonally_dominant_matrix(n: int, rng: np.random.Generator) -> np.ndarray:
    matrix = rng.standard_normal((n, n))
    matrix += n * np.eye(n)
    return matrix


def elapsed(function, *args, repeats: int = 1) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def loglog_slope(sizes: np.ndarray, times: np.ndarray) -> float:
    positive = times > 0
    return float(np.polyfit(np.log(sizes[positive]), np.log(times[positive]), 1)[0])


def write_rows(path: Path, header: list[str], rows: list[list[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def plot_lu_timings(
    output_dir: Path,
    small_sizes: np.ndarray,
    loop_times: np.ndarray,
    vector_times: np.ndarray,
    blocked_times: np.ndarray,
    scipy_sizes: np.ndarray,
    scipy_times: np.ndarray,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.loglog(small_sizes, loop_times, "o-", label="my_lu.lu_nopivot (loops)")
    axis.loglog(small_sizes, vector_times, "s-", label="Vectorized rank-one update")
    axis.loglog(small_sizes, blocked_times, "^-", label="Blocked LU (BLAS)")
    axis.loglog(scipy_sizes, scipy_times, "d-", label="scipy.linalg.lu_factor")
    axis.set(
        xlabel="Matrix size N",
        ylabel="Factorization time [s]",
        title="LU factorization scaling (Tasks 2a and 2b)",
    )
    axis.grid(True, which="both", ls=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "task_2a_2b_lu_timing.png", dpi=180)
    plt.close(figure)


def plot_solve_timings(
    output_dir: Path, sizes: np.ndarray, times: np.ndarray
) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.loglog(sizes, times, "o-", label="Forward + back substitution")
    axis.set(
        xlabel="Matrix size N",
        ylabel="Solve time [s]",
        title="Solve step after LU factorization",
    )
    axis.grid(True, which="both", ls=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "task_2a_solve_timing.png", dpi=180)
    plt.close(figure)


def task_2a_2b(
    output_dir: Path, rng: np.random.Generator, include_large: bool = True
) -> None:
    small_sizes = np.arange(20, 201, 20)
    loop_times = []
    vector_times = []
    blocked_times = []
    solve_times = []

    for n in small_sizes:
        matrix = random_diagonally_dominant_matrix(int(n), rng)
        loop_l, loop_u = lu_nopivot(matrix)
        vector_l, vector_u = lu_vectorized(matrix)
        block_l, block_u = lu_blocked(matrix)

        for candidate_l, candidate_u in ((vector_l, vector_u), (block_l, block_u)):
            if not np.allclose(candidate_l, loop_l, rtol=1e-10, atol=1e-12):
                raise AssertionError(f"L differs from my_lu.lu_nopivot at N={n}")
            if not np.allclose(candidate_u, loop_u, rtol=1e-10, atol=1e-12):
                raise AssertionError(f"U differs from my_lu.lu_nopivot at N={n}")

        repeats = 3
        loop_times.append(elapsed(lu_nopivot, matrix, repeats=repeats))
        vector_times.append(elapsed(lu_vectorized, matrix, repeats=repeats))
        blocked_times.append(elapsed(lu_blocked, matrix, repeats=repeats))

        rhs = rng.standard_normal(int(n))
        solve_times.append(
            elapsed(lu_solve_nopivot, loop_l, loop_u, rhs, repeats=10)
        )

    small_sizes = small_sizes.astype(float)
    loop_times = np.asarray(loop_times)
    vector_times = np.asarray(vector_times)
    blocked_times = np.asarray(blocked_times)
    solve_times = np.asarray(solve_times)
    write_rows(
        output_dir / "task_2a_small_matrix_timings.csv",
        ["N", "my_lu_loop_s", "vectorized_s", "blocked_s", "substitution_s"],
        [
            [n, loop, vector, blocked, solve]
            for n, loop, vector, blocked, solve in zip(
                small_sizes, loop_times, vector_times, blocked_times, solve_times
            )
        ],
    )

    scipy_max_size = 5000 if include_large else 500
    scipy_sizes = np.unique(np.rint(np.geomspace(100, scipy_max_size, 9)).astype(int))
    scipy_times = []
    for n in scipy_sizes:
        matrix = random_diagonally_dominant_matrix(int(n), rng)
        scipy_times.append(elapsed(lu_factor, matrix, repeats=1))
        print(f"scipy.linalg.lu_factor N={n}: {scipy_times[-1]:.6g} s")
        del matrix
    scipy_times = np.asarray(scipy_times)
    write_rows(
        output_dir / "task_2a_scipy_timings.csv",
        ["N", "scipy_lu_factor_s"],
        [[n, seconds] for n, seconds in zip(scipy_sizes, scipy_times)],
    )

    plot_lu_timings(
        output_dir,
        small_sizes,
        loop_times,
        vector_times,
        blocked_times,
        scipy_sizes,
        scipy_times,
    )
    plot_solve_timings(output_dir, small_sizes, solve_times)

    print("\nMeasured log-log slopes (small-N range; sensitive to overhead):")
    print(f"  my_lu loop: {loglog_slope(small_sizes, loop_times):.2f}")
    print(f"  vectorized: {loglog_slope(small_sizes, vector_times):.2f}")
    print(f"  blocked:    {loglog_slope(small_sizes, blocked_times):.2f}")
    print(f"  substitutions: {loglog_slope(small_sizes, solve_times):.2f}")
    print(f"  scipy.lu_factor: {loglog_slope(scipy_sizes, scipy_times):.2f}")
    print(
        "  speedup at N=200 (loop / blocked): "
        f"{loop_times[-1] / blocked_times[-1]:.2f}x"
    )


def task_2c(output_dir: Path, rng: np.random.Generator, n: int = 1000) -> None:
    matrix = random_diagonally_dominant_matrix(n, rng)
    right_hand_sides = rng.standard_normal((100, n))

    # Warm up both paths before recording the repeated solves.
    np.linalg.solve(matrix, right_hand_sides[0])
    lu_solve(lu_factor(matrix), right_hand_sides[0], check_finite=False)

    factor_start = time.perf_counter()
    factors, pivots = lu_factor(matrix, check_finite=False)
    factor_time = time.perf_counter() - factor_start

    direct_cumulative = []
    factor_once_cumulative = []
    direct_elapsed = 0.0
    solve_elapsed = 0.0
    for rhs in right_hand_sides:
        start = time.perf_counter()
        np.linalg.solve(matrix, rhs)
        direct_elapsed += time.perf_counter() - start
        direct_cumulative.append(direct_elapsed)

        start = time.perf_counter()
        lu_solve((factors, pivots), rhs, check_finite=False)
        solve_elapsed += time.perf_counter() - start
        factor_once_cumulative.append(factor_time + solve_elapsed)

    k_values = np.arange(1, 101)
    direct_cumulative = np.asarray(direct_cumulative)
    factor_once_cumulative = np.asarray(factor_once_cumulative)
    write_rows(
        output_dir / "task_2c_repeated_rhs_timings.csv",
        ["k", "k_times_numpy_solve_s", "one_lu_factor_plus_k_lu_solve_s"],
        [
            [k, direct, reused]
            for k, direct, reused in zip(
                k_values, direct_cumulative, factor_once_cumulative
            )
        ],
    )

    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.plot(k_values, direct_cumulative, label="k × np.linalg.solve")
    axis.plot(
        k_values,
        factor_once_cumulative,
        label="one lu_factor + k × lu_solve",
    )
    axis.set(
        xlabel="Number of right-hand sides k",
        ylabel="Cumulative time [s]",
        title=f"Repeated solves for one N={n} matrix",
    )
    axis.grid(True, ls=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "task_2c_repeated_rhs_timing.png", dpi=180)
    plt.close(figure)

    print(f"\nTask 2c, N={n}: LU factorization once = {factor_time:.6g} s")
    print(
        "  k=100: np.linalg.solve = "
        f"{direct_cumulative[-1]:.6g} s; reuse LU = "
        f"{factor_once_cumulative[-1]:.6g} s; speedup = "
        f"{direct_cumulative[-1] / factor_once_cumulative[-1]:.2f}x"
    )


def task_2d(output_dir: Path) -> None:
    epsilons = 10.0 ** (-np.arange(1, 21, dtype=float))
    reference_errors = []
    pivoted_errors = []
    no_pivot_errors = []

    for epsilon in epsilons:
        matrix = np.array([[epsilon, 1.0], [1.0, 1.0]])
        rhs = np.array([1.0, 2.0])
        exact = np.array(
            [1.0 / (1.0 - epsilon), (1.0 - 2.0 * epsilon) / (1.0 - epsilon)]
        )
        no_pivot_l, no_pivot_u = lu_nopivot(matrix)
        x_no_pivot = lu_solve_nopivot(no_pivot_l, no_pivot_u, rhs)
        x_pivoted = gauss_solve_pivot(matrix, rhs)
        scale = np.linalg.norm(exact)
        no_pivot_errors.append(np.linalg.norm(x_no_pivot - exact) / scale)
        pivoted_errors.append(np.linalg.norm(x_pivoted - exact) / scale)
        reference_errors.append(
            np.linalg.norm(np.linalg.solve(matrix, rhs) - exact) / scale
        )

    no_pivot_errors = np.asarray(no_pivot_errors)
    pivoted_errors = np.asarray(pivoted_errors)
    reference_errors = np.asarray(reference_errors)
    write_rows(
        output_dir / "task_2d_epsilon_errors.csv",
        ["epsilon", "relative_error_no_pivot", "relative_error_pivoted", "numpy_reference_error"],
        [
            [epsilon, no_pivot, pivoted, reference]
            for epsilon, no_pivot, pivoted, reference in zip(
                epsilons, no_pivot_errors, pivoted_errors, reference_errors
            )
        ],
    )

    figure, axis = plt.subplots(figsize=(8, 5.5))
    floor = np.finfo(float).tiny
    axis.loglog(epsilons, np.maximum(no_pivot_errors, floor), "o-", label="No pivoting")
    axis.loglog(epsilons, np.maximum(pivoted_errors, floor), "s-", label="Partial pivoting")
    axis.set(
        xlabel=r"$\epsilon$",
        ylabel=r"Relative error $\|x-x_{\mathrm{exact}}\|_2/\|x_{\mathrm{exact}}\|_2$",
        title="Effect of pivoting on the epsilon system",
    )
    axis.invert_xaxis()
    axis.grid(True, which="both", ls=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "task_2d_pivoting_error.png", dpi=180)
    plt.close(figure)

    print("\nTask 2d relative errors:")
    print(" epsilon       no pivot       partial pivoting")
    for epsilon, no_pivot, pivoted in zip(
        epsilons, no_pivot_errors, pivoted_errors
    ):
        print(f" {epsilon:9.1e}   {no_pivot:12.4e}   {pivoted:12.4e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-large",
        action="store_true",
        help="Skip the N=100..5000 SciPy benchmark and the N=1000 repeated-RHS test.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261125)
    task_2a_2b(OUTPUT_DIR, rng, include_large=not args.skip_large)
    if not args.skip_large:
        task_2c(OUTPUT_DIR, rng)
    task_2d(OUTPUT_DIR)
    print(f"\nPlots and CSV data saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
