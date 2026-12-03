"""Experiments for Exercise 8, Task 2."""

from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve

from my_iter import (
    gauss_seidel_step,
    iteration_matrices,
    jacobi_step,
    poisson_matrix,
    solve,
    sor_step,
    spectral_radius,
)

EXERCISE_07 = Path(__file__).resolve().parents[1] / "exercise_07"
sys.path.insert(0, str(EXERCISE_07))
from my_lu import lu_nopivot, lu_solve_nopivot

OUTPUT_DIR = Path(__file__).resolve().parent / "exercise_08_task_2_output"
TOL = 1e-8


def poisson_rhs(N):
    return np.full(N - 1, 0.5 / N**2)


def stencil_jacobi(b, x):
    x_new = b.copy()
    x_new[1:] += 0.5 * x[:-1]
    x_new[:-1] += 0.5 * x[1:]
    return x_new


def stencil_gauss_seidel(b, x):
    x_new = x.copy()
    for i in range(len(x)):
        left = x_new[i - 1] if i > 0 else 0.0
        right = x[i + 1] if i + 1 < len(x) else 0.0
        x_new[i] = b[i] + 0.5 * (left + right)
    return x_new


def stencil_sor(b, x, omega):
    x_new = x.copy()
    for i in range(len(x)):
        left = x_new[i - 1] if i > 0 else 0.0
        right = x[i + 1] if i + 1 < len(x) else 0.0
        target = b[i] + 0.5 * (left + right)
        x_new[i] += omega * (target - x_new[i])
    return x_new


def stencil_residual(b, x):
    ax = x.copy()
    ax[1:] -= 0.5 * x[:-1]
    ax[:-1] -= 0.5 * x[1:]
    return b - ax


def solve_stencil(step, b, omega=None, tol=TOL, maxiter=500_000):
    x = np.zeros_like(b)
    b_norm = np.linalg.norm(b)
    for k in range(1, maxiter + 1):
        x = step(b, x) if omega is None else step(b, x, omega)
        residual = np.linalg.norm(stencil_residual(b, x)) / b_norm
        if residual < tol:
            return x, k
    raise RuntimeError(f"Stencil iteration did not converge in {maxiter} steps")


def median_time(function, repeats=3):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def sweep_time(step, b, omega=None, sweeps=30):
    def run():
        x = np.zeros_like(b)
        for _ in range(sweeps):
            x = step(b, x) if omega is None else step(b, x, omega)

    return median_time(run) / sweeps


def thomas_solve(b):
    n = len(b)
    diagonal = np.ones(n)
    upper = np.full(n - 1, -0.5)
    lower = np.full(n - 1, -0.5)
    rhs = b.copy()

    for i in range(1, n):
        factor = lower[i - 1] / diagonal[i - 1]
        diagonal[i] -= factor * upper[i - 1]
        rhs[i] -= factor * rhs[i - 1]

    x = np.empty(n)
    x[-1] = rhs[-1] / diagonal[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (rhs[i] - upper[i] * x[i + 1]) / diagonal[i]
    return x


def task_2a():
    sizes = np.array([8, 16, 32, 64, 128, 256])
    methods = {
        "Jacobi": (stencil_jacobi, jacobi_step),
        "Gauss-Seidel": (stencil_gauss_seidel, gauss_seidel_step),
        "SOR": (stencil_sor, sor_step),
    }
    counts = {name: [] for name in methods}
    predicted = {name: [] for name in methods}
    costs = {f"Full {name}": [] for name in methods}
    costs.update({f"Stencil {name}": [] for name in methods})
    costs["LU (Exercise 7)"] = []
    costs["Thomas"] = []

    for N in sizes:
        matrix = poisson_matrix(int(N))
        rhs = poisson_rhs(int(N))
        omega = 2.0 / (1.0 + np.sin(np.pi / N))
        step_args = {"omega": omega}

        for name, (stencil_step, full_step) in methods.items():
            args = step_args if name == "SOR" else {}
            x, count = solve_stencil(stencil_step, rhs, **args)
            counts[name].append(count)
            matrix_name = f"SOR ({omega:.3f})" if name == "SOR" else name
            rho = spectral_radius(iteration_matrices(matrix, omega)[matrix_name])
            predicted[name].append(np.log(TOL) / np.log(rho))

            def full_iteration(b, x):
                return full_step(matrix, b, x, **args)

            costs[f"Full {name}"].append(count * sweep_time(full_iteration, rhs))
            costs[f"Stencil {name}"].append(
                count * sweep_time(stencil_step, rhs, **args)
            )

        lower, upper = lu_nopivot(matrix)
        lu_seconds = median_time(
            lambda: lu_solve_nopivot(*lu_nopivot(matrix), rhs), repeats=3
        )
        thomas_seconds = median_time(lambda: thomas_solve(rhs), repeats=3)
        costs["LU (Exercise 7)"].append(lu_seconds)
        costs["Thomas"].append(thomas_seconds)

        if not np.allclose(thomas_solve(rhs), solve_stencil(stencil_gauss_seidel, rhs)[0]):
            raise AssertionError("Thomas solution differs from Gauss-Seidel")
        if not np.allclose(lu_solve_nopivot(lower, upper, rhs), thomas_solve(rhs)):
            raise AssertionError("Exercise 7 LU solution differs from Thomas")

    figure, axis = plt.subplots(figsize=(8, 5.5))
    for name in methods:
        axis.loglog(sizes, counts[name], "o-", label=f"{name}, measured")
        axis.loglog(sizes, predicted[name], "--", label=f"{name}, ln(1e-8)/ln(rho)")
    axis.set(
        xlabel="Number of intervals N",
        ylabel="Steps to relative residual < 1e-8",
        title="2a: Iteration counts for the 1D Poisson problem",
    )
    axis.grid(True, which="both", linestyle=":")
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2a_iteration_counts.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 6))
    for name, values in costs.items():
        axis.loglog(sizes, values, "o-", label=name)
    axis.set(
        xlabel="Number of intervals N",
        ylabel="Estimated/elapsed time [s]",
        title="2a: Total solution cost (steps × time per step)",
    )
    axis.grid(True, which="both", linestyle=":")
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2a_total_cost.png", dpi=180)
    plt.close(figure)

    print("\n2a measured iteration-count slopes:")
    for name, values in counts.items():
        slope = np.polyfit(np.log(sizes), np.log(values), 1)[0]
        print(f"  {name:12s}: {slope:.2f}")
    print("2a counts (N: Jacobi, Gauss-Seidel, SOR):")
    for i, N in enumerate(sizes):
        print(
            f"  {N:3d}: {counts['Jacobi'][i]:6d}, "
            f"{counts['Gauss-Seidel'][i]:6d}, {counts['SOR'][i]:5d}"
        )


def task_2b():
    N = 64
    matrix = poisson_matrix(N)
    rhs = poisson_rhs(N)
    omega_opt = 2.0 / (1.0 + np.sin(np.pi / N))
    omegas = np.unique(np.append(np.linspace(1.0, 1.99, 60), omega_opt))
    counts, radii = [], []

    for omega in omegas:
        _, count = solve_stencil(stencil_sor, rhs, omega=float(omega))
        counts.append(count)
        name = f"SOR ({omega:.3f})"
        radii.append(spectral_radius(iteration_matrices(matrix, omega)[name]))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(omegas, counts, "o-", ms=3)
    axes[0].axvline(omega_opt, color="k", ls="--", label=f"optimal = {omega_opt:.4f}")
    axes[0].set(xlabel="Relaxation parameter omega", ylabel="Steps", title="2b: SOR steps")
    axes[0].grid(True, ls=":")
    axes[0].legend()
    axes[1].plot(omegas, radii, "o-", ms=3)
    axes[1].axvline(omega_opt, color="k", ls="--", label=f"optimal = {omega_opt:.4f}")
    axes[1].set(xlabel="Relaxation parameter omega", ylabel="Spectral radius", title="2b: SOR spectral radius")
    axes[1].grid(True, ls=":")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2b_optimal_omega.png", dpi=180)
    plt.close(figure)

    index = int(np.argmin(counts))
    print(
        f"\n2b: theoretical omega_opt={omega_opt:.5f}; "
        f"minimum measured steps at omega={omegas[index]:.5f} ({counts[index]} steps)"
    )


def task_2c():
    N = 64
    matrix = poisson_matrix(N)
    indices = np.arange(1, N)
    methods = {
        "Jacobi": [],
        "Gauss-Seidel": [],
        "Euler r=0.4": [],
        "Euler r=0.55": [],
    }
    predicted_jacobi = np.abs(np.cos(np.pi * indices / N))
    predicted_euler_04 = np.abs(1.0 - 4.0 * 0.4 * np.sin(np.pi * indices / (2 * N)) ** 2)
    predicted_euler_055 = np.abs(1.0 - 4.0 * 0.55 * np.sin(np.pi * indices / (2 * N)) ** 2)

    for mode in indices:
        x = np.sin(mode * np.pi * indices / N)
        norm = np.linalg.norm(x)
        methods["Jacobi"].append(np.linalg.norm(jacobi_step(matrix, np.zeros_like(x), x)) / norm)
        methods["Gauss-Seidel"].append(
            np.linalg.norm(gauss_seidel_step(matrix, np.zeros_like(x), x)) / norm
        )
        for ratio in (0.4, 0.55):
            x_new = x + ratio * (
                np.roll(x, 1) - 2.0 * x + np.roll(x, -1)
            )
            x_new[0] -= ratio * x[-1]
            x_new[-1] -= ratio * x[0]
            methods[f"Euler r={ratio}"].append(np.linalg.norm(x_new) / norm)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(indices, methods["Jacobi"], "o", ms=3, label="Jacobi, measured")
    axis.plot(indices, predicted_jacobi, "--", label="Jacobi eigenvalue magnitude")
    axis.plot(indices, methods["Gauss-Seidel"], "s", ms=3, label="Gauss-Seidel, measured")
    axis.plot(indices, methods["Euler r=0.4"], "^", ms=3, label="Explicit Euler, r=0.4")
    axis.plot(indices, predicted_euler_04, "--", label="Euler r=0.4 eigenvalue magnitude")
    axis.plot(indices, methods["Euler r=0.55"], "v", ms=3, label="Explicit Euler, r=0.55")
    axis.plot(indices, predicted_euler_055, "--", label="Euler r=0.55 eigenvalue magnitude")
    axis.axhline(1.0, color="k", lw=1, ls=":")
    axis.set(
        xlabel="Mode n",
        ylabel="One-sweep error reduction ||e_new|| / ||e_old||",
        title="2c: Damping of sine error modes (N=64)",
    )
    axis.grid(True, ls=":")
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2c_mode_damping.png", dpi=180)
    plt.close(figure)
    print(
        "\n2c: maximum Euler amplification at r=0.55 = "
        f"{max(methods['Euler r=0.55']):.3f}"
    )


def task_2d():
    N = 64
    matrix = poisson_matrix(N)
    rhs = poisson_rhs(N)
    exact = np.linalg.solve(matrix, rhs)
    x = np.zeros_like(rhs)
    errors, residuals, updates = [], [], []

    for _ in range(500_000):
        previous = x.copy()
        x = jacobi_step(matrix, rhs, x)
        errors.append(np.linalg.norm(x - exact))
        residuals.append(np.linalg.norm(rhs - matrix @ x))
        updates.append(np.linalg.norm(x - previous))
        if updates[-1] < TOL:
            break
    else:
        raise RuntimeError("Jacobi did not reach the update threshold")

    figure, axis = plt.subplots(figsize=(8, 5.5))
    steps = np.arange(1, len(errors) + 1)
    axis.semilogy(steps, errors, label="True error")
    axis.semilogy(steps, residuals, label="Residual")
    axis.semilogy(steps, updates, label="Update")
    axis.axhline(TOL, color="k", ls=":", label="1e-8 update threshold")
    axis.set(
        xlabel="Iteration k",
        ylabel="2-norm",
        title="2d: Jacobi stopping criteria (N=64)",
    )
    axis.grid(True, which="both", ls=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2d_stopping_criteria.png", dpi=180)
    plt.close(figure)

    rho = spectral_radius(iteration_matrices(matrix, 1.0)["Jacobi"])
    print(
        f"\n2d: stopped after {len(errors)} steps; update={updates[-1]:.3e}, "
        f"true error={errors[-1]:.3e}, error/update={errors[-1] / updates[-1]:.3f}, "
        f"1/(1-rho)={1.0 / (1.0 - rho):.1f}"
    )


def task_2e():
    systems = {
        "3x3 first": np.array([[1.0, 2.0, -2.0], [1.0, 1.0, 1.0], [2.0, 2.0, 1.0]]),
        "3x3 with 0.9": np.full((3, 3), 0.9) + 0.1 * np.eye(3),
        "Exercise 7 4x4": np.array(
            [[7.0, 3.0, -1.0, 2.0], [3.0, 8.0, 1.0, -4.0],
             [-1.0, 1.0, 4.0, -1.0], [2.0, -4.0, -1.0, 6.0]]
        ),
    }
    print("\n2e: iteration matrix norms")
    print("  system              method          rho       ||M||2     ||M||inf")
    for label, matrix in systems.items():
        matrices = iteration_matrices(matrix, 1.0)
        for method in ("Jacobi", "Gauss-Seidel"):
            iteration = matrices[method]
            print(
                f"  {label:19s} {method:13s} "
                f"{spectral_radius(iteration):8.4f} "
                f"{np.linalg.norm(iteration, 2):11.4f} "
                f"{np.linalg.norm(iteration, np.inf):11.4f}"
            )


def poisson_matrix_2d(N):
    one_d = diags(
        (-np.ones(N - 1), 2.0 * np.ones(N), -np.ones(N - 1)),
        (-1, 0, 1),
        format="csr",
    )
    identity = eye(N, format="csr")
    return kron(identity, one_d, format="csr") + kron(one_d, identity, format="csr")


def residual_2d(u, rhs):
    au = 4.0 * u.copy()
    au[1:, :] -= u[:-1, :]
    au[:-1, :] -= u[1:, :]
    au[:, 1:] -= u[:, :-1]
    au[:, :-1] -= u[:, 1:]
    return rhs - au


def jacobi_2d(rhs, tol=TOL, maxiter=100_000):
    u = np.zeros_like(rhs)
    rhs_norm = np.linalg.norm(rhs)
    for k in range(1, maxiter + 1):
        new = rhs.copy()
        new[1:, :] += u[:-1, :]
        new[:-1, :] += u[1:, :]
        new[:, 1:] += u[:, :-1]
        new[:, :-1] += u[:, 1:]
        new *= 0.25
        u = new
        if np.linalg.norm(residual_2d(u, rhs)) / rhs_norm < tol:
            return u, k
    raise RuntimeError("2D Jacobi did not converge")


def red_black_sor_2d(rhs, omega, tol=TOL, maxiter=100_000):
    N = rhs.shape[0]
    u = np.zeros_like(rhs)
    rows, columns = np.indices((N, N))
    red = (rows + columns) % 2 == 0
    rhs_norm = np.linalg.norm(rhs)

    for k in range(1, maxiter + 1):
        for color in (red, ~red):
            neighbors = np.zeros_like(u)
            neighbors[1:, :] += u[:-1, :]
            neighbors[:-1, :] += u[1:, :]
            neighbors[:, 1:] += u[:, :-1]
            neighbors[:, :-1] += u[:, 1:]
            target = 0.25 * (rhs + neighbors)
            u[color] += omega * (target[color] - u[color])
        if np.linalg.norm(residual_2d(u, rhs)) / rhs_norm < tol:
            return u, k
    raise RuntimeError("2D red-black SOR did not converge")


def task_2f():
    grid_sizes = np.array([4, 8, 12, 16, 20])
    unknowns = grid_sizes**2
    timings = {name: [] for name in ("Jacobi", "Red-black SOR", "Sparse LU", "Dense LU")}
    iteration_counts = []

    for N in grid_sizes:
        h = 1.0 / (N + 1)
        rhs_grid = np.full((N, N), h**2)
        rhs = rhs_grid.ravel()
        matrix = poisson_matrix_2d(int(N))
        omega = 2.0 / (1.0 + np.sin(np.pi / (N + 1)))

        start = time.perf_counter()
        _, jacobi_steps = jacobi_2d(rhs_grid)
        timings["Jacobi"].append(time.perf_counter() - start)
        start = time.perf_counter()
        _, sor_steps = red_black_sor_2d(rhs_grid, omega)
        timings["Red-black SOR"].append(time.perf_counter() - start)
        timings["Sparse LU"].append(
            median_time(lambda: spsolve(matrix, rhs), repeats=3)
        )
        dense = matrix.toarray()
        timings["Dense LU"].append(
            median_time(
                lambda: lu_solve(lu_factor(dense), rhs),
                repeats=3,
            )
        )
        iteration_counts.append((jacobi_steps, sor_steps))

    figure, axis = plt.subplots(figsize=(8, 5.5))
    for name, values in timings.items():
        axis.loglog(unknowns, values, "o-", label=name)
    axis.set(
        xlabel="Number of unknowns N²",
        ylabel="Elapsed time [s]",
        title="2f: 2D Poisson solve costs",
    )
    axis.grid(True, which="both", ls=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "task_2f_2d_cost.png", dpi=180)
    plt.close(figure)
    print("\n2f: N, unknowns, Jacobi steps, red-black SOR steps")
    for N, n_unknowns, counts in zip(grid_sizes, unknowns, iteration_counts):
        print(f"  {N:2d}, {n_unknowns:4d}, {counts[0]:6d}, {counts[1]:5d}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    task_2a()
    task_2b()
    task_2c()
    task_2d()
    task_2e()
    task_2f()
    print(f"\nPlots saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
