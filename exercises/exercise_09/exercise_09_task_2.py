"""Experiments for Exercise 9, Task 2."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg as scipy_cg, gmres, spilu

from my_cg import cg, poisson_matrix, rel_residuals, steepest_descent


OUTPUT_DIR = Path(__file__).resolve().parent / "exercise_09_task_2_output"
TOL = 1e-8


def poisson_system(N):
    """Return the 1D Poisson matrix and right-hand side from Task 1d."""
    A = csr_matrix(poisson_matrix(N))
    b = 0.5 / N**2 * np.ones(N - 1)
    return A, b


def count_scipy_cg(A, b, M=None):
    steps = [0]

    def count_step(_):
        steps[0] += 1

    x, info = scipy_cg(A, b, M=M, rtol=TOL, atol=0.0, callback=count_step)
    residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
    return steps[0], info, residual


def count_gmres(A, b, M=None):
    steps = [0]

    def count_step(_):
        steps[0] += 1

    x, info = gmres(
        A,
        b,
        M=M,
        rtol=TOL,
        atol=0.0,
        restart=len(b),
        callback=count_step,
        callback_type="pr_norm",
        maxiter=10000,
    )
    residual = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
    return steps[0], info, residual


def task_2a():
    Ns = np.array([16, 32, 64, 128, 256, 512, 1024])
    sd_steps = []
    cg_steps = []

    for N in Ns:
        A, b = poisson_system(N)
        x0 = np.zeros(N - 1)
        _, cg_path = cg(A, b, x0, tol=TOL)
        cg_steps.append(len(cg_path) - 1)
        if N <= 128:
            _, sd_path = steepest_descent(A, b, x0, tol=TOL)
            sd_steps.append(len(sd_path) - 1)

    kappa = 4 * Ns**2 / np.pi**2
    sd_reference = sd_steps[0] * kappa[: len(sd_steps)] / kappa[0]
    cg_reference = cg_steps[0] * np.sqrt(kappa) / np.sqrt(kappa[0])

    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.figure()
    plt.loglog(Ns[: len(sd_steps)], sd_steps, "o-", label="steepest descent")
    plt.loglog(Ns, cg_steps, "s-", label="CG")
    plt.loglog(
        Ns[: len(sd_steps)], sd_reference, "--", label=r"$\kappa$ scaling (anchored)"
    )
    plt.loglog(Ns, cg_reference, "--", label=r"$\sqrt{\kappa}$ scaling (anchored)")
    plt.xlabel("N")
    plt.ylabel("steps to relative residual < 1e-8")
    plt.title("Poisson problem: iteration counts")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task_2a_cost.png", dpi=160)
    plt.close()

    print("2a - steps to relative residual < 1e-8")
    print("   N   steepest descent   CG")
    for i, N in enumerate(Ns):
        sd_count = str(sd_steps[i]) if i < len(sd_steps) else "-"
        print(f"{N:5d}   {sd_count:17s}   {cg_steps[i]}")

    sd_slope = np.polyfit(np.log(Ns[: len(sd_steps)]), np.log(sd_steps), 1)[0]
    cg_slope = np.polyfit(np.log(Ns), np.log(cg_steps), 1)[0]
    print(f"Measured log-log slopes: steepest descent {sd_slope:.2f}, CG {cg_slope:.2f}")


def task_2b():
    N = 64
    A, b = poisson_system(N)
    rng = np.random.default_rng(2026)
    s = rng.uniform(1.0, 10.0, size=N - 1)
    scaled_A = diags(s, format="csr") @ A
    scaled_b = s * b

    _, cg_path = cg(scaled_A, scaled_b, np.zeros(N - 1), tol=TOL, maxiter=100)
    cg_residuals = rel_residuals(scaled_A, scaled_b, cg_path)

    gmres_results = {}
    for restart in (N - 1, 20):
        history = []
        _, info = gmres(
            scaled_A,
            scaled_b,
            restart=restart,
            rtol=TOL,
            atol=0.0,
            callback=history.append,
            callback_type="pr_norm",
            maxiter=10000,
        )
        gmres_results[restart] = (history, info)

    plt.figure()
    plt.semilogy(np.arange(len(cg_residuals)), cg_residuals, label="custom CG")
    for restart, (history, _) in gmres_results.items():
        plt.semilogy(
            np.arange(1, len(history) + 1),
            history,
            label=f"GMRES, restart={restart}",
        )
    plt.xlabel("iteration")
    plt.ylabel(r"$\|b-Ax_k\|/\|b\|$")
    plt.title("Row-scaled Poisson system (N=64)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "task_2b_gmres.png", dpi=160)
    plt.close()

    print("\n2b - row-scaled system, N=64")
    print(
        f"custom CG: {len(cg_path) - 1} steps, "
        f"final relative residual {cg_residuals[-1]:.3e}"
    )
    for restart, (history, info) in gmres_results.items():
        print(
            f"GMRES restart={restart}: {len(history)} steps, "
            f"final residual estimate {history[-1]:.3e}, info={info}"
        )


def task_2c():
    N = 64
    A, b = poisson_system(N)
    rng = np.random.default_rng(2026)
    s = rng.uniform(1.0, 10.0, size=N - 1)
    scaled_A = diags(s, format="csr") @ A
    scaled_b = s * b

    A_jacobi = diags(1.0 / A.diagonal(), format="csr")
    scaled_jacobi = diags(1.0 / scaled_A.diagonal(), format="csr")
    A_ilu = LinearOperator(A.shape, matvec=spilu(A.tocsc()).solve)
    scaled_ilu = LinearOperator(
        scaled_A.shape, matvec=spilu(scaled_A.tocsc()).solve
    )

    print("\n2c - preconditioned iteration counts")
    print("system      method       steps   info   relative residual")
    for name, matrix, rhs, solver, preconditioners in (
        ("A", A, b, count_scipy_cg, (None, A_jacobi, A_ilu)),
        (
            "SA",
            scaled_A,
            scaled_b,
            count_gmres,
            (None, scaled_jacobi, scaled_ilu),
        ),
    ):
        for label, M in zip(("none", "Jacobi", "spilu"), preconditioners):
            steps, info, residual = solver(matrix, rhs, M=M)
            print(f"{name:8s}   {label:8s}   {steps:5d}   {info:4d}   {residual:.3e}")


def main():
    task_2a()
    task_2b()
    task_2c()


if __name__ == "__main__":
    main()
