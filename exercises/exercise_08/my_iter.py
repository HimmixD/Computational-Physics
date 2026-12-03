# Iterative solvers, exercise 8, task 1
import numpy as np


def forward_subst(L, b):
    # solve L y = b for a lower triangular matrix L (exercise 7)
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def back_subst(U, y):
    # solve U x = y for an upper triangular matrix U (exercise 7)
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def poisson_matrix(N):
    # matrix of the lecture notes: -1/2 u_{j-1} + u_j - 1/2 u_{j+1}, unknowns u_1, ..., u_{N-1}
    n = N - 1
    return np.eye(n) - 0.5 * np.eye(n, k=1) - 0.5 * np.eye(n, k=-1)


def solve(step, A, b, tol=1e-8, maxiter=100000, **kwargs):
    # start with x = 0 and repeat x = step(A, b, x) until the relative residual ||b - A x|| / ||b|| is < tol
    # returns x and the number of steps; extra arguments (e.g. omega=1.5) are passed on to step
    x = np.zeros(len(b))
    for k in range(1, maxiter + 1):
        x = step(A, b, x, **kwargs)
        res = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
        if res < tol:
            return x, k
        if not np.isfinite(res) or res > 1e10:
            print(f"diverged after {k} steps")
            return x, k
    print(f"not converged after {maxiter} steps")
    return x, maxiter


def jacobi_step(A, b, x):
    # one Jacobi step: D x_new = (L + U) x + b
    d = np.diag(A)                      # diagonal entries a_ii as a vector
    x_new = x + (b - A @ x) / d
    return x_new


def gauss_seidel_step(A, b, x):
    # one Gauss-Seidel step: (D - L) x_new = U x + b, solved by forward substitution
    b_new = b - np.triu(A, 1) @ x
    x_new = forward_subst(np.tril(A), b_new)
    return x_new


def sor_step(A, b, x, omega):
    # one SOR step: (D - omega L) x_new = [(1 - omega) D + omega U] x + omega b
    D = np.diag(np.diag(A))
    b_new = omega * b + ((1 - omega) * D - omega * np.triu(A, 1)) @ x
    A_new = D + omega * np.tril(A, -1)
    x_new = forward_subst(A_new, b_new)
    return x_new


def gauss_seidel_backward_step(A, b, x):
    # one backward Gauss-Seidel step: (D - U) x_new = L x + b, solved by back substitution
    x_new = back_subst(np.triu(A), b - np.tril(A, -1) @ x)
    return x_new


def iteration_matrices(A, omega):
    # M = P^{-1} Q for Jacobi, Gauss-Seidel and SOR (np.linalg.solve(P, Q) computes P^{-1} Q)
    A = np.array(A, dtype=float)
    D = np.diag(np.diag(A))
    L, U = -np.tril(A, -1), -np.triu(A, 1)
    return {"Jacobi": np.linalg.solve(D, L + U),
            "Gauss-Seidel": np.linalg.solve(D - L, U),
            f"SOR ({omega:.3f})": np.linalg.solve(D - omega * L, (1 - omega) * D + omega * U)}


def spectral_radius(M):
    return np.max(np.abs(np.linalg.eigvals(M)))
