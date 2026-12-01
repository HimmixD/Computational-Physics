"""LU decomposition, exercise 7, task 1."""
import numpy as np


def forward_subst(L, b):
    """Solve L y = b for a lower triangular matrix L."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):                      # i = 0, 1, ..., n-1
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def back_subst(U, y):
    """Solve U x = y for an upper triangular matrix U."""
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):          # i = n-1, n-2, ..., 0
        x[i] = (y[i] - U[i, i:] @ x[i:]) / U[i, i]
    return x


def lu_nopivot(A):
    """LU decomposition A = L U without pivoting."""
    n = A.shape[0]
    U = np.array(A, dtype=float)     # a float copy of A, it becomes U  (why float?)
    L = np.eye(n)
    for k in range(n - 1):           # pivot column k  (one step of the lecture)
        for i in range(k + 1, n):    # rows below the pivot
            L[i, k] = U[i, k] / U[k, k]
            for j in range(n):
                U[i, j] -= L[i, k] * U[k, j]
    return L, U


def lu_solve_nopivot(L, U, b):
    """Solve L U x = b: first L y = b, then U x = y."""
    y = forward_subst(L, b)
    return back_subst(U, y)


def gauss_solve_pivot(A, b):
    """Solve A x = b by Gaussian elimination with row swaps (partial pivoting)."""
    n = len(b)
    U = np.array(A, dtype=float)                # becomes the upper triangular matrix
    c = np.array(b, dtype=float)                # right-hand side, swapped and eliminated together with U
    for k in range(n - 1):
        # --- new: pivot search and row swap ---------------------------------------------------
        m = k + np.argmax(np.abs(U[k:, k]))     # row m >= k with the largest |U[m, k]|
        U[[k, m]] = U[[m, k]]                   # swap equations k and m ...
        c[[k, m]] = c[[m, k]]                   # ... including the right-hand side
        # --- elimination below the pivot, as in lu_nopivot ------------------------------------
        for i in range(k + 1, n):
            l = U[i, k] / U[k, k]
            for j in range(k, n):
                U[i, j] -= l * U[k, j]
            c[i] -= l * c[k]
    return back_subst(U, c)
