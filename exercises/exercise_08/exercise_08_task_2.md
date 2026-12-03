# Exercise 8 - Task 2: Iterative solver experiments

Run the analysis from the repository root with:

```text
python exercises\exercise_08\exercise_08_task_2.py
```

The script imports the Task 1 routines from `my_iter.py` and the no-pivot LU
implementation from Exercise 7. It saves the plots in
`exercise_08_task_2_output/`. Timing results depend on the machine; the
script measures them rather than assuming fixed values.

## 2a - Cost and convergence

For the 1D Poisson problem, the measured slopes of iteration count versus
interval count \(N\) were 2.00 for Jacobi, 2.00 for Gauss-Seidel, and 1.01
for optimally relaxed SOR. This agrees with the spectral radii: Jacobi and
Gauss-Seidel have \(\rho\) approaching 1 at a rate proportional to
\(1/N^2\), so they need \(O(N^2)\) steps. With
\(\omega_{\rm opt}=2/(1+\sin(\pi/N))\), SOR needs \(O(N)\) steps. The dashed
curves in the iteration plot use \(\ln(10^{-8})/\ln(\rho)\); the measured
counts are close to these estimates.

| \(N\) | Jacobi steps | Gauss-Seidel steps | SOR steps |
|---:|---:|---:|---:|
| 8 | 233 | 117 | 29 |
| 16 | 946 | 474 | 59 |
| 32 | 3,798 | 1,900 | 118 |
| 64 | 15,203 | 7,603 | 237 |
| 128 | 60,817 | 30,410 | 474 |
| 256 | 243,259 | 121,631 | 949 |

With the full matrix, each iteration costs \(O(N^2)\), so the total costs
are \(O(N^4)\) for Jacobi and Gauss-Seidel and \(O(N^3)\) for SOR. The
stencil implementations use only neighboring values, so a sweep costs
\(O(N)\): their total costs are \(O(N^3)\) for Jacobi and Gauss-Seidel and
\(O(N^2)\) for SOR. The cost plot estimates iterative totals as the measured
time per sweep multiplied by the measured number of steps. It compares
these with elapsed times for Exercise 7 LU (factorization and solve) and the
Thomas algorithm. Thomas is \(O(N)\) for this tridiagonal system, so it is
the natural choice for a direct 1D solve. Iterative methods are useful for
large sparse problems when a sweep is cheap and only a moderate number of
steps is needed, especially when direct factorization would require much
more storage or work.

Gauss-Seidel cannot update all entries with independent NumPy slices: each
new entry uses the already updated value immediately to its left, while
using the old value to its right. That sequential dependency prevents a
single simultaneous vectorized update. Jacobi, in contrast, uses only the
old iterate and can be vectorized directly.

**Plots:** `task_2a_iteration_counts.png` and `task_2a_total_cost.png`.

## 2b - Optimal relaxation

For \(N=64\), the minimum measured step count occurs at
\(\omega=1.90645\), matching \(2/(1+\sin(\pi/64))\), and takes 237 steps.
The curve is sharp because the spectral radius is close to 1 away from the
optimal value; even a small change in \(\omega\) makes the slowest error
mode decay much more slowly. Increasing \(\omega\) too far eventually
causes divergence.

**Plot:** `task_2b_optimal_omega.png`.

## 2c - Damping error modes

For Jacobi, the sine modes are eigenvectors with eigenvalues
\(\cos(n\pi/N)\). The lowest-frequency mode and the alternating
high-frequency mode therefore both decay slowly: their eigenvalue
magnitudes are close to 1. Explicit Euler for the diffusion equation has
mode factor \(1-4r\sin^2(n\pi/(2N))\), where \(r=\Delta t/\Delta x^2\).
At \(r=0.55\), the highest mode has a factor about \(-1.20\), so it changes
sign and grows each sweep; this violates the explicit diffusion stability
limit \(r\leq 0.5\). At \(r=0.5\), its update is exactly Jacobi.

For the highest mode \(n=63\), one measured sweep reduces its norm by about
0.333 with Gauss-Seidel, compared with about 0.599 for Euler at \(r=0.4\)
and about 0.999 for Jacobi. Thus Gauss-Seidel removes this zig-zag error
fastest among the methods compared. Gauss-Seidel's sine-mode norm ratios
are measured directly because those sine vectors are not generally
eigenvectors of its iteration matrix.

**Plot:** `task_2c_mode_damping.png`.

## 2d - Stopping criterion

For Jacobi with \(N=64\), stopping when the update norm first falls below
\(10^{-8}\) takes 9,447 steps. At that point the true error norm is
\(8.284\times10^{-6}\), about 829 times the update norm. The slowest mode
dominates late in the iteration. For that mode, an update is approximately
\((1-\rho)\) times the current error, so the error/update ratio is
approximately \(1/(1-\rho)\). Here \(1/(1-\rho)\approx830\), in close
agreement with the measured factor. A small update alone therefore does
not imply an equally small solution error.

**Plot:** `task_2d_stopping_criteria.png`.

## 2e - Is Gauss-Seidel always better?

The norms and spectral radii from the script are:

| System | Method | \(\rho(M)\) | \(\|M\|_2\) | \(\|M\|_\infty\) |
|---|---|---:|---:|---:|
| First \(3\times3\) | Jacobi | 0.0000 | 3.4641 | 4.0000 |
| First \(3\times3\) | Gauss-Seidel | 2.0000 | 4.8442 | 5.0000 |
| Off-diagonal 0.9 | Jacobi | 1.8000 | 1.8000 | 1.8000 |
| Off-diagonal 0.9 | Gauss-Seidel | 0.8538 | 1.5345 | 1.8000 |
| Exercise 7 \(4\times4\) | Jacobi | 0.8771 | 0.9334 | 1.1667 |
| Exercise 7 \(4\times4\) | Gauss-Seidel | 0.7699 | 0.9817 | 0.9464 |

Gauss-Seidel is not always better: for the first system, Jacobi converges
(its iteration matrix is nilpotent) while Gauss-Seidel diverges. For the
matrix with off-diagonal entries 0.9, the reverse happens. An induced norm
larger than 1 does not rule out convergence: Gauss-Seidel on that latter
matrix has both reported norms greater than 1, but \(\rho(M)=0.8538<1\).
The exact convergence condition for a stationary iteration is
\(\rho(M)<1\). Strict diagonal dominance is a common sufficient condition;
Gauss-Seidel also converges for symmetric positive-definite matrices.

## 2f - Two-dimensional Poisson problem

In 2D the number of unknowns is \(N^2\). The script compares vectorized
Jacobi, red-black SOR, sparse direct solution, and dense LU on small grids.
Each iterative sweep still costs \(O(N^2)\), but convergence takes more
iterations as the grid is refined. A dense matrix now has \(O(N^4)\)
entries, and dense LU has \(O(N^6)\) work when expressed in terms of the
grid width \(N\), so it becomes impractical quickly. Sparse methods avoid
storing the many zero entries; red-black ordering also lets each color be
updated in parallel within a sweep. This is a substantial storage and
scaling difference from the tridiagonal 1D problem, where Thomas solves in
linear time.

**Plot:** `task_2f_2d_cost.png`.
