# Exercise 7 - Task 2: LU experiments

Run the experiments from the repository root with:

```text
python exercises\exercise_07\exercise_07_task_2.py
```

The script uses the Task 1 routines in `my_lu.py`, NumPy, SciPy, and
Matplotlib. It saves four plots in `exercise_07_output/`. Timings depend on
the machine, so the script prints the measured slopes and speedups instead
of assuming fixed values.

## 2a - Scaling

For a dense \(N\times N\) matrix, LU factorization performs a number of
arithmetic operations proportional to \(N^3\). The expected log-log slope is
therefore about 3. The nested Python loops in `lu_nopivot` do this work
slowly; SciPy calls optimized compiled routines, which perform essentially
the same \(O(N^3)\) work with a much smaller constant factor. The speedup at
\(N=200\) is printed by the script. Timing slopes at small sizes can differ
from 3 because fixed Python/function-call overhead and hardware effects
matter more there.

In one run, the measured slopes were 3.06 for the loop implementation,
1.74 for the row updates, 2.40 for SciPy, and 1.16 for the substitutions.
These are empirical fits, not changes to the theoretical complexity:
small-matrix overhead and runtime/BLAS variability notably affect the
vectorized and substitution measurements. SciPy timings also varied between
runs on this machine, so its fitted slope and speedup should be read as
rough measurements. In the final run, SciPy was about 640 times faster than
the Python loop at \(N=200\).

Once \(L\) and \(U\) are available, forward and back substitution each take
\(O(N^2)\) operations, so their expected slope is about 2. The scaling plot
for this step compares the Task 1 substitutions with SciPy's `lu_solve`.
Factorization and solution timings are separate: the solve plots exclude
the Task 1 factorization, while the SciPy solve timings exclude the SciPy
factorization.

**Plot:** `exercise_07_output/task_2a_2b_lu_timing.png` and
`exercise_07_output/task_2a_solve_timing.png`.

## 2b - Faster row updates

`lu_vectorized` keeps the loop over pivot columns, but updates all rows below
each pivot in one NumPy operation. It computes the elimination multipliers
as a vector and subtracts their outer product with the pivot row from the
remaining matrix. The script checks that its \(L\) and \(U\) agree with
`lu_nopivot` before timing either implementation.

Vectorization does not change the \(O(N^3)\) amount of arithmetic, so the
theoretical slope stays near 3. It reduces Python-loop overhead and lets
NumPy's compiled array operations handle many updates together; this mainly
reduces the prefactor. The measured slope and the speedup at \(N=200\) are
printed with the timings.

**Plot:** The same factorization plot as in 2a includes the loop, vectorized,
and SciPy implementations.

## 2c - Reusing one factorization

For each new right-hand side, `np.linalg.solve(A, b)` factors \(A\) again.
Repeating that for \(k\) vectors costs approximately \(O(kN^3)\). Factoring
once and reusing the factors costs \(O(N^3)+O(kN^2)\): the one-time
factorization is followed by forward/back substitutions for each vector.
For \(N=1000\) and \(k=1,\ldots,100\), the plot shows cumulative elapsed
times for both approaches; the script prints the measured speedup at
\(k=100\). Reuse becomes more advantageous as the number of right-hand sides
increases, since the expensive factorization is paid only once.

In the final run, reusing the factorization was about 37 times faster at
\(k=100\); this ratio is hardware- and library-dependent.

**Plot:** `exercise_07_output/task_2c_repeated_rhs_timing.png`.

## 2d - Why pivoting?

For the given system

$$
\begin{pmatrix}\epsilon&1\\1&1\end{pmatrix}x=
\begin{pmatrix}1\\2\end{pmatrix},
\qquad
x_{\rm exact}=
\begin{pmatrix}
\frac{1}{1-\epsilon}\\[2pt]
\frac{1-2\epsilon}{1-\epsilon}
\end{pmatrix},
$$

the first pivot without pivoting is \(\epsilon\). Elimination divides by
this value, so rounding errors are amplified roughly in proportion to
\(1/\epsilon\). For sufficiently small \(\epsilon\), the computed solution
is useless (an error of order one, rather than a small relative error).
There is no single universal cutoff: it depends on floating-point precision
and implementation, and is visible in the printed errors and plot.
In the run shown by the script, the error first became order one at
\(\epsilon=10^{-16}\), so the no-pivot result is clearly useless from there
down. It had already started to degrade at larger \(\epsilon\), reaching
about \(10^{-5}\) error at \(\epsilon=10^{-12}\).

Partial pivoting swaps the rows so that the first pivot is 1 instead of
\(\epsilon\). The second pivot is then \(1-\epsilon\), which remains close
to 1 throughout this range. Thus the calculation avoids division by a tiny
number and the relative error stays near floating-point round-off. The
error can fluctuate slightly because floating-point arithmetic is discrete.

**Plot:** `exercise_07_output/task_2d_pivoting_error.png`; the horizontal
axis is reversed so that decreasing \(\epsilon\) runs from left to right.
