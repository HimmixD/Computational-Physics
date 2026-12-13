# Exercise 9 – Task 2: Experimente mit den Solvern

Ausführung vom Repository-Hauptverzeichnis:

```text
python exercises\exercise_09\exercise_09_task_2.py
```

Das Skript verwendet das Poisson-System aus Task 1d und speichert die Plots
unter `exercises/exercise_09/exercise_09_task_2_output/`.

## 2a – Kosten

Die Schrittzahlen bis zum relativen Residuum unter \(10^{-8}\) sind:

| \(N\) | Steepest Descent | CG |
|---:|---:|---:|
| 16 | 946 | 8 |
| 32 | 3 834 | 16 |
| 64 | 15 422 | 32 |
| 128 | 61 828 | 64 |
| 256 | – | 128 |
| 512 | – | 256 |
| 1024 | – | 512 |

Die gemessenen Steigungen im Log-Log-Plot sind 2,01 für Steepest Descent und
1,00 für CG. Da \(\kappa \approx 4N^2/\pi^2\), wächst
\(\sqrt{\kappa}\) proportional zu \(N\). Steepest Descent folgt somit
\(\kappa\), CG folgt \(\sqrt{\kappa}\). Die Referenzkurven im Plot sind an
den jeweiligen ersten Messwert angepasst, um die Wachstumsraten zu vergleichen.
Bei \(N=1024\) wären für Steepest Descent ungefähr
\(61\,828(1024/128)^2 \approx 3{,}96\) Millionen Schritte zu erwarten.

**Plot:** `task_2a_cost.png`.

## 2b – Nicht symmetrisches System und GMRES

Das Skript multipliziert jede Gleichung bei \(N=64\) mit einem reproduzierbar
gezogenen Faktor \(s_i\in[1,10]\). Die Lösung bleibt gleich, weil dieselben
Faktoren auf beide Seiten angewandt werden und \(S\) invertierbar ist.
Die Matrix \(SA\) ist im Allgemeinen aber nicht symmetrisch. CG setzt eine
symmetrisch positiv definite Matrix voraus; seine Konjugiertheit und
Konvergenzgarantien gelten hier nicht. Im Test wächst das relative Residuum
des eigenen CG-Solvers bereits nach 100 Schritten auf etwa \(1{,}69\cdot10^6\).

GMRES mit `restart=63` (volle Krylov-Dimension für die 63 Unbekannten)
konvergiert in 63 Schritten. Mit dem SciPy-Standard `restart=20` benötigt es
646 Schritte. GMRES speichert eine Basis des Krylov-Unterraums und die kleine
Hessenberg-Matrix für das Minimierungsproblem. Bei einem Restart verwirft es
die Basis und baut sie vom aktuellen Näherungswert aus neu auf; dadurch sinkt
der Speicherbedarf, aber zuvor aufgebaute Richtungen gehen verloren und es
können deutlich mehr Schritte nötig sein.

**Plot:** `task_2b_gmres.png`.

## 2c – Präconditionierer

Die Zählung verwendet CG für \(A\) und GMRES für \(SA\). Für GMRES wird hier
`restart=63` verwendet, damit der Einfluss des Präconditionierers nicht mit
dem Restart-Effekt aus 2b vermischt wird.

| System | Verfahren | Schritte |
|:---|:---|---:|
| \(A\) | CG, ohne Präconditionierer | 32 |
| \(A\) | CG, Jacobi | 32 |
| \(A\) | CG, `spilu` | 1 |
| \(SA\) | GMRES, ohne Präconditionierer | 63 |
| \(SA\) | GMRES, Jacobi | 32 |
| \(SA\) | GMRES, `spilu` | 1 |

Für \(A\) ist die Diagonale \(D=I\); Jacobi ist daher die Identität und ändert
CG nicht. Für \(SA\) ist die Diagonale \(D=S\). Die linke Jacobi-
Präconditionierung ergibt \(D^{-1}SA=A\) und entfernt damit die
Zeilenskalierung; hier sinkt die Schrittzahl von 63 auf 32.

Bei dieser tridiagonalen Matrix erzeugt die LU-Zerlegung keinen zusätzlichen
Fill-in und `spilu` ist exakt. Der Präconditionierer entspricht damit
\(A^{-1}\), sodass das präconditionierte System in einem Schritt gelöst wird.
Das ist allgemein kein kostenloser Vorteil: die Zerlegung braucht Zeit und
Speicher, und das Anwenden umfasst Dreieckslösungen. Bei allgemeineren
Matrizen kann ILU außerdem Fill-in haben oder nur eine Näherung der Inversen
liefern.
