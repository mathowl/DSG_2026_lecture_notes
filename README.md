# Chapter 5 experiments

Run `python reproduce_chapter5.py --output results` from this directory, or
`python experiments/reproduce_chapter5.py --output experiments/results --update-notes`
from the parent directory. The optional `--update-notes` flag copies the two main
PNGs to the notes' `pictures/chapter5` directory. Files in the selected results
directory are overwritten. Use a different `--output` to retain an earlier run.

## Model and numerical settings

The model couples both Lorenz vectors in all three coordinates:

\[
\dot x_i=f(x_i)+\alpha(x_j-x_i),\qquad i,j\in\{1,2\},\ i\ne j.
\]

The reference uses sigma=10, r=28, b=8/3, initial states (-10,10,25) and
(10,5,30), couplings 0.1, 1, and 60, and final time 60. Saved sample spacing
is 0.005. SciPy DOP853 uses adaptive internal steps with maximum step 0.02,
relative tolerance 1e-10 and absolute tolerance 1e-12. The settings are named
constants/dataclasses near the top of `reproduce_chapter5.py`; `settings.json`
records the actual run. This is a new specified realization: original figure
settings were not supplied and are unknown.

## Outputs

| File | Meaning |
|---|---|
| `chapter5_attractor.png/pdf` | Euclidean node separation versus time, alpha=0.1 and 60; the historical basename is retained. |
| `chapter5_time_series.png/pdf` | First coordinate of node 2 versus that of node 1, over t=10..60; these are agreement portraits. |
| `all_couplings.png/pdf` | Separation for all three couplings on a log scale; only display values are floored at 1e-14. |
| `linear_example.png/pdf/csv` | Two scalar linear equations checked against exact mean/difference solutions. |
| `lorenz_alpha_*.npz` | Arrays `time` (N,), `states` (N,2,3), `error_euclidean` (N,), plus alpha and initial states. |
| `lorenz_alpha_*.csv` | Time, six state coordinates, and Euclidean separation; header identifies every column. |
| `lyapunov_running.csv` | Accumulation time after the transient and the renormalized tangent exponent estimate. |
| `identity_master_stability.csv` | Kappa and estimated exponent Lambda_f-kappa; kappa=2*alpha for the pair. |
| `lyapunov_and_shift.png/pdf` | Running exponent estimate and the identity-coupling shift. |
| `settings.json` | Model, solver, initial conditions, output spacing, platform, and package versions. |
| `summary.json` | Analytical bounds, observed errors, refinement differences, and validation results. |

Example data loading:

```python
import numpy as np
run = np.load('results/lorenz_alpha_1.npz')
t = run['time']
x = run['states']
node1_first_coordinate = x[:, 0, 0]
error = run['error_euclidean']
```

The supplied run has tail RMS errors about 22.33, 7.14e-14, and 8.92e-14
for alpha=0.1, 1, and 60, respectively. The rigorous infinity-norm sufficient
pair bound is alpha>47.3568. A separate Euclidean bound gives alpha>20.0503.
The alpha=1 case demonstrates that neither bound is necessary. Small numerical
separations are at the precision floor; the exact final digits are not an
invariant of the model or the solver implementation.

## Lyapunov estimate

The code discards 20 isolated-system time units, then advances the isolated
state and one tangent vector for 200 units, renormalizing every 0.5 units.
Use `--lyapunov-time 500` to accumulate longer. The reference estimate is
about 0.91516. For identity coupling, the transverse variational fundamental
matrix factors exactly as exp(-kappa*(t-s))*T_f(t,s), so every asymptotic
Lyapunov exponent shifts by -kappa. The resulting estimated pair crossing
near alpha=0.45758 is a typical-orbit finite-time inference. Negative
estimated exponents do not prove uniform contraction or a global basin.

## Checks and numerical accuracy

`python test_mathematics.py` runs 14 independent regression checks of
identities and counterexamples, including corrected Jacobians and energies,
cluster gaps, Fiedler strictness, and the hypernetwork factor of two.
The main experiment additionally verifies the analytic scalar linear solution,
the absorbing ellipsoid at saved times, strong-pair decay, and the observed
weak/intermediate/strong behaviors. It repeats the first two time units with
rtol=1e-12, atol=1e-14, and max_step=0.01. Maximum coordinate differences in
the reference run are below 1.1e-7. The script raises an exception if its stated
numerical validation tolerances fail.

Long chaotic weak-coupling trajectories can diverge point by point after a
change of tolerances, hardware, or numerical libraries. Compare early-time
accuracy and the stated synchronization observables; do not interpret long
sample-path disagreement as a proof that a numerical implementation is wrong.
No stochastic seed is needed for the actual experiment. The checks use fixed
seeds only to sample deterministic regression-test states.
