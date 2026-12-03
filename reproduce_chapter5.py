#!/usr/bin/env python3
"""Fully specified realizations of the DSG 2026 Chapter 5 experiments.

Original plotting settings were not supplied. These experiments regenerate
new figures and data; they do not recover the original chaotic sample paths.
Run from any directory. No network access or random sampling is required.
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Parameters:
    sigma: float = 10.0
    r: float = 28.0
    b: float = 8.0 / 3.0
    epsilon: float = 0.01


@dataclass(frozen=True)
class Solver:
    method: str = 'DOP853'
    rtol: float = 1e-10
    atol: float = 1e-12
    max_step: float = 0.02


INITIAL = np.array([[-10.0, 10.0, 25.0], [10.0, 5.0, 30.0]])
COUPLINGS = (0.1, 1.0, 60.0)
PAIR_LAPLACIAN = np.array([[1.0, -1.0], [-1.0, 1.0]])


def lorenz(x: np.ndarray, p: Parameters = Parameters()) -> np.ndarray:
    """Lorenz vector field; last axis is the state coordinate."""
    x = np.asarray(x)
    u, v, w = x[..., 0], x[..., 1], x[..., 2]
    return np.stack((p.sigma * (v - u), u * (p.r - w) - v,
                     u * v - p.b * w), axis=-1)


def jacobian(x: np.ndarray, p: Parameters = Parameters()) -> np.ndarray:
    u, v, w = x
    return np.array([[-p.sigma, p.sigma, 0.0],
                     [p.r - w, -1.0, -u], [v, u, -p.b]])


def H(x: np.ndarray, p: Parameters = Parameters()) -> np.ndarray:
    x = np.asarray(x)
    return p.r * x[..., 0] ** 2 + p.sigma * x[..., 1] ** 2 + \
        p.sigma * (x[..., 2] - 2 * p.r) ** 2


def bounds(p: Parameters = Parameters()) -> dict[str, float]:
    if p.sigma < 1 or p.r <= 0 or p.b < 2 or p.epsilon <= 0:
        raise ValueError('Bounds require sigma >= 1, r > 0, b >= 2, epsilon > 0')
    c_star = p.sigma * p.b ** 2 * p.r ** 2 / (p.b - 1)
    c_eps = (1 + p.epsilon) * c_star
    q = np.sqrt(c_eps * (1 / p.r + 1 / p.sigma))
    alpha_c = max(0.0, p.r - 1 + q, -p.b + q)
    beta_bound = max(
        -p.sigma + 0.5 * (abs(p.sigma - p.r) + np.sqrt(2 * c_eps / p.sigma)),
        -1 + 0.5 * (abs(p.sigma - p.r) + np.sqrt(c_eps / p.sigma)),
        -p.b + 0.5 * np.sqrt(c_eps / p.sigma))
    return dict(C_star=float(c_star), C_epsilon=float(c_eps),
                alpha_c_infinity=float(alpha_c),
                pair_sufficient_alpha_infinity=float(alpha_c / 2),
                beta2_upper_bound=float(beta_bound),
                pair_sufficient_alpha_euclidean=float(beta_bound / 2))


def network_rhs(t: float, flat: np.ndarray, laplacian: np.ndarray,
                alpha: float, p: Parameters = Parameters()) -> np.ndarray:
    states = np.asarray(flat).reshape(laplacian.shape[0], 3)
    return (lorenz(states, p) - alpha * laplacian @ states).ravel()


def integrate(fun, initial, times, solver: Solver = Solver()):
    solution = solve_ivp(fun, (float(times[0]), float(times[-1])),
                         np.asarray(initial).ravel(), t_eval=times, **asdict(solver))
    if not solution.success:
        raise RuntimeError(solution.message)
    if solution.t.size != len(times) or not np.isfinite(solution.y).all():
        raise RuntimeError('Incomplete or nonfinite trajectory')
    return solution


def time_grid(t_end: float, dt: float) -> np.ndarray:
    if t_end <= 0 or dt <= 0:
        raise ValueError('t_end and dt must be positive')
    count = int(round(t_end / dt))
    if count < 1 or not np.isclose(count * dt, t_end, rtol=0, atol=1e-10):
        raise ValueError('t_end must be an integer multiple of dt')
    return np.linspace(0.0, t_end, count + 1)


def simulate_pair(alpha: float, t_end: float = 60.0, dt: float = 0.005,
                  p: Parameters = Parameters(), solver: Solver = Solver(),
                  initial: np.ndarray | None = None):
    if alpha < 0:
        raise ValueError('alpha must be nonnegative')
    initial = INITIAL if initial is None else np.asarray(initial, dtype=float)
    if initial.shape != (2, 3):
        raise ValueError('Expected two three-dimensional initial states')
    times = time_grid(t_end, dt)
    solution = integrate(lambda t, x: network_rhs(t, x, PAIR_LAPLACIAN, alpha, p),
                         initial, times, solver)
    states = solution.y.T.reshape(-1, 2, 3)
    difference = states[:, 0] - states[:, 1]
    return times, states, np.linalg.norm(difference, axis=1), solution.nfev


def lyapunov_exponent(p: Parameters, solver: Solver, duration: float = 200.0,
                       warmup: float = 20.0, interval: float = 0.5):
    """Finite-time largest-exponent estimate with tangent renormalization.

    The isolated transient is discarded. No estimate here proves uniform
    contraction. Identity coupling shifts every asymptotic exponent by -kappa.
    """
    if duration <= 0 or interval <= 0:
        raise ValueError('Lyapunov duration and renormalization interval must be positive')
    x = integrate(lambda t, y: lorenz(y, p), INITIAL[0],
                  np.array([0.0, warmup]), solver).y[:, -1]
    v = np.ones(3) / np.sqrt(3.0)
    elapsed = 0.0
    total = 0.0
    rows = []
    while elapsed < duration - 1e-12:
        step = min(interval, duration - elapsed)
        def combined(t, state):
            return np.r_[lorenz(state[:3], p), jacobian(state[:3], p) @ state[3:]]
        end = integrate(combined, np.r_[x, v], np.array([0.0, step]), solver).y[:, -1]
        x, v = end[:3], end[3:]
        length = np.linalg.norm(v)
        if length == 0 or not np.isfinite(length):
            raise RuntimeError('Degenerate tangent-vector norm')
        total += np.log(length)
        v = v / length
        elapsed += step
        rows.append((elapsed, total / elapsed))
    return float(total / elapsed), np.array(rows)


def write_csv(path: Path, columns, values):
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(values)


def save_plot(fig, path: Path):
    fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_pair_results(cases, output: Path):
    colors = ['#204d73', '#ba642e', '#337f61']
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)
    for ax, alpha, limit in zip(axes, [0.1, 60.0], [60.0, 1.0]):
        t, x, error = cases[alpha]
        keep = t <= limit
        ax.plot(t[keep], error[keep], lw=1.0, color=colors[0])
        ax.set(xlabel='Time', ylabel=r'$\|x_1(t)-x_2(t)\|_2$',
               title=fr'$\alpha={alpha:g}$', xlim=(0, limit), ylim=(0, None))
    save_plot(fig, output / 'chapter5_attractor')
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    for ax, alpha in zip(axes, [0.1, 60.0]):
        t, x, error = cases[alpha]
        keep = np.flatnonzero(t >= 10)[::2]
        ax.plot(x[keep, 0, 0], x[keep, 1, 0], color=colors[0], lw=0.55, alpha=0.85)
        ax.plot([-22, 22], [-22, 22], ls='--', color='#7f858a', lw=0.9, label='Agreement')
        ax.set(xlabel='First coordinate of node 1', ylabel='First coordinate of node 2',
               title=fr'$\alpha={alpha:g}$; $t\in[10,60]$',
               xlim=(-22, 22), ylim=(-22, 22), aspect='equal')
    save_plot(fig, output / 'chapter5_time_series')
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for (alpha, (t, x, error)), color in zip(cases.items(), colors):
        ax.semilogy(t, np.maximum(error, 1e-14), label=fr'$\alpha={alpha:g}$',
                    lw=0.9, color=color)
    ax.set(xlabel='Time', ylabel=r'$\|x_1-x_2\|_2$ (display floor $10^{-14}$)',
           title='Two Lorenz oscillators: conservative bounds versus observations',
           xlim=(0, 60), ylim=(1e-14, 1e2))
    ax.legend(loc='upper right')
    save_plot(fig, output / 'all_couplings')


def linear_experiment(output: Path, solver: Solver):
    a = 1.0
    initial = np.array([1.0, -0.5])
    times = np.linspace(0, 10, 1001)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    rows = []
    worst = 0.0
    for alpha, color in zip([0.25, 0.75], ['#ba642e', '#204d73']):
        sol = integrate(lambda t, x: a * x - alpha * PAIR_LAPLACIAN @ x,
                        initial, times, solver)
        difference = sol.y[0] - sol.y[1]
        exact_difference = (initial[0] - initial[1]) * np.exp((a - 2 * alpha) * times)
        mean = initial.mean() * np.exp(a * times)
        exact_states = np.c_[mean + exact_difference / 2, mean - exact_difference / 2]
        scaled = np.max(np.abs(sol.y.T - exact_states) / (1 + np.abs(exact_states)))
        worst = max(worst, float(scaled))
        ax.semilogy(times, np.abs(exact_difference), color=color, lw=1.5,
                    label=fr'$\alpha={alpha:g}$ (exact)')
        ax.semilogy(times[::40], np.abs(difference[::40]), '.', color=color, ms=4)
        rows.extend(zip(np.full(len(times), alpha), times, *sol.y, exact_difference))
    ax.set(xlabel='Time', ylabel=r'$|x_1-x_2|$', title='Scalar linear example: $a=1$')
    ax.legend()
    save_plot(fig, output / 'linear_example')
    write_csv(output / 'linear_example.csv',
              ['alpha', 'time', 'x1_numerical', 'x2_numerical', 'difference_exact'], rows)
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--lyapunov-time', type=float, default=200.0)
    parser.add_argument('--update-notes', action='store_true', help='Copy the two regenerated PNGs into pictures/chapter5')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    p, solver = Parameters(), Solver()
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': 0.17, 'savefig.facecolor': 'white'})
    constants = bounds(p)
    config = dict(parameters=asdict(p), solver=asdict(solver),
                  initial_states=INITIAL.tolist(), couplings=list(COUPLINGS),
                  t_end=60.0, sample_spacing=0.005,
                  state_portrait_interval=[10.0, 60.0],
                  lyapunov=dict(warmup=20.0, duration=args.lyapunov_time,
                                renormalization_interval=0.5,
                                initial_tangent=(np.ones(3) / np.sqrt(3)).tolist()),
                  provenance='New specified realizations; original figure settings are unknown.',
                  versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                matplotlib=matplotlib.__version__, platform=platform.platform()))
    (output / 'settings.json').write_text(json.dumps(config, indent=2) + '\n')
    cases, summaries = {}, []
    for alpha in COUPLINGS:
        t, x, error, nfev = simulate_pair(alpha, p=p, solver=solver)
        cases[alpha] = t, x, error
        tag = f'{alpha:g}'.replace('.', 'p')
        np.savez_compressed(output / f'lorenz_alpha_{tag}.npz',
                            time=t, states=x, error_euclidean=error,
                            alpha=alpha, initial_states=INITIAL)
        write_csv(output / f'lorenz_alpha_{tag}.csv',
                  ['time', 'node1_x', 'node1_y', 'node1_z', 'node2_x', 'node2_y', 'node2_z',
                   'error_euclidean'], np.c_[t, x.reshape(-1, 6), error])
        tail = t >= 30
        summary = dict(alpha=alpha, final_error=float(error[-1]),
                       tail_rms_error=float(np.sqrt(np.mean(error[tail] ** 2))),
                       max_H=float(np.max(H(x, p))), initial_error=float(error[0]),
                       function_evaluations=nfev)
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    plot_pair_results(cases, output)
    refinement = []
    refined = Solver(rtol=1e-12, atol=1e-14, max_step=0.01)
    for alpha in COUPLINGS:
        ta, xa, ea, _ = simulate_pair(alpha, t_end=2, p=p, solver=solver)
        tb, xb, eb, _ = simulate_pair(alpha, t_end=2, p=p, solver=refined)
        refinement.append(dict(alpha=alpha, horizon=2.0,
                               max_state_difference=float(np.max(np.abs(xa - xb))),
                               max_error_difference=float(np.max(np.abs(ea - eb)))))
    linear_error = linear_experiment(output, solver)
    largest, history = lyapunov_exponent(p, solver, duration=args.lyapunov_time)
    write_csv(output / 'lyapunov_running.csv', ['elapsed_time', 'finite_time_exponent'], history)
    kappa = np.linspace(0, 5, 501)
    write_csv(output / 'identity_master_stability.csv',
              ['kappa', 'estimated_transverse_exponent'], np.c_[kappa, largest - kappa])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), constrained_layout=True)
    axes[0].plot(*history.T, color='#204d73', lw=1)
    axes[0].set(xlabel='Accumulation time after warmup', ylabel='Exponent estimate',
                title='Isolated Lorenz tangent estimate')
    axes[1].plot(kappa, largest - kappa, color='#204d73')
    axes[1].axhline(0, color='#777777', ls='--', lw=0.8)
    axes[1].set(xlabel=r'$\kappa=\alpha\lambda$', ylabel=r'$\widehat\Lambda_f-\kappa$',
                title='Identity-coupling exponent shift')
    save_plot(fig, output / 'lyapunov_and_shift')
    strong_t, strong_x, _ = cases[60.0]
    early = strong_t <= 0.5
    early_error = np.max(np.abs(strong_x[early, 0] - strong_x[early, 1]), axis=1)
    theoretical = np.max(np.abs(INITIAL[0] - INITIAL[1])) * np.exp(
        -(120 - constants['alpha_c_infinity']) * strong_t[early])
    validations = dict(
        initial_states_in_ellipsoid=bool(np.all(H(INITIAL, p) < constants['C_epsilon'])),
        all_sampled_states_in_ellipsoid=bool(all(
            row['max_H'] <= constants['C_epsilon'] * (1 + 1e-9) for row in summaries)),
        strong_pair_bound_max_positive_residual=float(max(0, np.max(early_error - theoretical))),
        strong_synchronization_observed=bool(summaries[-1]['tail_rms_error'] < 1e-7),
        below_sufficient_bounds_synchronization_observed=bool(summaries[1]['tail_rms_error'] < 1e-5),
        weak_case_tail_separation_observed=bool(summaries[0]['tail_rms_error'] > 1),
        scalar_linear_max_scaled_error=linear_error,
        refinement=refinement)
    results = dict(bounds=constants, cases=summaries,
                   isolated_lorenz_finite_time_largest_exponent=largest,
                   estimated_pair_exponent_crossing_alpha=largest / 2,
                   exponent_shift_estimates={str(a): largest - 2 * a for a in COUPLINGS},
                   validation=validations,
                   interpretation='Finite-time observations and exponent estimates are not proofs of uniform contraction.')
    (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)
    necessary = [validations['initial_states_in_ellipsoid'],
                 validations['all_sampled_states_in_ellipsoid'],
                 validations['strong_synchronization_observed'],
                 validations['below_sufficient_bounds_synchronization_observed'],
                 validations['weak_case_tail_separation_observed'],
                 linear_error < 1e-7,
                 validations['strong_pair_bound_max_positive_residual'] < 1e-7,
                 all(v['max_state_difference'] < 1e-6 for v in refinement)]
    if not all(necessary):
        raise RuntimeError('A numerical validation failed; inspect summary.json')
    if args.update_notes:
        pictures = Path(__file__).resolve().parent.parent / 'pictures' / 'chapter5'
        pictures.mkdir(parents=True, exist_ok=True)
        for name in ['chapter5_attractor.png', 'chapter5_time_series.png']:
            shutil.copyfile(output / name, pictures / name)
    print('All numerical validations passed. Results:', output)


if __name__ == '__main__':
    main()
