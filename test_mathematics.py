#!/usr/bin/env python3
"""Independent numerical checks of the repaired identities and counterexamples.

These regression checks catch sign, normalization, and implication mistakes.
They complement the written proofs; they are not proofs of general theorems.
"""
import itertools
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from reproduce_chapter5 import (Parameters, Solver, INITIAL, bounds, H, jacobian,
                                lorenz, network_rhs, simulate_pair)


def laplacian(adjacency):
    return np.diag(adjacency.sum(axis=1)) - adjacency


def edge_matrix(n, edges):
    a = np.zeros((n, n))
    for i, j in edges:
        a[i, j] += 1
        a[j, i] += 1
    return a


class RepairedMathematics(unittest.TestCase):
    def test_jacobian_by_central_differences(self):
        state = np.array([3.1, -8.2, 19.3])
        h = 1e-5
        numeric = np.column_stack([(lorenz(state + h * e) - lorenz(state - h * e)) / (2 * h)
                                   for e in np.eye(3)])
        assert_allclose(jacobian(state), numeric, rtol=2e-9, atol=2e-8)

    def test_lorenz_energy_derivative(self):
        p = Parameters()
        rng = np.random.default_rng(2026)
        for x, y, z in rng.normal(size=(30, 3)) * 40:
            gradient = np.array([2 * p.r * x, 2 * p.sigma * y, 2 * p.sigma * (z - 2 * p.r)])
            direct = gradient @ lorenz(np.array([x, y, z]), p)
            formula = -2 * p.sigma * (p.r * x*x + y*y + p.b * (z - p.r)**2 - p.b * p.r**2)
            assert_allclose(direct, formula, rtol=2e-13, atol=1e-7)

    def test_correct_ellipsoid_maximum_and_origin_counterexample(self):
        p = Parameters()
        w = -p.r / (p.b - 1)
        maximizing_state = np.array([0., np.sqrt(p.b * (p.r**2 - w**2)), w + p.r])
        assert_allclose(H(maximizing_state), bounds()['C_star'])
        old_constant = p.b**2 * p.r**2 / (p.b - 1)
        self.assertGreater(float(H(np.zeros(3))), old_constant)
        self.assertLess(float(H(np.zeros(3))), bounds()['C_star'])
        assert_allclose(lorenz(np.zeros(3)), np.zeros(3))

    def test_row_bound_is_attained_on_ellipsoid(self):
        p = Parameters()
        c = bounds()['C_epsilon']
        root = np.sqrt(1 / p.r + 1 / p.sigma)
        # Maximize x + (z-2r) on the centered ellipsoid.
        state = np.array([np.sqrt(c) / (p.r * root), 0.,
                          2 * p.r + np.sqrt(c) / (p.sigma * root)])
        self.assertAlmostEqual(float(H(state)), c, places=7)
        j = jacobian(state)
        row2 = j[1, 1] + abs(j[1, 0]) + abs(j[1, 2])
        self.assertAlmostEqual(row2, bounds()['alpha_c_infinity'], places=10)

    def test_network_quadratic_energy_and_maximum_node(self):
        p = Parameters()
        rng = np.random.default_rng(9)
        adjacency = edge_matrix(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
        L = laplacian(adjacency)
        Q = np.diag([p.r, p.sigma, p.sigma])
        center = np.array([0., 0., 2 * p.r])
        states = rng.normal(size=(4, 3)) * 20
        shifted = states - center
        alpha = 3.2
        gradient = shifted @ Q
        derivative = np.sum(gradient * network_rhs(0, states.ravel(), L, alpha).reshape(4, 3))
        isolated = np.sum(gradient * lorenz(states))
        penalty = states.ravel() @ np.kron(L, Q) @ states.ravel()
        assert_allclose(derivative, isolated - alpha * penalty, rtol=1e-12)
        v = np.sum(shifted * gradient, axis=1) / 2
        i = int(np.argmax(v))
        coupling = np.sum(adjacency[i, :, None] * (states - states[i]), axis=0)
        self.assertLessEqual(float(gradient[i] @ coupling), 1e-10)

    def test_negative_one_node_energy_does_not_force_negative_sum(self):
        # f(x)=x(1-x^2), V=x^2/2, Omega={|x|<=1}.
        # One node is outside, but W' is positive for this uncoupled state.
        x = np.array([1.01, 1 / np.sqrt(2)])
        derivatives = x*x * (1 - x*x)
        self.assertLess(derivatives[0], 0)
        self.assertGreater(float(derivatives.sum()), 0)

    def test_exact_two_node_difference_and_full_sync_invariance(self):
        p = Parameters()
        alpha = 1.3
        rhs = network_rhs(0, INITIAL.ravel(), np.array([[1., -1.], [-1., 1.]]), alpha).reshape(2, 3)
        exact = lorenz(INITIAL[0]) - lorenz(INITIAL[1]) - 2 * alpha * (INITIAL[0] - INITIAL[1])
        assert_allclose(rhs[0] - rhs[1], exact)
        synchronous = np.tile(np.array([2., 3., 22.]), (4, 1))
        L = laplacian(edge_matrix(4, [(0, 1), (1, 2), (2, 3)]))
        assert_allclose(network_rhs(0, synchronous.ravel(), L, 60).reshape(4, 3), lorenz(synchronous))

    def test_three_node_cluster_factor(self):
        L = laplacian(edge_matrix(3, [(0, 1), (1, 2)]))
        P = np.eye(3)[[2, 1, 0]]
        S = np.eye(3) - P
        v = np.array([1., 0., -1.])
        assert_allclose(S @ S, 2 * S)
        assert_allclose(L @ v, v)
        assert_allclose(L @ S @ v, 2 * v)
        # This alpha would be falsely certified if LS were used.
        a, alpha = 1., 0.75
        self.assertGreater(a - alpha, 0)
        self.assertLess(a - 2 * alpha, 0)

    def test_four_node_cluster_factor_and_stricter_cluster_example(self):
        L = laplacian(edge_matrix(4, [(0, 1), (0, 2), (1, 3), (2, 3)]))
        v = np.array([1., 0., 0., -1.])
        assert_allclose(L @ v, 2 * v)
        assert_allclose(np.linalg.eigvalsh(L), [0, 2, 2, 4], atol=1e-13)
        paw = laplacian(edge_matrix(4, [(0, 1), (0, 2), (1, 2), (2, 3)]))
        assert_allclose(np.linalg.eigvalsh(paw), [0, 1, 3, 4], atol=1e-13)
        assert_allclose(paw @ np.array([1., -1., 0., 0.]), [3., -3., 0., 0.])

    def test_general_permutation_projector(self):
        P = np.eye(3)[[1, 2, 0]]
        R = (np.eye(3) + P + P @ P) / 3
        assert_allclose(R @ R, R)
        assert_allclose(R.T, R)
        assert_allclose(P @ R, R)
        self.assertFalse(np.allclose((np.eye(3) - P) @ (np.eye(3) - P), np.eye(3) - P))
        self.assertTrue(np.any(np.abs(np.linalg.eigvals(P).imag) > 0.1))

    def test_fiedler_strictness_counterexample(self):
        A = edge_matrix(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
        delta = edge_matrix(4, [(0, 2)])
        L, D = laplacian(A), laplacian(delta)
        v = np.array([1., 0., -1., 0.])
        w = np.array([0., 1., 0., -1.])
        self.assertGreater(float(v @ D @ v), 0)
        assert_allclose(D @ w, 0)
        assert_allclose(np.linalg.eigvalsh(L), [0, 2, 2, 4], atol=1e-13)
        assert_allclose(np.linalg.eigvalsh(L + D), [0, 2, 4, 4], atol=1e-13)

    def test_hypernetwork_exact_reduction_and_gaps(self):
        rng = np.random.default_rng(3)
        states = rng.normal(size=(4, 3))
        for triples, expected_gap in [([(0, 1, 2), (1, 2, 3)], 4),
                                      ([(0, 1, 2), (0, 1, 3), (1, 2, 3)], 10)]:
            tensor = np.zeros((4, 4, 4))
            for triad in triples:
                for order in itertools.permutations(triad):
                    tensor[order] = 1
            b1, b2 = tensor.sum(axis=2), tensor.sum(axis=1)
            L = laplacian(b1) + laplacian(b2)
            direct = np.zeros_like(states)
            for i, j, k in itertools.product(range(4), repeat=3):
                direct[i] += tensor[i, j, k] * (states[j] - 2 * states[i] + states[k])
            assert_allclose(direct, -L @ states, atol=1e-13)
            self.assertAlmostEqual(np.linalg.eigvalsh(L)[1], expected_gap, places=10)
        tensor = np.zeros((4, 4, 4))
        for order in [(0, 1, 2), (1, 0, 3), (2, 3, 0), (3, 2, 1)]:
            tensor[order] = 1
        L = laplacian(tensor.sum(axis=2) + tensor.sum(axis=1))
        assert_allclose(np.linalg.eigvalsh(L), [0, 2, 2, 4], atol=1e-13)

    def test_discrete_multiplier_equality_is_neutral(self):
        a, eigenvalue, alpha = 2., 3., 1.
        self.assertEqual(abs(a - alpha * eigenvalue), 1.)
        self.assertGreater(abs(a - (alpha + 0.01) * eigenvalue), 1.)

    def test_early_solver_refinement(self):
        _, coarse, _, _ = simulate_pair(60., t_end=0.5)
        _, fine, _, _ = simulate_pair(60., t_end=0.5,
                                     solver=Solver(rtol=1e-12, atol=1e-14, max_step=.01))
        self.assertLess(float(np.max(np.abs(coarse - fine))), 1e-6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
