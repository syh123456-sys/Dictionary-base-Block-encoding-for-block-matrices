"""Regression checks for the model stencil, routing and mixed complex phases."""

import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from models import build_tidal, build_wave, schrodingerize
from protocols import Block, Key, build_encoding, inplace_oracle
from verification import projection_indices


class ChapterFiveTests(unittest.TestCase):
    def test_wave_boundary_and_fourier_scaling(self):
        model = build_wave(4, 8, length_x=2, c=3, length=2)
        expected = np.array([
            [-1, 1, 0, 0],
            [1, -2, 1, 0],
            [0, 1, -2, 1],
            [0, 0, 1, -1],
        ]) * 9 / (2 / 3)**2
        np.testing.assert_allclose(model.generator[4:, :4], expected)
        np.testing.assert_array_equal(model.modes, np.arange(-4, 4) / 2)
        np.testing.assert_allclose(model.h1 + 1j * model.h2, model.generator)

    def test_skew_hermitian_generator_keeps_evolution_sign(self):
        generator = np.array([[1j, 1 + 2j], [-1 + 2j, -3j]])
        model = schrodingerize(generator, 4, 1)
        np.testing.assert_array_equal(model.h1, np.zeros_like(generator))
        np.testing.assert_allclose(-1j * model.matrix, np.kron(generator, np.eye(4)))

    def test_tidal_continuity_against_scalar_stencil(self):
        radius, gravity, depth = 6.371e6, 9.81, 1000.0
        n_theta, n_lambda = 4, 16
        h_theta = np.pi / n_theta
        h_lambda = 2 * np.pi / n_lambda
        theta = -np.pi / 2 + (np.arange(n_theta) + 0.5) * h_theta
        u = np.array([1 + 1j, 2, -3, 1])
        velocity = np.array([0.5, 1j, 0.2, 2])
        v_cos = np.cos(theta) * velocity
        derivative = np.array([
            (v_cos[1] - v_cos[0]) / h_theta,
            (v_cos[2] - v_cos[0]) / (2 * h_theta),
            (v_cos[3] - v_cos[1]) / (2 * h_theta),
            (v_cos[3] - v_cos[2]) / h_theta,
        ])
        expected = -gravity * depth * (
            1j * np.sin(h_lambda) / h_lambda * u + derivative
        ) / (radius * np.cos(theta))
        state = np.concatenate((u, velocity, np.zeros(8)))
        model = build_tidal(n_theta, n_lambda, 4)
        actual = model.generator @ state
        np.testing.assert_allclose(actual[8:12], expected, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(actual[12:], 0)

    def test_inplace_oracle_open_path_and_invalid_labels(self):
        mapping = {0: 2, 2: 3}
        key = Key(tuple(Block(row, col, np.ones(1), 1.0) for col, row in mapping.items()))
        circuit = QuantumCircuit(4)
        inplace_oracle(circuit, [key], [0], [2, 3], 1)
        unitary = Operator(circuit).data
        np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(16), atol=1e-14)
        for label in (0, 1):
            for j in range(4):
                valid = label == 0 and j in mapping
                i = mapping[j] if valid else j
                expected = np.eye(16)[:, label | ((not valid) << 1) | (i << 2)]
                np.testing.assert_allclose(unitary[:, label | (j << 2)], expected, atol=1e-14)

    def test_complex_phase_and_full_postselection(self):
        model = schrodingerize(np.array([[0, 2 + 1j], [-1j, 0]]), 4, 1)
        for protocol in ("norm", "block"):
            with self.subTest(protocol=protocol):
                encoding = build_encoding(model, protocol)
                indices = projection_indices(encoding, include_modes=True)
                actual = Operator(encoding.circuit()).data[np.ix_(indices, indices)]
                np.testing.assert_allclose(actual, model.matrix / encoding.alpha, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
