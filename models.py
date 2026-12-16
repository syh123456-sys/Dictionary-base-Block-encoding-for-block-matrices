"""Section V discretizations and the Appendix B Hamiltonian."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hamiltonian:
    """Discretized generator, its Hermitian split, and Fourier modes."""

    generator: np.ndarray
    h1: np.ndarray
    h2: np.ndarray
    modes: np.ndarray
    physical_blocks: int

    @property
    def matrix(self) -> np.ndarray:
        """Assemble H = H1 ⊗ D_mu - H2 ⊗ I."""
        return (
            np.kron(self.h1, np.diag(self.modes))
            - np.kron(self.h2, np.eye(len(self.modes)))
        )


def _pad_square(matrix: np.ndarray) -> np.ndarray:
    """Zero-pad a square matrix to the next power-of-two dimension."""
    size = 1 << (matrix.shape[0] - 1).bit_length()
    padded = np.zeros((size, size), dtype=complex)
    padded[:matrix.shape[0], :matrix.shape[1]] = matrix
    return padded


def schrodingerize(generator: np.ndarray, n_xi: int, length: float) -> Hamiltonian:
    """Split A = H1 + iH2 and construct H = H1 ⊗ D_mu - H2 ⊗ I."""
    if n_xi < 2 or n_xi & (n_xi - 1):
        raise ValueError("n_xi must be a power of two and at least 2")
    if not np.isfinite(length) or length <= 0:
        raise ValueError("The Fourier interval parameter L must be finite and positive")

    physical = generator.shape[0]
    padded = _pad_square(generator)
    adjoint = padded.conj().T
    modes = (np.arange(n_xi) - n_xi / 2) / length
    return Hamiltonian(
        generator=padded,
        h1=(padded + adjoint) / 2,
        h2=(padded - adjoint) / (2j),
        modes=modes,
        physical_blocks=physical,
    )


def _wave_laplacian(n_x: int) -> np.ndarray:
    """Return the finite-difference Laplacian with one-sided boundary rows."""
    laplacian = -2.0 * np.eye(n_x)
    laplacian += np.eye(n_x, k=1) + np.eye(n_x, k=-1)
    laplacian[0, 0] = -1.0
    laplacian[-1, -1] = -1.0
    return laplacian


def build_wave(
    n_x: int,
    n_xi: int,
    length_x: float = 1.0,
    c: float = 1.0,
    length: float = 1.0,
) -> Hamiltonian:
    """Build the acoustic-wave discretization used in the numerical tests."""
    if n_x < 2 or not np.isfinite(length_x) or length_x <= 0:
        raise ValueError("Use n_x >= 2 and a finite positive spatial length")

    h_x = length_x / (n_x - 1)
    laplacian = _wave_laplacian(n_x)
    zero = np.zeros_like(laplacian)
    generator = np.block(
        [
            [zero, np.eye(n_x)],
            [c**2 * laplacian / h_x**2, zero],
        ]
    )
    return schrodingerize(generator, n_xi, length)


def _tidal_generator(
    n_theta: int,
    n_lambda: int,
    *,
    radius: float,
    omega: float,
    gravity: float,
    depth: float,
    zonal_mode: int,
    reference_divergence: bool,
) -> np.ndarray:
    """Build the single-zonal-mode tidal operator A_N."""
    h_theta = np.pi / n_theta
    h_lambda = 2 * np.pi / n_lambda
    theta = (np.arange(n_theta) + 0.5 - n_theta / 2) * h_theta

    if (2 * zonal_mode) % n_lambda == 0:
        kappa = 0.0
    else:
        kappa = np.sin(zonal_mode * h_lambda) / h_lambda

    d_theta = (
        np.eye(n_theta, k=1) - np.eye(n_theta, k=-1)
    ) / (2 * h_theta)
    d_theta[0, :2] = np.array([-1.0, 1.0]) / h_theta
    d_theta[-1, -2:] = np.array([-1.0, 1.0]) / h_theta

    cosine = np.cos(theta)
    coriolis = np.diag(2 * omega * np.sin(theta))
    longitude = np.diag(1j * kappa / cosine)
    divergence = d_theta * cosine[None, :]
    if not reference_divergence:
        divergence = divergence / cosine[:, None]

    zero = np.zeros_like(d_theta)
    return np.block(
        [
            [zero, coriolis, -longitude / radius],
            [-coriolis, zero, -d_theta / radius],
            [
                -gravity * depth * longitude / radius,
                -gravity * depth * divergence / radius,
                zero,
            ],
        ]
    )


def build_tidal(
    n_theta: int,
    n_lambda: int,
    n_xi: int,
    *,
    radius: float = 6.371e6,
    omega: float = 7.292e-5,
    gravity: float = 9.81,
    depth: float = 1000.0,
    zonal_mode: int = 1,
    length: float = 1.0,
    reference_divergence: bool = False,
) -> Hamiltonian:
    """Build the single-zonal-mode tidal discretization from Section V."""
    if n_theta < 2 or n_lambda < 3 or not 0 <= zonal_mode < n_lambda:
        raise ValueError("Use n_theta >= 2, n_lambda >= 3 and 0 <= k < n_lambda")

    generator = _tidal_generator(
        n_theta,
        n_lambda,
        radius=radius,
        omega=omega,
        gravity=gravity,
        depth=depth,
        zonal_mode=zonal_mode,
        reference_divergence=reference_divergence,
    )
    return schrodingerize(generator, n_xi, length)
