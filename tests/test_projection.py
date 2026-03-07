# [MODULO: test_projection.py | FUNCIÓN: suite | v1.0]
"""Pytest suite for shared/projection.py — NFR-1, NFR-2, orthonormality."""

# Pruebas unitarias para shared/projection.py
#  Verificando que la matriz de proyección A construida por build_projection_matrix 
#  cumple los requisitos antes de ser usada en train.py

import numpy as np
import pytest

from shared.projection import build_projection_matrix

TOL = 1e-10

VB = np.array([1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
VY = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)


@pytest.fixture(scope="module")
def projection_matrix() -> np.ndarray:
    """Shared A matrix for all tests."""
    return build_projection_matrix()


def test_nfr1_invarianza_iluminacion(projection_matrix: np.ndarray) -> None:
    """NFR-1: A @ vb must be the zero vector (illumination invariance)."""
    result = projection_matrix @ VB
    assert np.linalg.norm(result) < TOL, (
        f"‖A·vb‖ = {np.linalg.norm(result):.2e} exceeds tolerance {TOL}"
    )


def test_nfr2_invarianza_traslacion(projection_matrix: np.ndarray) -> None:
    """NFR-2: A @ vy must be the zero vector (vertical translation invariance)."""
    result = projection_matrix @ VY
    assert np.linalg.norm(result) < TOL, (
        f"‖A·vy‖ = {np.linalg.norm(result):.2e} exceeds tolerance {TOL}"
    )


def test_filas_ortonormales(projection_matrix: np.ndarray) -> None:
    """Rows of A must be orthonormal: A @ A^T = I_3."""
    identity_approx = projection_matrix @ projection_matrix.T
    error = np.linalg.norm(identity_approx - np.eye(3))
    assert error < TOL, (
        f"‖A·Aᵀ − I‖ = {error:.2e} exceeds tolerance {TOL}"
    )


def test_shape_correcta(projection_matrix: np.ndarray) -> None:
    """A must have shape (3, 5)."""
    assert projection_matrix.shape == (3, 5), (
        f"Expected shape (3, 5), got {projection_matrix.shape}"
    )


def test_proyeccion_reduce_dimension(projection_matrix: np.ndarray) -> None:
    """Applying A to z ∈ R^5 must yield w ∈ R^3."""
    rng = np.random.default_rng(42)
    z = rng.standard_normal(5).astype(np.float64)
    w = projection_matrix @ z
    assert w.shape == (3,), (
        f"Expected projected shape (3,), got {w.shape}"
    )