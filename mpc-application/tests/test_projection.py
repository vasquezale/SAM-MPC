import numpy as np
import pytest
from modules.capture.projection import build_projection_matrix

VB = np.array([1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
VY = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
TOL = 1e-10

@pytest.fixture
def projection_matrix():
    return build_projection_matrix()

def test_shape(projection_matrix):
    assert projection_matrix.shape == (3, 5)

def test_nfr1(projection_matrix):
    result = projection_matrix @ VB
    assert np.linalg.norm(result) < TOL

def test_nfr2(projection_matrix):
    result = projection_matrix @ VY
    assert np.linalg.norm(result) < TOL

def test_orthonormality(projection_matrix):
    identity_approx = projection_matrix @ projection_matrix.T
    assert np.linalg.norm(identity_approx - np.eye(3)) < TOL
