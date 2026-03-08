# [MODULO: projection.py | FUNCIÓN: build_projection_matrix | v1.0]

"""Projection matrix A ∈ R^{3×5} satisfying NFR-1 and NFR-2."""

import numpy as np


def build_projection_matrix() -> np.ndarray:
    """Build orthonormal projection matrix A ∈ R^{3×5} via SVD.

    Constructs A such that:
        - A @ vb = 0  (NFR-1: illumination invariance, vb=[1,1,1,0,0]^T)
        - A @ vy = 0  (NFR-2: vertical translation invariance, vy=[0,0,0,0,1]^T)
        - A @ A^T = I_3  (orthonormal rows)

    The null vectors vb and vy span a 2D subspace of R^5. The rows
    of A are taken from the orthogonal complement of that subspace,
    obtained via SVD of the matrix whose rows are vb^T and vy^T.

    Returns:
        np.ndarray: Matrix A of shape (3, 5) with float64 dtype.
    """
    null_vectors = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0],  # vb: illumination direction
            [0.0, 0.0, 0.0, 0.0, 1.0],  # vy: vertical translation direction
        ],
        dtype=np.float64,
    )
    _, _, v_t = np.linalg.svd(null_vectors, full_matrices=True)
    # Rows 2..4 of V^T are orthogonal to the row space of null_vectors
    return v_t[2:]
