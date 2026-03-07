import numpy as np

def build_projection_matrix() -> np.ndarray:
    """Build orthonormal projection matrix A ∈ R^{3×5} via SVD."""
    null_vectors = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0],  # vb: illumination direction
            [0.0, 0.0, 0.0, 0.0, 1.0],  # vy: vertical translation direction
        ],
        dtype=np.float64,
    )
    _, _, v_t = np.linalg.svd(null_vectors, full_matrices=True)
    return v_t[2:]
