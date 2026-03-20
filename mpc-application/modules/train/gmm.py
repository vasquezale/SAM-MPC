# [MODULO: modules/train/gmm.py | v1.0]
"""Diagonal-covariance Gaussian Mixture Model.

Convention: Sigma_k = L_k @ L_k^T  (covariance, NOT precision).
For the diagonal case L_k = diag(l_k1, ..., l_kD) so
Sigma_k = diag(l_k1^2, ..., l_kD^2).

Internal storage keeps l_diag as (K, D).  Serialisation
inflates it to (K, D, D) diagonal matrices to satisfy the
(K, D, D) contract in shared/contracts.py.

Parametrisations:
  w_k = softmax(alpha)_k   ->  w_k >= 0 and sum = 1
  sigma^2_kd = l_kd^2      ->  variance > 0 guaranteed
  mu_k unconstrained

All pixel-level operations are fully vectorised — zero
``for`` loops over data points.
"""

from typing import Dict, List

import numpy as np

from modules.train.gradient import compute_gradient


# ----------------------------------------------------------------
# Public model class
# ----------------------------------------------------------------

class GMMModel:
    """Diagonal-covariance GMM with softmax weights.

    Attributes:
        k: Number of Gaussian components.
        dim: Feature dimensionality.
        mu: Means array of shape (K, D).
        l_diag: Diagonal Cholesky factors, shape (K, D).
        alpha: Softmax logits, shape (K,).
    """

    def __init__(
        self,
        k: int = 4,
        dim: int = 3,
    ) -> None:
        self.k = k
        self.dim = dim
        self.mu = np.zeros((k, dim), dtype=np.float64)
        self.l_diag = np.ones(
            (k, dim), dtype=np.float64
        )
        self.alpha = np.zeros(k, dtype=np.float64)

    # ---- training -------------------------------------------------

    def fit(
        self,
        data: np.ndarray,
        lambda_reg: float = 0.01,
        lr: float = 0.001,
        n_iter: int = 100,
        seed: int = 42,
        use_autograd: bool = True,
        delta_min: float = 0.1,
    ) -> List[float]:
        """Train the GMM via gradient descent.

        Args:
            data: Training data, shape (N, D).
            lambda_reg: Repulsion regularisation weight.
            lr: Learning rate.
            n_iter: Number of gradient descent iterations.
            seed: Random seed for initialisation.
            use_autograd: If True, use autograd placeholder;
                if False, use the analytical gradient.
            delta_min: Minimum pairwise mean separation
                for NFR-3 monitoring.

        Returns:
            history: List of cost J values per iteration.
        """
        self._init_params(data, seed)
        history: List[float] = []
        violations = 0

        for _ in range(n_iter):
            cost, g_mu, g_l, g_alpha = compute_gradient(
                data, self.mu, self.l_diag, self.alpha,
                lambda_reg, use_autograd=use_autograd,
            )
            history.append(float(cost))

            self.mu -= lr * g_mu
            self.l_diag -= lr * g_l
            self.alpha -= lr * g_alpha

            # Clamp l_diag to stay positive
            self.l_diag = np.maximum(
                self.l_diag, 1e-6
            )

            # NFR-3: monitor minimum pairwise mean separation
            if delta_min > 0 and self.k > 1:
                diffs = (
                    self.mu[:, np.newaxis, :]
                    - self.mu[np.newaxis, :, :]
                )  # (K, K, D)
                dist_sq = np.sum(diffs ** 2, axis=2)
                np.fill_diagonal(dist_sq, np.inf)
                min_sep = float(np.sqrt(np.min(dist_sq)))
                if min_sep < delta_min:
                    violations += 1

        if violations:
            print(
                f"  [NFR-3] Warning: separacion minima < "
                f"delta_min={delta_min:.4f} en "
                f"{violations}/{n_iter} iteraciones."
            )

        return history

    def _init_params(
        self,
        data: np.ndarray,
        seed: int,
    ) -> None:
        """Initialise parameters from data.

        Uses K random data points as initial means with
        added jitter to ensure separation.  Cholesky diag
        set to data standard deviation, weights uniform.
        """
        rng = np.random.default_rng(seed)
        n_samples = data.shape[0]

        idx = rng.choice(
            n_samples, self.k, replace=False
        )
        self.mu = data[idx].copy()
        # Add jitter for separation
        self.mu += rng.normal(
            0, 0.05, size=self.mu.shape
        )

        std = np.std(data, axis=0)
        std = np.maximum(std, 1e-3)
        self.l_diag = np.tile(
            std, (self.k, 1)
        )

        self.alpha = np.zeros(
            self.k, dtype=np.float64
        )

    # ---- evaluation -----------------------------------------------

    def log_likelihood(
        self, data: np.ndarray
    ) -> np.ndarray:
        """Evaluate log p(x | model) per data point.

        Fully vectorised computation using logsumexp
        for numerical stability.

        Args:
            data: Array of shape (N, D).

        Returns:
            Array of shape (N,) with log-likelihood.
        """
        log_mix = _log_mixture_components(
            data, self.mu, self.l_diag, self.alpha,
        )
        return _logsumexp(log_mix, axis=1)

    # ---- serialisation -------------------------------------------

    def to_dict(self) -> Dict[str, np.ndarray]:
        """Serialise parameters for model.npz contract.

        Inflates l_diag (K, D) to L (K, D, D) diagonal.
        """
        k, dim = self.k, self.dim
        l_full = np.zeros(
            (k, dim, dim), dtype=np.float64
        )
        for i in range(k):
            np.fill_diagonal(l_full[i], self.l_diag[i])
        return {
            "alpha": self.alpha.copy(),
            "mu": self.mu.copy(),
            "L": l_full,
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, np.ndarray],
    ) -> "GMMModel":
        """Reconstruct from serialised dictionary.

        Extracts diagonal of L (K, D, D) into l_diag.
        """
        alpha = data["alpha"]
        mu_arr = data["mu"]
        l_full = data["L"]
        k, dim = mu_arr.shape

        model = cls(k=k, dim=dim)
        model.alpha = alpha.astype(np.float64)
        model.mu = mu_arr.astype(np.float64)
        model.l_diag = np.array([
            np.diag(l_full[i]) for i in range(k)
        ], dtype=np.float64)
        return model


# ----------------------------------------------------------------
# Vectorised helper functions
# ----------------------------------------------------------------

def softmax(logits: np.ndarray) -> np.ndarray:
    """Stable softmax over a 1-D array.

    Args:
        logits: 1-D array of raw scores.

    Returns:
        Probability vector summing to 1.
    """
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / exp_vals.sum()


def _log_mixture_components(
    data: np.ndarray,
    mu: np.ndarray,
    l_diag: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Compute log(w_k * N(v_i; mu_k, Sigma_k)).

    For diagonal covariance the quadratic form decomposes
    into three matmul operations, avoiding the creation of
    the full (N, K, D) intermediate array::

        quad_ik = v^2 @ (1/var)^T - 2 v @ (mu/var)^T
                  + sum_d(mu^2/var)

    This is critical for real-time inference where
    N = 307,200 (640x480).

    Args:
        data: (N, D) data matrix.
        mu: (K, D) means.
        l_diag: (K, D) diagonal Cholesky factors.
        alpha: (K,) softmax logits.

    Returns:
        (N, K) matrix of log weighted densities.
    """
    weights = softmax(alpha)
    dim = data.shape[1]
    var = l_diag ** 2  # (K, D)
    inv_var = 1.0 / np.maximum(var, 1e-24)

    # Decomposed quadratic form — no (N,K,D) arrays
    # q = sum_d (v_d - mu_d)^2 / var_d
    #   = v^2 @ inv_var^T - 2*v @ (mu*inv_var)^T
    #     + mu^2 @ inv_var (broadcast)
    term1 = data ** 2 @ inv_var.T  # (N, K)
    term2 = data @ (mu * inv_var).T  # (N, K)
    term3 = np.sum(mu ** 2 * inv_var, axis=1)  # (K,)
    quad = term1 - 2.0 * term2 + term3  # (N, K)

    # Log determinant: log|Sigma| = 2 sum_d log|l_d|
    log_det = 2.0 * np.sum(
        np.log(np.maximum(np.abs(l_diag), 1e-12)),
        axis=1,
    )  # (K,)

    const = -0.5 * dim * np.log(2.0 * np.pi)
    log_n = (
        const
        - 0.5 * log_det[np.newaxis, :]
        - 0.5 * quad
    )  # (N, K)

    log_w = np.log(
        np.maximum(weights, 1e-12)
    )  # (K,)

    return log_w[np.newaxis, :] + log_n  # (N, K)


def _logsumexp(
    arr: np.ndarray,
    axis: int = 1,
) -> np.ndarray:
    """Numerically stable log-sum-exp.

    Args:
        arr: Input array.
        axis: Axis along which to reduce.

    Returns:
        Reduced array.
    """
    max_val = np.max(arr, axis=axis, keepdims=True)
    return (
        np.log(
            np.sum(np.exp(arr - max_val), axis=axis)
        )
        + max_val.squeeze(axis)
    )


def compute_responsibilities(
    data: np.ndarray,
    mu: np.ndarray,
    l_diag: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Compute posterior responsibilities gamma_ik.

    gamma_ik = w_k N(v_i; mu_k, Sigma_k) /
               sum_j w_j N(v_i; mu_j, Sigma_j)

    Args:
        data: (N, D) data matrix.
        mu: (K, D) means.
        l_diag: (K, D) diagonal Cholesky factors.
        alpha: (K,) softmax logits.

    Returns:
        (N, K) responsibility matrix (rows sum to 1).
    """
    log_mix = _log_mixture_components(
        data, mu, l_diag, alpha,
    )
    # Stable softmax over K dimension
    max_val = np.max(log_mix, axis=1, keepdims=True)
    exp_vals = np.exp(log_mix - max_val)
    return exp_vals / exp_vals.sum(axis=1, keepdims=True)


def compute_cost(
    data: np.ndarray,
    mu: np.ndarray,
    l_diag: np.ndarray,
    alpha: np.ndarray,
    lambda_reg: float,
) -> float:
    """Compute total cost J = NLL + regularisation.

    Args:
        data: (N, D) data matrix.
        mu: (K, D) means.
        l_diag: (K, D) diagonal Cholesky factors.
        alpha: (K,) softmax logits.
        lambda_reg: Repulsion weight.

    Returns:
        Scalar cost value.
    """
    log_mix = _log_mixture_components(
        data, mu, l_diag, alpha,
    )
    m_samples = data.shape[0]
    nll = -np.sum(_logsumexp(log_mix, axis=1)) / m_samples
    reg = _repulsion_term(mu, lambda_reg)
    return float(nll + reg)


def _repulsion_term(
    mu: np.ndarray,
    lambda_reg: float,
) -> float:
    """Compute mean-separation regularisation.

    Reg = lambda * sum_{j<k} 1 / ||mu_j - mu_k||^2

    Adds a small epsilon to prevent division by zero.

    Args:
        mu: (K, D) means.
        lambda_reg: Regularisation weight.

    Returns:
        Scalar regularisation value.
    """
    k_comp = mu.shape[0]
    reg = 0.0
    eps = 1e-8
    for j in range(k_comp):
        for k_idx in range(j + 1, k_comp):
            dist_sq = np.sum(
                (mu[j] - mu[k_idx]) ** 2
            )
            reg += 1.0 / (dist_sq + eps)
    return lambda_reg * reg
