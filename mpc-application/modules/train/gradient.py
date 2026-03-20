# [MODULO: modules/train/gradient.py | v1.0]
"""Gradient computation for diagonal-covariance GMM.

Provides both the analytical gradient (CON-2 compliant) and
an autograd-based verification path.  The analytical gradient
is derived from:

  J(theta) = -sum_i ln(sum_k w_k N(v_i; mu_k, Sigma_k))
             + lambda * sum_{j<k} ||mu_j - mu_k||^{-2}

with Sigma_k = diag(l_k1^2, ..., l_kD^2)  (diagonal covariance)
and  w_k = softmax(alpha)_k.

All operations are fully vectorised.
"""

from typing import Tuple

import numpy as np


def compute_gradient(
    data: np.ndarray,
    mu: np.ndarray,
    l_diag: np.ndarray,
    alpha: np.ndarray,
    lambda_reg: float,
    use_autograd: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute cost and gradients of J w.r.t. parameters.

    Args:
        data: Training data, shape (N, D).
        mu: Means, shape (K, D).
        l_diag: Diagonal Cholesky factors, shape (K, D).
        alpha: Softmax logits, shape (K,).
        lambda_reg: Regularisation weight.
        use_autograd: If True, use PyTorch autograd
            (for verification only).  Default False
            uses the analytical gradient (CON-2).

    Returns:
        cost: Scalar value of J(theta).
        grad_mu: Gradient w.r.t. mu, shape (K, D).
        grad_l: Gradient w.r.t. l_diag, shape (K, D).
        grad_alpha: Gradient w.r.t. alpha, shape (K,).
    """
    if use_autograd:
        return _gradient_autograd(
            data, mu, l_diag, alpha, lambda_reg,
        )
    return _gradient_analytical(
        data, mu, l_diag, alpha, lambda_reg,
    )


# ----------------------------------------------------------------
# Analytical gradient (CON-2 compliant)
# ----------------------------------------------------------------

def _gradient_analytical(
    data: np.ndarray,
    mu: np.ndarray,
    l_diag: np.ndarray,
    alpha: np.ndarray,
    lambda_reg: float,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical gradient derived from the Matrix Cookbook.

    Convention: Sigma_k = diag(l_kd^2), so l_diag stores
    the square roots of the diagonal variances.

    NLL is normalised by m (number of samples) so that
    the learning rate is independent of dataset size.

    Derivation summary (diagonal case):

    gamma_ik = w_k N_ik / sum_j w_j N_ij
    N_k = sum_i gamma_ik

    dJ/d mu_kd = -(1/m) sum_i gamma_ik (v_id - mu_kd)
                 / l_kd^2  +  dReg/d mu_kd

    dJ/d alpha_k = w_k - N_k / m

    dJ/d l_kd = (1/m)(N_k / l_kd - S_kd / l_kd^3)
       where S_kd = sum_i gamma_ik (v_id - mu_kd)^2
    """
    m_samples, dim = data.shape
    k_comp = mu.shape[0]

    # --- forward pass (vectorised) -----------------------
    weights = _softmax(alpha)
    var = l_diag ** 2  # (K, D)

    # diff[i, k, d] = v_id - mu_kd
    diff = (
        data[:, np.newaxis, :]
        - mu[np.newaxis, :, :]
    )  # (N, K, D)

    # Quadratic form: sum_d diff_d^2 / var_d
    quad = np.sum(
        diff ** 2 / var[np.newaxis, :, :], axis=2
    )  # (N, K)

    # log |Sigma_k| = 2 * sum_d log|l_kd|
    log_det = 2.0 * np.sum(
        np.log(np.maximum(np.abs(l_diag), 1e-12)),
        axis=1,
    )  # (K,)

    const = -0.5 * dim * np.log(2.0 * np.pi)
    log_n = (
        const - 0.5 * log_det[np.newaxis, :] - 0.5 * quad
    )  # (N, K)

    log_w = np.log(np.maximum(weights, 1e-12))
    log_wn = log_w[np.newaxis, :] + log_n  # (N, K)

    # Responsibilities via stable softmax
    gamma = _softmax_2d(log_wn)  # (N, K)
    n_k = gamma.sum(axis=0)  # (K,)

    # NLL cost (normalised by m for lr stability)
    nll = -np.sum(_logsumexp_1d(log_wn)) / m_samples
    reg_val = _repulsion_cost(mu, lambda_reg)
    cost = nll + reg_val

    # --- gradients ----------------------------------------

    # 1. grad_mu: -(1/m)(gamma^T V - N_k mu) / var + reg
    weighted_sum = np.einsum(
        "ik,id->kd", gamma, data
    )  # (K, D)
    grad_nll_mu = -(
        (weighted_sum - n_k[:, np.newaxis] * mu)
        / var
    ) / m_samples

    grad_reg_mu = _repulsion_grad_mu(mu, lambda_reg)
    grad_mu = grad_nll_mu + grad_reg_mu

    # 2. grad_alpha: w_k - N_k/m
    grad_alpha = weights - n_k / m_samples

    # 3. grad_l_diag (normalised by m)
    # S_kd = sum_i gamma_ik * (v_id - mu_kd)^2
    scatter = np.einsum(
        "ik,ikd->kd", gamma, diff ** 2
    )  # (K, D)
    l_safe = np.maximum(np.abs(l_diag), 1e-12)
    grad_l = (
        n_k[:, np.newaxis] / l_safe
        - scatter / (l_safe ** 3)
    ) / m_samples

    return cost, grad_mu, grad_l, grad_alpha


# ----------------------------------------------------------------
# Autograd gradient (verification only — not CON-2)
# ----------------------------------------------------------------

def _gradient_autograd(
    data: np.ndarray,
    mu: np.ndarray,
    l_diag: np.ndarray,
    alpha: np.ndarray,
    lambda_reg: float,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Gradient via PyTorch autograd for verification.

    This function is NOT used during training submission.
    It exists solely for gradient_check verification per
    the CON-2 allowance for auditing.

    Raises:
        ImportError: If torch is not available.
    """
    # pylint: disable=import-outside-toplevel
    import torch
    import torch.nn.functional as func

    v_t = torch.from_numpy(data).double()
    mu_t = torch.from_numpy(
        mu.copy()
    ).double().requires_grad_(True)
    l_t = torch.from_numpy(
        l_diag.copy()
    ).double().requires_grad_(True)
    a_t = torch.from_numpy(
        alpha.copy()
    ).double().requires_grad_(True)

    m_s, dim = v_t.shape
    k_comp = mu_t.shape[0]

    w_t = func.softmax(a_t, dim=0)
    var_t = l_t ** 2  # (K, D)

    diff_t = v_t.unsqueeze(1) - mu_t.unsqueeze(0)
    quad_t = torch.sum(
        diff_t ** 2 / var_t.unsqueeze(0), dim=2
    )

    log_det_t = 2.0 * torch.sum(
        torch.log(l_t.clamp(min=1e-12)), dim=1
    )

    const_t = -0.5 * dim * np.log(2.0 * np.pi)
    log_n_t = (
        const_t
        - 0.5 * log_det_t.unsqueeze(0)
        - 0.5 * quad_t
    )
    log_wn_t = (
        torch.log(w_t.clamp(min=1e-12)).unsqueeze(0)
        + log_n_t
    )

    nll_t = -torch.logsumexp(log_wn_t, dim=1).sum() / m_s

    # Regularisation
    eps = 1e-8
    reg_t = torch.tensor(0.0, dtype=torch.float64)
    for j in range(k_comp):
        for k_idx in range(j + 1, k_comp):
            d_sq = torch.sum(
                (mu_t[j] - mu_t[k_idx]) ** 2
            )
            reg_t = reg_t + 1.0 / (d_sq + eps)
    reg_t = lambda_reg * reg_t

    cost_t = nll_t + reg_t
    cost_t.backward()

    return (
        float(cost_t.item()),
        mu_t.grad.numpy().copy(),
        l_t.grad.numpy().copy(),
        a_t.grad.numpy().copy(),
    )


# ----------------------------------------------------------------
# Shared helpers (pure numpy)
# ----------------------------------------------------------------

def _softmax(logits: np.ndarray) -> np.ndarray:
    """Stable 1-D softmax."""
    shifted = logits - np.max(logits)
    e_vals = np.exp(shifted)
    return e_vals / e_vals.sum()


def _softmax_2d(arr: np.ndarray) -> np.ndarray:
    """Stable softmax along axis=1 of a 2-D array."""
    max_val = np.max(arr, axis=1, keepdims=True)
    e_vals = np.exp(arr - max_val)
    return e_vals / e_vals.sum(axis=1, keepdims=True)


def _logsumexp_1d(arr: np.ndarray) -> np.ndarray:
    """Log-sum-exp along axis=1."""
    max_val = np.max(arr, axis=1, keepdims=True)
    return (
        np.log(np.sum(np.exp(arr - max_val), axis=1))
        + max_val.squeeze(1)
    )


def _repulsion_cost(
    mu: np.ndarray,
    lambda_reg: float,
) -> float:
    """Reg = lambda * sum_{j<k} 1/||mu_j - mu_k||^2."""
    k_comp = mu.shape[0]
    eps = 1e-8
    total = 0.0
    for j in range(k_comp):
        for k_idx in range(j + 1, k_comp):
            d_sq = np.sum((mu[j] - mu[k_idx]) ** 2)
            total += 1.0 / (d_sq + eps)
    return lambda_reg * total


def _repulsion_grad_mu(
    mu: np.ndarray,
    lambda_reg: float,
) -> np.ndarray:
    """Gradient of repulsion w.r.t. mu.

    dReg/d mu_k = 2*lambda * sum_{j!=k}
        (mu_j - mu_k) / ||mu_j - mu_k||^4
    """
    k_comp, dim = mu.shape
    eps = 1e-8
    grad = np.zeros_like(mu)

    # mu_diff[k, j, d] = mu[j, d] - mu[k, d]
    mu_diff = (
        mu[np.newaxis, :, :]
        - mu[:, np.newaxis, :]
    )  # (K, K, D)

    dist_sq = np.sum(
        mu_diff ** 2, axis=2
    )  # (K, K)

    # Mask diagonal and avoid div-by-zero
    mask = 1.0 - np.eye(k_comp)
    safe_dist = dist_sq + eps

    # grad_k = 2*lambda * sum_j (mu_j - mu_k)
    #          / ||mu_j - mu_k||^4
    denom = safe_dist ** 2  # (K, K)
    grad = 2.0 * lambda_reg * np.einsum(
        "kj,kjd->kd",
        mask / denom,
        mu_diff,
    )

    return grad
