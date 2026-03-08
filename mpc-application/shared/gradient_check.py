# [MODULO: shared/gradient_check.py | FUNCIÓN: gradient_check | v1.0]
"""Numerical gradient verification via centered finite differences.

Used ONLY during development and testing to validate that the
analytic gradient matches a numerical approximation.  Never called
during real training.
"""

from typing import Callable, Optional

import numpy as np


def gradient_check(
    cost_fn: Callable,
    grad_fn: Callable,
    theta: np.ndarray,
    datos: Optional[np.ndarray],
    epsilon: float = 1e-5,
    tolerancia: float = 1e-4,
) -> dict:
    """Compare analytic gradient against finite differences.

    Computes the centered finite-difference approximation for every
    component of ``theta`` and reports the maximum absolute
    deviation from the analytic gradient.

    Args:
        cost_fn: Cost function with signature
            ``cost_fn(theta, datos) -> float``.
        grad_fn: Analytic gradient with signature
            ``grad_fn(theta, datos) -> np.ndarray`` whose
            output shape matches ``theta``.
        theta: 1-D parameter vector at which to evaluate.
        datos: Data array forwarded to *cost_fn* and *grad_fn*.
            May be ``None`` if the functions do not require it.
        epsilon: Step size for finite differences.
        tolerancia: Pass threshold on the maximum absolute
            difference between analytic and numeric gradients.

    Returns:
        dict with keys:
            ``"passed"`` (bool) — True when max_diff < tolerancia.
            ``"max_diff"`` (float) — largest absolute difference.
            ``"grad_analitico"`` (np.ndarray) — analytic gradient.
            ``"grad_numerico"`` (np.ndarray) — numeric gradient.

    Example::

        >>> import numpy as np
        >>> cost = lambda t, d: float(np.sum(t ** 2))
        >>> grad = lambda t, d: 2.0 * t
        >>> result = gradient_check(cost, grad, np.ones(3), None)
        >>> result["passed"]
        True
    """
    theta = np.asarray(theta, dtype=np.float64).ravel()
    grad_analitico = grad_fn(theta, datos).ravel()

    n_params = theta.shape[0]
    grad_numerico = np.empty(n_params, dtype=np.float64)

    for i in range(n_params):
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[i] += epsilon
        theta_minus[i] -= epsilon

        j_plus = cost_fn(theta_plus, datos)
        j_minus = cost_fn(theta_minus, datos)
        grad_numerico[i] = (j_plus - j_minus) / (2.0 * epsilon)

    max_diff = float(np.max(np.abs(grad_analitico - grad_numerico)))

    return {
        "passed": max_diff < tolerancia,
        "max_diff": max_diff,
        "grad_analitico": grad_analitico,
        "grad_numerico": grad_numerico,
    }
