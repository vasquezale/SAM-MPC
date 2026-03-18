# [MODULO: modules/view/models/gmm_viewer.py | v1.1]
# CAMBIO v1.0 → v1.1:
# - Covarianza: Sigma = L @ L.T (NO precision)
#   Antes: precision = L @ L.T; cov = inv(precision)
#   Ahora: cov = L @ L.T directamente
# - Python 3.9: Dict, Tuple, Optional, List
"""Viewer for GMM models.

Implements marginal distribution visualization for
Gaussian Mixture Models.
"""

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from modules.view.models.base import BaseViewer


class GMMViewer(BaseViewer):
    """Viewer for GMM model marginal distributions.

    Visualizes the weighted sum of Gaussian components
    for selected dimensions.
    """

    def __init__(
        self, params: Dict[str, Any],
    ) -> None:
        """Initialize GMM viewer.

        Args:
            params: Dict with keys 'mu', 'L', 'alpha'.
        """
        super().__init__(params)
        self.mu = np.array(params["mu"])
        self.chol_l = np.array(params["L"])
        self.alpha = np.array(params["alpha"])
        self.k_components = self.mu.shape[0]

        self._compute_weights()
        self._compute_covariances()

    def _compute_weights(self) -> None:
        """Compute softmax weights from alpha."""
        alpha_shifted = self.alpha - self.alpha.max()
        exp_alpha = np.exp(alpha_shifted)
        self.weights = exp_alpha / exp_alpha.sum()

    def _compute_covariances(self) -> None:
        """Compute covariance matrices from Cholesky.

        Convention: Sigma_k = L_k @ L_k.T (covariance).
        """
        self.covariances = np.zeros_like(self.chol_l)
        for k_idx in range(self.k_components):
            l_k = self.chol_l[k_idx]
            self.covariances[k_idx] = l_k @ l_k.T

    def plot_marginal(
        self,
        dims: Tuple[int, ...],
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """Plot marginal distribution for dimensions.

        Args:
            dims: Tuple of 2 or 3 dimension indices.
            ax: Optional Axes to plot on.

        Returns:
            Figure object.
        """
        self.validate_dims(dims)
        dim_list = list(dims)

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        else:
            fig = ax.figure

        mu_d = self.mu[:, dim_list]
        cov_d = (
            self.covariances[:, dim_list][:, :, dim_list]
        )

        if len(dims) == 2:
            self._plot_2d(ax, fig, mu_d, cov_d, dims)
        elif len(dims) == 3:
            self._plot_3d(ax, fig, mu_d, dims)

        fig.tight_layout()
        return fig

    def _plot_2d(
        self, ax, fig, mu_d, cov_d, dims,
    ) -> None:
        """Draw 2D contour plot of GMM marginal."""
        # Usar rango 3-sigma para asegurar que la distribución sea visible
        x_std = np.sqrt(cov_d[:, 0, 0].max())
        y_std = np.sqrt(cov_d[:, 1, 1].max())

        x_range = np.linspace(
            mu_d[:, 0].min() - 3 * x_std,
            mu_d[:, 0].max() + 3 * x_std,
            100,
        )
        y_range = np.linspace(
            mu_d[:, 1].min() - 3 * y_std,
            mu_d[:, 1].max() + 3 * y_std,
            100,
        )
        grid_x, grid_y = np.meshgrid(x_range, y_range)
        pos = np.dstack((grid_x, grid_y))

        z_val = np.zeros_like(grid_x)
        for k_idx in range(self.k_components):
            z_val += self.weights[k_idx] * (
                self._gaussian_nd(
                    pos, mu_d[k_idx], cov_d[k_idx],
                )
            )

        labels = self.get_dimension_labels(dims)
        contour = ax.contourf(
            grid_x, grid_y, z_val,
            levels=20, cmap="viridis",
        )
        ax.contour(
            grid_x, grid_y, z_val,
            levels=10, colors="white", alpha=0.3,
        )
        plt.colorbar(
            contour, ax=ax, label="Probability Density",
        )

        for k_idx in range(self.k_components):
            label = f"mu{k_idx}" if k_idx == 0 else None
            ax.scatter(
                mu_d[k_idx, 0], mu_d[k_idx, 1],
                c="red", s=100, marker="x",
                linewidths=2, label=label,
            )

        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(
            f"GMM Marginal: {labels[0]} vs {labels[1]}"
        )
        ax.legend()

    def _plot_3d(
        self, ax, fig, mu_d, dims,
    ) -> None:
        """Draw 3D scatter of GMM component means."""
        ax.remove()
        ax = fig.add_subplot(111, projection="3d")
        labels = self.get_dimension_labels(dims)

        scatter = ax.scatter(
            mu_d[:, 0], mu_d[:, 1], mu_d[:, 2],
            c=self.weights, s=200,
            cmap="plasma", edgecolors="black",
        )
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_zlabel(labels[2])
        ax.set_title(
            f"GMM Components: "
            f"{labels[0]}-{labels[1]}-{labels[2]}"
        )
        plt.colorbar(
            scatter, ax=ax, shrink=0.6, label="Weight",
        )

    @staticmethod
    def _gaussian_nd(
        pos: np.ndarray,
        mu: np.ndarray,
        cov: np.ndarray,
    ) -> np.ndarray:
        """Compute N-dimensional Gaussian PDF.

        Args:
            pos: Grid positions with shape (..., n_dims).
            mu: Mean vector.
            cov: Covariance matrix.

        Returns:
            Density values.
        """
        n_dims = mu.shape[0]
        diff = pos - mu
        cov_inv = np.linalg.inv(cov)
        exponent = -0.5 * np.sum(
            diff @ cov_inv * diff, axis=-1,
        )
        det_val = np.linalg.det(cov)
        norm = (
            (2 * np.pi) ** (n_dims / 2)
            * np.sqrt(np.maximum(det_val, 1e-12))
        )
        return np.exp(exponent) / norm

    def get_model_info(self) -> Dict[str, Any]:
        """Get GMM model information.

        Returns:
            Dict with model type, K, dimensions, weights.
        """
        return {
            "type": "gmm",
            "k_components": self.k_components,
            "dimensions": self.mu.shape[1],
            "weights": self.weights.tolist(),
        }
