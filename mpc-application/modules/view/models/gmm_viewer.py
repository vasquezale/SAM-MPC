"""Viewer for GMM models.

Implements marginal distribution visualization for Gaussian Mixture Models.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from modules.view.models.base import BaseViewer


class GMMViewer(BaseViewer):
    """Viewer for GMM model marginal distributions.

    Visualizes the weighted sum of Gaussian components
    for selected dimensions.
    """

    def __init__(self, params: dict[str, Any]) -> None:
        """Initialize GMM viewer.

        Args:
            params: Dict with keys 'mu', 'L', 'alpha'
        """
        super().__init__(params)
        self.mu = np.array(params["mu"])
        self.L = np.array(params["L"])
        self.alpha = np.array(params["alpha"])
        self.k_components = self.mu.shape[0]

        self._compute_weights()
        self._compute_covariances()

    def _compute_weights(self) -> None:
        """Compute softmax weights from alpha."""
        alpha_max = self.alpha - self.alpha.max()
        exp_alpha = np.exp(alpha_max)
        self.weights = exp_alpha / exp_alpha.sum()

    def _compute_covariances(self) -> None:
        """Compute covariance matrices from Cholesky factors.

        Sigma = (L @ L.T)^-1 where L is the Cholesky of precision.
        """
        self.covariances = np.zeros_like(self.L)
        for k in range(self.k_components):
            L_k = self.L[k]
            precision = L_k @ L_k.T
            self.covariances[k] = np.linalg.inv(precision)

    def plot_marginal(
        self,
        dims: tuple[int, int] | tuple[int, int, int],
        ax: plt.Axes | None = None,
    ) -> plt.Figure:
        """Plot marginal distribution for specified dimensions.

        Args:
            dims: Tuple of 2 or 3 dimension indices
            ax: Optional Axes to plot on

        Returns:
            Figure object
        """
        self.validate_dims(dims)
        dim_list = list(dims)

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        else:
            fig = ax.figure

        mu_d = self.mu[:, dim_list]
        cov_d = self.covariances[:, dim_list][:, :, dim_list]

        if len(dims) == 2:
            x_range = np.linspace(
                mu_d[:, 0].min() - 0.2,
                mu_d[:, 0].max() + 0.2,
                100,
            )
            y_range = np.linspace(
                mu_d[:, 1].min() - 0.2,
                mu_d[:, 1].max() + 0.2,
                100,
            )
            X, Y = np.meshgrid(x_range, y_range)
            pos = np.dstack((X, Y))

            Z = np.zeros_like(X)
            for k in range(self.k_components):
                Z += self.weights[k] * self._gaussian_nd(pos, mu_d[k], cov_d[k])

            labels = self.get_dimension_labels(dims)
            contour = ax.contourf(X, Y, Z, levels=20, cmap="viridis")
            ax.contour(X, Y, Z, levels=10, colors="white", alpha=0.3)
            plt.colorbar(contour, ax=ax, label="Probability Density")

            for k in range(self.k_components):
                ax.scatter(
                    mu_d[k, 0],
                    mu_d[k, 1],
                    c="red",
                    s=100,
                    marker="x",
                    linewidths=2,
                    label=f"μ{k}" if k == 0 else None,
                )

            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
            ax.set_title(f"GMM Marginal: {labels[0]} vs {labels[1]}")
            ax.legend()

        elif len(dims) == 3:
            ax.remove()
            ax = fig.add_subplot(111, projection="3d")
            labels = self.get_dimension_labels(dims)

            scatter = ax.scatter(
                mu_d[:, 0],
                mu_d[:, 1],
                mu_d[:, 2],
                c=self.weights,
                s=200,
                cmap="plasma",
                edgecolors="black",
            )
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
            ax.set_zlabel(labels[2])
            ax.set_title(f"GMM Components: {labels[0]}-{labels[1]}-{labels[2]}")
            plt.colorbar(scatter, ax=ax, shrink=0.6, label="Weight")

        fig.tight_layout()
        return fig

    def _gaussian_nd(
        self,
        pos: np.ndarray,
        mu: np.ndarray,
        cov: np.ndarray,
    ) -> np.ndarray:
        """Compute N-dimensional Gaussian PDF.

        Args:
            pos: Grid of positions with shape (..., n_dims)
            mu: Mean vector
            cov: Covariance matrix

        Returns:
            Density values
        """
        n_dims = mu.shape[0]
        diff = pos - mu
        cov_inv = np.linalg.inv(cov)
        exponent = -0.5 * np.sum(diff @ cov_inv * diff, axis=-1)
        norm = (2 * np.pi) ** (n_dims / 2) * np.sqrt(np.linalg.det(cov))
        return np.exp(exponent) / norm

    def get_model_info(self) -> dict[str, Any]:
        """Get GMM model information.

        Returns:
            Dict with model type, K components, dimensions
        """
        return {
            "type": "gmm",
            "k_components": self.k_components,
            "dimensions": self.mu.shape[1],
            "weights": self.weights.tolist(),
        }
