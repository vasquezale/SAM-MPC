"""Viewer for Histogram models.

Implements marginal distribution visualization for Histogram models.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from modules.view.models.base import BaseViewer


class HistogramViewer(BaseViewer):
    """Viewer for Histogram model marginal distributions.

    Visualizes the normalized histograms for selected dimensions.
    """

    DIMENSION_LABELS = ("R", "G", "B", "x", "y")

    def __init__(self, params: dict[str, Any]) -> None:
        """Initialize Histogram viewer.

        Args:
            params: Dict with keys 'hist_R', 'hist_G', 'hist_B',
                   'hist_x', 'hist_y', 'edges_*'
        """
        super().__init__(params)
        self.histograms = {
            "R": params["hist_R"],
            "G": params["hist_G"],
            "B": params["hist_B"],
            "x": params["hist_x"],
            "y": params["hist_y"],
        }
        self.edges = {
            "R": params["edges_RGB"],
            "G": params["edges_RGB"],
            "B": params["edges_RGB"],
            "x": params["edges_xy"],
            "y": params["edges_xy"],
        }

    def plot_marginal(
        self,
        dims: tuple[int, int] | tuple[int, int, int],
        ax: Any | None = None,
    ) -> plt.Figure:
        """Plot marginal histogram for specified dimensions.

        Args:
            dims: Tuple of 2 or 3 dimension indices
            ax: Optional Axes to plot on

        Returns:
            Figure object
        """
        self.validate_dims(dims)
        dim_labels = self.get_dimension_labels(dims)

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        else:
            fig = ax.figure

        if len(dims) == 2:
            self._plot_2d_histogram(dim_labels, ax)
        elif len(dims) == 3:
            self._plot_3d_histogram(dim_labels, ax)

        fig.tight_layout()
        return fig

    def _plot_2d_histogram(
        self,
        dim_labels: list[str],
        ax: Any,
    ) -> None:
        """Plot 2D histogram marginal.

        Args:
            dim_labels: List of two dimension labels
            ax: Matplotlib Axes
        """
        hist_2d, xedges, yedges = np.histogram2d(
            [],
            [],
            bins=[
                self.edges[dim_labels[0]].shape[0] - 1,
                self.edges[dim_labels[1]].shape[0] - 1,
            ],
        )

        extent = [
            self.edges[dim_labels[0]][0],
            self.edges[dim_labels[0]][-1],
            self.edges[dim_labels[1]][0],
            self.edges[dim_labels[1]][-1],
        ]

        im = ax.imshow(
            hist_2d.T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="viridis",
        )
        plt.colorbar(im, ax=ax, label="Count")

        ax.set_xlabel(dim_labels[0])
        ax.set_ylabel(dim_labels[1])
        ax.set_title(f"Histogram Marginal: {dim_labels[0]} vs {dim_labels[1]}")

    def _plot_3d_histogram(
        self,
        dim_labels: list[str],
        ax: Any,
    ) -> None:
        """Plot 3D histogram as scatter.

        Args:
            dim_labels: List of three dimension labels
            ax: Matplotlib 3D Axes
        """
        ax.remove()
        ax = ax.figure.add_subplot(111, projection="3d")

        colors = {"R": "red", "G": "green", "B": "blue", "x": "gray", "y": "purple"}

        for label in dim_labels:
            hist = self.histograms[label]
            bins = len(hist)
            bin_centers = np.linspace(0, 1, bins)

            ax.bar3d(
                bin_centers,
                np.zeros(bins),
                np.zeros(bins),
                dx=1.0 / bins * 0.8,
                dy=0.1,
                dz=hist,
                color=colors.get(label, "gray"),
                alpha=0.7,
                label=label,
            )

        ax.set_xlabel("Bin")
        ax.set_ylabel("")
        ax.set_zlabel("Frequency")
        ax.set_title(f"Histogram: {dim_labels[0]}, {dim_labels[1]}, {dim_labels[2]}")
        ax.legend()

    def get_model_info(self) -> dict[str, Any]:
        """Get Histogram model information.

        Returns:
            Dict with model type and dimensions
        """
        return {
            "type": "histogram",
            "dimensions": {k: len(v) for k, v in self.histograms.items()},
        }
