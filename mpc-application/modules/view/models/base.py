"""Abstract base class for model viewers.

Defines the interface that all model viewers must implement.
"""

from abc import ABC, abstractmethod
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")
Figure = Any
Axes = Any


class BaseViewer(ABC):
    """Abstract base class for model viewers.

    All viewers must implement methods to visualize marginal
    distributions of the trained model.
    """

    DIMENSION_LABELS = ("R", "G", "B", "x", "y")

    def __init__(self, params: dict[str, Any]) -> None:
        """Initialize viewer with model parameters.

        Args:
            params: Dictionary containing model parameters
                    (mu, L, alpha for GMM or histograms for Histogram)
        """
        self.params = params

    @abstractmethod
    def plot_marginal(
        self,
        dims: tuple[int, int] | tuple[int, int, int],
        ax: Axes | None = None,
    ) -> Figure:
        """Plot marginal distribution for specified dimensions.

        Args:
            dims: Tuple of dimension indices (2D or 3D)
                  e.g., (0, 1) for R vs G, (0, 1, 2) for R vs G vs B
            ax: Optional matplotlib Axes to plot on

        Returns:
            matplotlib Figure object
        """
        pass

    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        """Get model information dictionary.

        Returns:
            Dictionary with model type and parameters info
        """
        pass

    @staticmethod
    def validate_dims(dims: tuple[int, ...]) -> None:
        """Validate dimension indices.

        Args:
            dims: Tuple of dimension indices

        Raises:
            ValueError: If dimensions are invalid
        """
        if len(dims) not in (2, 3):
            raise ValueError("Must specify 2 or 3 dimensions")

        for d in dims:
            if d < 0 or d >= len(BaseViewer.DIMENSION_LABELS):
                raise ValueError(
                    f"Dimension {d} out of range. "
                    f"Must be 0-{len(BaseViewer.DIMENSION_LABELS) - 1}"
                )

    @staticmethod
    def get_dimension_labels(dims: tuple[int, ...]) -> list[str]:
        """Get string labels for dimension indices.

        Args:
            dims: Tuple of dimension indices

        Returns:
            List of dimension labels (e.g., ['R', 'G'])
        """
        return [BaseViewer.DIMENSION_LABELS[d] for d in dims]
