# [MODULO: modules/view/models/base.py | v1.1]
# CAMBIO v1.0 → v1.1:
# - Python 3.9: Dict, Tuple, List, Optional en vez de
#   dict[], tuple[], |
"""Abstract base class for model viewers.

Defines the interface that all model viewers must implement.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, TypeVar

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

    def __init__(self, params: Dict[str, Any]) -> None:
        """Initialize viewer with model parameters.

        Args:
            params: Dictionary containing model parameters
                (mu, L, alpha for GMM or histograms).
        """
        self.params = params

    @abstractmethod
    def plot_marginal(
        self,
        dims: Tuple[int, ...],
        ax: Optional[Axes] = None,
    ) -> Figure:
        """Plot marginal distribution for dimensions.

        Args:
            dims: Tuple of dimension indices (2D or 3D).
            ax: Optional matplotlib Axes to plot on.

        Returns:
            matplotlib Figure object.
        """

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information dictionary.

        Returns:
            Dictionary with model type and parameters.
        """

    @staticmethod
    def validate_dims(dims: Tuple[int, ...]) -> None:
        """Validate dimension indices.

        Args:
            dims: Tuple of dimension indices.

        Raises:
            ValueError: If dimensions are invalid.
        """
        if len(dims) not in (2, 3):
            raise ValueError(
                "Must specify 2 or 3 dimensions"
            )
        for dim in dims:
            n_labels = len(BaseViewer.DIMENSION_LABELS)
            if dim < 0 or dim >= n_labels:
                raise ValueError(
                    f"Dimension {dim} out of range. "
                    f"Must be 0-{n_labels - 1}"
                )

    @staticmethod
    def get_dimension_labels(
        dims: Tuple[int, ...],
    ) -> List[str]:
        """Get string labels for dimension indices.

        Args:
            dims: Tuple of dimension indices.

        Returns:
            List of dimension labels.
        """
        return [
            BaseViewer.DIMENSION_LABELS[d]
            for d in dims
        ]
