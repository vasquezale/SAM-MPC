"""Abstract interface for probability map refinement.

Defines the contract that all refinement implementations must follow.
"""

from abc import ABC, abstractmethod

import numpy as np


class IRefiner(ABC):
    """Abstract interface for probability map refinement.

    All refiners must implement iterative Bayesian refinement
    for improving segmentation quality.
    """

    @abstractmethod
    def refine(
        self,
        prob_map: np.ndarray,
        iterations: int,
    ) -> np.ndarray:
        """Apply iterative refinement to probability map.

        Args:
            prob_map: Current probability map with shape (H, W).
            iterations: Number of refinement iterations.

        Returns:
            Refined probability map with same shape.
        """
        ...
