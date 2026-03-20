"""Abstract interface for inference engine.

Defines the contract that all inference implementations must follow.
"""

from abc import ABC, abstractmethod

import numpy as np


class IInference(ABC):
    """Abstract interface for inference engine.

    All inference engines must implement probability prediction
    and prior setting capabilities.
    """

    @abstractmethod
    def predict(self, frame: np.ndarray) -> np.ndarray:
        """Predict probability map for the given frame.

        Args:
            frame: Input frame with shape (H, W, 3) in BGR format.

        Returns:
            Probability map with shape (H, W) in range [0, 1].
            Values represent p(object|features).
        """
        ...

    @abstractmethod
    def set_prior(self, prior: np.ndarray) -> None:
        """Set spatial prior distribution.

        Args:
            prior: Prior probability map with shape (H, W) in range [0, 1].
        """
        ...

    @abstractmethod
    def clear_prior(self) -> None:
        """Clear the spatial prior, reverting to constant prior."""
        ...
