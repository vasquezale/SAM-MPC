"""Bayesian refinement implementation for probability maps.

Applies iterative spatial smoothing to improve segmentation.
"""

import cv2
import numpy as np

from modules.infer.interfaces.refiner import IRefiner


class BayesianRefiner(IRefiner):
    """Bayesian refinement using iterative spatial smoothing.

    This refiner applies Gaussian smoothing to the probability map
    and uses it as a prior for the next iteration.
    """

    def __init__(
        self,
        kernel_size: int = 5,
        sigma: float = 1.0,
    ) -> None:
        """Initialize the Bayesian refiner.

        Args:
            kernel_size: Size of the Gaussian kernel (odd number).
            sigma: Standard deviation of the Gaussian kernel.
        """
        self.kernel_size = kernel_size
        self.sigma = sigma
        self._build_kernel()

    def _build_kernel(self) -> None:
        """Build the Gaussian kernel using OpenCV."""
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1

        self.kernel = cv2.getGaussianKernel(
            self.kernel_size,
            sigma=self.sigma,
        )
        self.kernel = self.kernel @ self.kernel.T

    def smooth(self, prob_map: np.ndarray) -> np.ndarray:
        """Apply one step of Gaussian spatial smoothing.

        Args:
            prob_map: Probability map with shape (H, W).

        Returns:
            Smoothed probability map with same shape.
        """
        return cv2.filter2D(
            prob_map.astype(np.float32), -1, self.kernel
        )

    def refine(
        self,
        prob_map: np.ndarray,
        iterations: int,
    ) -> np.ndarray:
        """Apply iterative spatial smoothing to probability map.

        Args:
            prob_map: Current probability map with shape (H, W).
            iterations: Number of smoothing iterations.

        Returns:
            Smoothed probability map with same shape.
        """
        if iterations <= 0:
            return prob_map

        result = prob_map.copy()

        for _ in range(iterations):
            result = self.smooth(result)

        return np.clip(result, 0, 1).astype(np.float32)
