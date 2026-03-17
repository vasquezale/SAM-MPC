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

    def refine(
        self,
        prob_map: np.ndarray,
        iterations: int,
    ) -> np.ndarray:
        """Apply iterative refinement to probability map.

        The refinement applies spatial smoothing as a prior:
        p(x)_t+1 = p(x|obj) * smoothed(p(x)_t)

        Args:
            prob_map: Current probability map with shape (H, W).
            iterations: Number of refinement iterations.

        Returns:
            Refined probability map with same shape.
        """
        if iterations <= 0:
            return prob_map

        result = prob_map.copy()

        for _ in range(iterations):
            smoothed = cv2.filter2D(result, -1, self.kernel)
            result = result * smoothed
            result = result / (result.max() + 1e-8)

        return np.clip(result, 0, 1)
