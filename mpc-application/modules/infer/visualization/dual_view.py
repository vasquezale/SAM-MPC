"""Dual view visualization for inference.

Displays camera frame and probability map side by side.
"""

import cv2
import numpy as np


class DualVisualizer:
    """Dual window visualization for inference results.

    Displays camera frame and probability map in separate windows.
    """

    FRAME_WINDOW = "Camera"
    PROB_WINDOW = "Probability Map"

    def __init__(self) -> None:
        """Initialize the visualizer."""
        cv2.namedWindow(self.FRAME_WINDOW, cv2.WINDOW_NORMAL)
        cv2.namedWindow(self.PROB_WINDOW, cv2.WINDOW_NORMAL)

    def show(
        self,
        frame: np.ndarray,
        prob_map: np.ndarray,
    ) -> int:
        """Display frame and probability map.

        Args:
            frame: Camera frame (H, W, 3) in BGR format.
            prob_map: Probability map (H, W) in range [0, 1].

        Returns:
            Key code of pressed key (-1 if no key pressed).
        """
        cv2.imshow(self.FRAME_WINDOW, frame)

        prob_gray = (prob_map * 255).astype(np.uint8)
        prob_colored = cv2.applyColorMap(prob_gray, cv2.COLORMAP_JET)
        cv2.imshow(self.PROB_WINDOW, prob_colored)

        return cv2.waitKey(1) & 0xFF

    def release(self) -> None:
        """Release window resources."""
        cv2.destroyWindow(self.FRAME_WINDOW)
        cv2.destroyWindow(self.PROB_WINDOW)

    def __enter__(self) -> "DualVisualizer":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.release()
