"""Camera capture implementation for inference.

Provides real-time camera capture with FPS tracking.
"""

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from modules.infer.interfaces.capture import ICapture


class CameraCapture(ICapture):
    """Camera capture implementation using OpenCV.

    Provides frame capture with real-time FPS calculation.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
    ) -> None:
        """Initialize camera capture.

        Args:
            camera_index: Camera device index (0 for default camera).
            width: Desired frame width.
            height: Desired frame height.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 0.0
        self._frame_count: int = 0
        self._start_time: float = 0.0
        self._prior: Optional[np.ndarray] = None

    def _open(self) -> None:
        """Open the camera device."""
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.camera_index)
            if self._cap.isOpened():
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self._start_time = time.perf_counter()
                self._frame_count = 0

    def read(self) -> tuple[bool, np.ndarray]:
        """Read a frame from the camera.

        Returns:
            Tuple of (success, frame).
        """
        self._open()

        if self._cap is None or not self._cap.isOpened():
            return False, np.array([])

        ret, frame = self._cap.read()

        if ret:
            self._frame_count += 1
            elapsed = time.perf_counter() - self._start_time
            if elapsed > 0:
                self._fps = self._frame_count / elapsed

        return ret, frame if ret else np.array([])

    def get_fps(self) -> float:
        """Get current frames per second.

        Returns:
            Current FPS as float.
        """
        return self._fps

    def release(self) -> None:
        """Release camera resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_opened(self) -> bool:
        """Check if camera is opened.

        Returns:
            True if camera is ready to read frames.
        """
        return self._cap is not None and self._cap.isOpened()

    def reset_fps(self) -> None:
        """Reset FPS counter."""
        self._frame_count = 0
        self._start_time = time.perf_counter()
        self._fps = 0.0
