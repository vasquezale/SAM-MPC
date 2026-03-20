"""Abstract interface for camera capture.

Defines the contract that all capture implementations must follow.
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class ICapture(ABC):
    """Abstract interface for camera capture.

    All capture implementations must provide frame reading
    and FPS reporting capabilities.
    """

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray]:
        """Read a frame from the camera.

        Returns:
            Tuple of (success, frame).
            Frame is a numpy array with shape (H, W, 3) in BGR format.
        """
        ...

    @abstractmethod
    def get_fps(self) -> float:
        """Get current frames per second.

        Returns:
            Current FPS as float.
        """
        ...

    @abstractmethod
    def release(self) -> None:
        """Release camera resources."""
        ...

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        """Check if camera is opened.

        Returns:
            True if camera is ready to read frames.
        """
        ...
