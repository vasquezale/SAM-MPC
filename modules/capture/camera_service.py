# [MODULO: modules/capture/camera_service.py | v2.0]
"""Camera acquisition service using OpenCV + QTimer.

Encapsulates ``cv2.VideoCapture`` and emits RGB frames
via a Qt signal at approximately 30 Hz.
"""

import numpy as np
import cv2
from PyQt5.QtCore import QObject, pyqtSignal, QTimer


class CameraService(QObject):
    """Manage webcam stream and emit frames.

    Signals:
        frame_ready: Emitted with an RGB numpy array
            for each captured frame.
        error_occurred: Emitted with a string message
            when hardware access fails.
    """

    frame_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    _TIMER_MS = 33  # ~30 fps

    def __init__(
        self, camera_index: int = 0, parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._cap: cv2.VideoCapture | None = None
        self._is_running = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._read_frame)

    @property
    def is_active(self) -> bool:
        """Whether the video stream is running."""
        return self._is_running

    def start(self) -> None:
        """Open the camera and begin streaming.

        Emits ``error_occurred`` if the camera cannot
        be opened.
        """
        if self._is_running:
            return

        self._cap = cv2.VideoCapture(
            self._camera_index,
        )
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(
                self._camera_index, cv2.CAP_V4L2,
            )

        if not self._cap.isOpened():
            self.error_occurred.emit(
                f"No se pudo abrir camara "
                f"{self._camera_index}"
            )
            self._cap = None
            return

        self._is_running = True
        self._timer.start(self._TIMER_MS)

    def stop(self) -> None:
        """Stop streaming and release hardware."""
        self._is_running = False
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _read_frame(self) -> None:
        """Read one frame and emit as RGB."""
        if not self._is_running or self._cap is None:
            return
        ret, frame = self._cap.read()
        if ret:
            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB,
            )
            self.frame_ready.emit(rgb)
