# [MODULO: modules/capture/sam_service.py | v2.0]
"""SAM inference service and Qt worker thread.

``SAMService`` is pure logic (no Qt dependency).
``SAMWorker`` wraps it in a ``QThread`` for non-blocking UI.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np

try:
    import torch
    from segment_anything import (
        sam_model_registry,
        SamPredictor,
    )
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    sam_model_registry = None  # type: ignore[assignment]
    SamPredictor = None  # type: ignore[assignment,misc]

try:
    from PyQt5.QtCore import QThread, pyqtSignal
    _QT_AVAILABLE = True
except ImportError:
    _QT_AVAILABLE = False
    # Stubs for headless import (tests that skip Qt).
    import threading

    class _StubThread(threading.Thread):
        """Minimal QThread stand-in for import."""

        def start(self):
            """Run synchronously for testing."""
            self.run()

    QThread = _StubThread  # type: ignore[misc,assignment]

    class _StubSignal:
        """Minimal pyqtSignal stand-in."""

        def __init__(self, *_a):
            self._slots: list = []

        def connect(self, slot):
            """Register a callback."""
            self._slots.append(slot)

        def emit(self, *args):
            """Call all connected slots."""
            for slot in self._slots:
                slot(*args)

    def pyqtSignal(*args):  # type: ignore[misc]
        """Factory that returns a stub descriptor."""
        return _StubSignal(*args)


class SAMService:
    """Load SAM model and run single-image prediction.

    This class has **no Qt dependency**; it is injected
    into ``SAMWorker`` for threaded execution.

    Args:
        model_path: Path to a ``.pth`` SAM checkpoint.
        device: ``'cuda'`` or ``'cpu'``.
    """

    def __init__(
        self, model_path: str, device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.device = device
        self._mtype = self._detect_arch(model_path)
        self._predictor = self._build_predictor()

    @property
    def model_type(self) -> str:
        """Detected architecture string."""
        return self._mtype

    # ── internals ──────────────────────────────────────────

    @staticmethod
    def _detect_arch(path: str) -> str:
        """Auto-detect vit_h / vit_l / vit_b."""
        stem = Path(path).stem.lower()
        if "vit_h" in stem:
            return "vit_h"
        if "vit_l" in stem:
            return "vit_l"
        return "vit_b"

    def _build_predictor(self) -> "SamPredictor":
        """Instantiate SAM predictor from checkpoint."""
        sam = sam_model_registry[self._mtype](
            checkpoint=self.model_path,
        )
        sam.to(device=self.device)
        return SamPredictor(sam)

    # ── public API ─────────────────────────────────────────

    def predict(
        self,
        image: np.ndarray,
        points: list[tuple[int, int]],
        labels: list[int],
    ) -> tuple[np.ndarray, float]:
        """Run SAM on *image* with positive/neg points.

        Args:
            image: RGB uint8 array (H, W, 3).
            points: List of (x, y) coordinates.
            labels: 1 for positive, 0 for negative.

        Returns:
            Tuple of (best_mask, score).  ``best_mask``
            is a boolean array (H, W).
        """
        self._predictor.set_image(image)

        kwargs: dict = {}
        if points:
            kwargs["point_coords"] = np.array(points)
            kwargs["point_labels"] = np.array(labels)

        masks, scores, _ = self._predictor.predict(
            **kwargs, multimask_output=True,
        )
        best = int(np.argmax(scores))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return masks[best], float(scores[best])


class SAMWorker(QThread):
    """Run ``SAMService.predict`` in a background thread.

    Signals:
        mask_ready: Emitted with (mask, score) on success.
        error_occurred: Emitted with error message string.
    """

    mask_ready = pyqtSignal(np.ndarray, float)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        service: SAMService,
        image: np.ndarray,
        points: list[tuple[int, int]],
        labels: list[int],
    ) -> None:
        super().__init__()
        self._service = service
        self._image = image
        self._points = points
        self._labels = labels

    def run(self) -> None:
        """Execute SAM prediction (called by Qt)."""
        try:
            mask, score = self._service.predict(
                self._image,
                self._points,
                self._labels,
            )
            self.mask_ready.emit(mask, score)
        except Exception as exc:  # pylint: disable=broad-except
            self.error_occurred.emit(str(exc))
