# [MODULO: modules/capture/image_canvas.py | v2.0]
"""Interactive image canvas with positive-point selection.

Renders the loaded image, overlays SAM mask, and captures
user clicks emitting ``point_added(x, y)`` in image coords.
Only positive-point mode — no bounding box, no negative points.
"""

from __future__ import annotations
import numpy as np
import cv2

from PyQt5.QtWidgets import QLabel, QSizePolicy
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QRect
from PyQt5.QtGui import (
    QPixmap, QImage, QColor, QPainter, QPen, QBrush, QFont,
)

from modules.capture.styles import PALETTE


class ImageCanvas(QLabel):
    """Widget that renders an image and captures point clicks.

    Signals:
        point_added: Emitted with (x, y) in image coordinates
            when the user clicks on the canvas.
    """

    point_added = pyqtSignal(int, int)

    _MASK_ALPHA = 0.45
    _MASK_COLOR = np.array([232, 200, 74], dtype=np.uint8)
    _VALID_IMG_EXTS = (
        ".png", ".jpg", ".jpeg",
        ".bmp", ".tiff", ".webp",
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(500, 400)
        self.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

        self._original_image: np.ndarray | None = None
        self._display_pixmap: QPixmap | None = None
        self._mask: np.ndarray | None = None
        self._points: list[tuple[int, int]] = []

        self._draw_placeholder()

    # ── public methods ─────────────────────────────────────

    def load_image(self, path: str) -> None:
        """Load an image from *path* and reset state.

        Args:
            path: Filesystem path to an image file.
        """
        img = cv2.imread(path)
        if img is not None:
            self._original_image = cv2.cvtColor(
                img, cv2.COLOR_BGR2RGB,
            )
        else:
            return
        self._mask = None
        self._points.clear()
        self._refresh()

    def set_image_from_array(
        self, img: np.ndarray,
    ) -> None:
        """Set image directly from an RGB numpy array.

        Args:
            img: RGB uint8 array of shape (H, W, 3).
        """
        self._original_image = img.copy()
        self._mask = None
        self._points.clear()
        self._refresh()

    def set_mask(self, mask: np.ndarray) -> None:
        """Apply a boolean SAM mask overlay.

        Args:
            mask: Boolean array of shape (H, W).
        """
        self._mask = mask
        self._refresh()

    def clear_prompts(self) -> None:
        """Remove all points and mask."""
        self._points.clear()
        self._mask = None
        self._refresh()

    # ── properties ─────────────────────────────────────────

    @property
    def image(self) -> np.ndarray | None:
        """Original RGB image or ``None``."""
        return self._original_image

    @property
    def points(self) -> list[tuple[int, int]]:
        """List of positive-point (x, y) in image coords."""
        return list(self._points)

    @property
    def mask(self) -> np.ndarray | None:
        """Current boolean mask or ``None``."""
        return self._mask

    # ── coordinate helpers ─────────────────────────────────

    def _img_rect(self) -> QRect:
        """Rectangle where the pixmap is drawn."""
        if self._display_pixmap is None:
            return QRect()
        p_w = self._display_pixmap.width()
        p_h = self._display_pixmap.height()
        l_w, l_h = self.width(), self.height()
        return QRect(
            (l_w - p_w) // 2,
            (l_h - p_h) // 2, p_w, p_h,
        )

    def _widget_to_image(
        self, w_x: int, w_y: int,
    ) -> tuple[int, int] | None:
        """Convert widget pixel to image pixel coords."""
        if self._original_image is None:
            return None
        rect = self._img_rect()
        if not rect.contains(w_x, w_y):
            return None
        i_h, i_w = self._original_image.shape[:2]
        r_x = (w_x - rect.x()) / rect.width()
        r_y = (w_y - rect.y()) / rect.height()
        return int(r_x * i_w), int(r_y * i_h)

    def _image_to_widget(
        self, i_x: int, i_y: int,
    ) -> QPoint:
        """Convert image pixel to widget pixel coords."""
        rect = self._img_rect()
        i_h, i_w = self._original_image.shape[:2]
        w_x = (
            int(i_x / i_w * rect.width()) + rect.x()
        )
        w_y = (
            int(i_y / i_h * rect.height()) + rect.y()
        )
        return QPoint(w_x, w_y)

    # ── rendering ──────────────────────────────────────────

    def _draw_placeholder(self) -> None:
        """Draw empty grid with hint text."""
        pxm = QPixmap(500, 400)
        pxm.fill(QColor(PALETTE["bg_tertiary"]))
        ptr = QPainter(pxm)
        ptr.setPen(QColor(PALETTE["border"]))
        for i in range(0, 500, 30):
            ptr.drawLine(i, 0, i, 400)
        for j in range(0, 400, 30):
            ptr.drawLine(0, j, 500, j)
        ptr.setPen(QColor(PALETTE["accent_amber"]))
        ptr.setFont(
            QFont("Courier New", 14, QFont.Bold),
        )
        ptr.drawText(
            pxm.rect(), Qt.AlignCenter,
            "[ INICIAR CAMARA ]",
        )
        ptr.end()
        self.setPixmap(pxm)

    def _refresh(self) -> None:
        """Redraw image with mask overlay and points."""
        if self._original_image is None:
            return
        img = self._original_image.copy()

        if self._mask is not None:
            img = self._apply_mask_overlay(img)

        h, w = img.shape[:2]
        q_img = QImage(
            img.data, w, h, 3 * w,
            QImage.Format_RGB888,
        )
        pxm = QPixmap.fromImage(q_img)
        scaled = pxm.scaled(
            self.size(), Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self._display_pixmap = scaled

        ptr = QPainter(scaled)
        ptr.setRenderHint(QPainter.Antialiasing)
        rect = self._img_rect()
        for p_x, p_y in self._points:
            w_pt = self._image_to_widget(p_x, p_y)
            r_pt = QPoint(
                w_pt.x() - rect.x(),
                w_pt.y() - rect.y(),
            )
            self._draw_point(ptr, r_pt)
        ptr.end()
        self.setPixmap(scaled)

    def _apply_mask_overlay(
        self, img: np.ndarray,
    ) -> np.ndarray:
        """Blend mask color onto image pixels."""
        overlay = img.copy()
        alpha = self._MASK_ALPHA
        clr = self._MASK_COLOR
        overlay[self._mask] = (
            overlay[self._mask] * (1 - alpha)
            + clr * alpha
        ).astype(np.uint8)
        m_u8 = self._mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            m_u8,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(
            overlay, contours, -1,
            tuple(int(c) for c in clr), 2,
        )
        return overlay

    @staticmethod
    def _draw_point(ptr: QPainter, point: QPoint) -> None:
        """Draw a positive-point marker (circle + cross)."""
        color = QColor(PALETTE["accent_amber"])
        ptr.setPen(QPen(Qt.black, 1))
        ptr.setBrush(QBrush(color))
        ptr.drawEllipse(point, 8, 8)
        ptr.setPen(QPen(Qt.white, 2))
        ptr.drawLine(
            point.x() - 4, point.y(),
            point.x() + 4, point.y(),
        )
        ptr.drawLine(
            point.x(), point.y() - 4,
            point.x(), point.y() + 4,
        )

    # ── Qt event overrides ─────────────────────────────────

    def resizeEvent(self, event) -> None:
        """Refresh display on resize."""
        super().resizeEvent(event)
        if self._original_image is not None:
            self._refresh()

    def mousePressEvent(self, event) -> None:
        """Add a positive point on click."""
        coords = self._widget_to_image(
            event.x(), event.y(),
        )
        if coords is None:
            return
        i_x, i_y = coords
        self._points.append((i_x, i_y))
        self._refresh()
        self.point_added.emit(i_x, i_y)

    def dragEnterEvent(self, event) -> None:
        """Accept drag events carrying file URLs."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        """Load the first dropped image file."""
        urls = event.mimeData().urls()
        if not urls:
            return
        path = urls[0].toLocalFile()
        if path.lower().endswith(self._VALID_IMG_EXTS):
            self.load_image(path)
