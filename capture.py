# [MODULO: capture.py | v1.1]
"""SAM-based image capture and mask generation tool.

Acquires images from a webcam, lets the user click on an object
to generate a SAM segmentation mask with a border zone (value
128), and saves both the RGB image and the tri-value mask to
disk using atomic writes.

Usage::

    python capture.py --model sam_vit_b.pth \
                      --data ./data --border 5
"""

import sys
import os
import argparse
from pathlib import Path

import numpy as np
import cv2

from shared.contracts import validate_mask

# ── Qt (deferred — not required for MaskSaver tests) ──────────
QT_AVAILABLE = False
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel,
        QPushButton, QFileDialog, QVBoxLayout, QHBoxLayout,
        QStatusBar, QGroupBox, QSizePolicy, QFrame,
        QMessageBox, QProgressBar,
    )
    from PyQt5.QtCore import (
        Qt, QThread, pyqtSignal, QTimer, QPoint, QRect,
    )
    from PyQt5.QtGui import (
        QPixmap, QImage, QColor, QPainter, QPen, QBrush,
        QFont, QPalette,
    )
    QT_AVAILABLE = True
except ImportError:
    pass

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None  # type: ignore[assignment,misc]

SAM_AVAILABLE = False
try:
    import torch
    from segment_anything import (
        sam_model_registry,
        SamPredictor,
    )
    SAM_AVAILABLE = True
except ImportError:
    pass


# ═══════════════════════════════════════════════════════════════
#  MASK SAVER — border generation, validation, atomic write
#  (no Qt dependency — always importable)
# ═══════════════════════════════════════════════════════════════
class MaskSaver:
    """Handle mask post-processing, validation and persistence.

    Responsibilities:
        - Apply morphological dilation/erosion for border zone.
        - Validate mask via ``shared.contracts.validate_mask``.
        - Atomic write (tmp then rename).
        - Sequential file counter.
    """

    def __init__(
        self, data_dir: str, border_px: int = 5,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._images_dir = self._data_dir / "images"
        self._masks_dir = self._data_dir / "masks"
        self._border_px = border_px
        self._prefix = "img"

        self._images_dir.mkdir(parents=True, exist_ok=True)
        self._masks_dir.mkdir(parents=True, exist_ok=True)

        self._next_num = self._compute_next_number()

    # ── sequential counter ─────────────────────────────────────
    def _compute_next_number(self) -> int:
        """Find max existing index + 1, or 0 if empty."""
        existing: list[int] = []
        for fname in os.listdir(self._images_dir):
            if (
                fname.startswith(self._prefix)
                and fname.endswith(".png")
            ):
                try:
                    stem = os.path.splitext(fname)[0]
                    num = int(stem.split("_")[1])
                    existing.append(num)
                except (IndexError, ValueError):
                    continue
        if existing:
            return max(existing) + 1
        return 0

    @property
    def next_number(self) -> int:
        """The next sequential file number."""
        return self._next_num

    # ── border generation ──────────────────────────────────────
    def build_trivalue_mask(
        self, binary_mask: np.ndarray,
    ) -> np.ndarray:
        """Convert a boolean mask to a tri-value uint8 mask.

        Args:
            binary_mask: Boolean array (H, W) from SAM.

        Returns:
            uint8 array with values in {0, 128, 255}.
        """
        mask_u8 = binary_mask.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self._border_px, self._border_px),
        )
        dilated = cv2.dilate(mask_u8, kernel)
        eroded = cv2.erode(mask_u8, kernel)
        border_zone = dilated - eroded

        result = np.zeros_like(mask_u8)
        result[eroded == 255] = 255
        result[border_zone == 255] = 128
        return result

    # ── save ───────────────────────────────────────────────────
    def save(
        self,
        image_rgb: np.ndarray,
        binary_mask: np.ndarray,
    ) -> str:
        """Save image and tri-value mask atomically.

        Args:
            image_rgb: RGB uint8 array (H, W, 3).
            binary_mask: Boolean mask (H, W) from SAM.

        Returns:
            The base filename used (e.g. ``img_002``).

        Raises:
            AssertionError: If ``validate_mask`` fails.
        """
        tri_mask = self.build_trivalue_mask(binary_mask)
        validate_mask(tri_mask)

        base = f"{self._prefix}_{self._next_num:03d}"

        img_path = self._images_dir / f"{base}.png"
        mask_path = self._masks_dir / f"{base}.png"

        img_bgr = cv2.cvtColor(
            image_rgb, cv2.COLOR_RGB2BGR,
        )

        img_tmp = img_path.with_suffix(".tmp.png")
        mask_tmp = mask_path.with_suffix(".tmp.png")

        cv2.imwrite(str(img_tmp), img_bgr)
        cv2.imwrite(str(mask_tmp), tri_mask)

        img_tmp.rename(img_path)
        mask_tmp.rename(mask_path)

        self._next_num += 1
        return base


# ═══════════════════════════════════════════════════════════════
#  Everything below requires PyQt5 — guarded at module level
# ═══════════════════════════════════════════════════════════════
if QT_AVAILABLE:

    # ═══════════════════════════════════════════════════════════
    #  PALETA FILM NOIR
    # ═══════════════════════════════════════════════════════════
    PALETTE = {
        "bg":          "#0a0a0a",
        "bg2":         "#111111",
        "bg3":         "#1a1a1a",
        "panel":       "#141414",
        "border":      "#2a2a2a",
        "accent":      "#e8c84a",
        "accent2":     "#c0392b",
        "accent3":     "#4a9ade",
        "text":        "#d4cfc8",
        "text_dim":    "#5a5550",
        "text_bright": "#f0ebe3",
        "green":       "#2ecc71",
        "hover":       "#1f1f1f",
    }

    STYLESHEET = f"""
    QMainWindow, QWidget {{
        background-color: {PALETTE['bg']};
        color: {PALETTE['text']};
        font-family: 'Courier New', 'Consolas', monospace;
        font-size: 12px;
    }}
    QGroupBox {{
        border: 1px solid {PALETTE['border']};
        border-top: 2px solid {PALETTE['accent']};
        margin-top: 8px;
        padding-top: 10px;
        color: {PALETTE['accent']};
        font-size: 10px;
        letter-spacing: 2px;
        text-transform: uppercase;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
        color: {PALETTE['accent']};
    }}
    QPushButton {{
        background-color: {PALETTE['bg3']};
        color: {PALETTE['text']};
        border: 1px solid {PALETTE['border']};
        padding: 8px 16px;
        font-family: 'Courier New', monospace;
        font-size: 11px;
        letter-spacing: 1px;
    }}
    QPushButton:hover {{
        background-color: {PALETTE['hover']};
        border-color: {PALETTE['accent']};
        color: {PALETTE['accent']};
    }}
    QPushButton:pressed {{
        background-color: {PALETTE['accent']};
        color: {PALETTE['bg']};
    }}
    QPushButton:disabled {{
        color: {PALETTE['text_dim']};
        border-color: {PALETTE['bg3']};
    }}
    QPushButton#primary {{
        background-color: {PALETTE['accent']};
        color: {PALETTE['bg']};
        border: none;
        font-weight: bold;
        letter-spacing: 2px;
    }}
    QPushButton#primary:hover {{
        background-color: #f0d060;
        color: {PALETTE['bg']};
    }}
    QLabel {{
        color: {PALETTE['text']};
        background: transparent;
    }}
    QLabel#title {{
        color: {PALETTE['accent']};
        font-size: 22px;
        letter-spacing: 6px;
        font-weight: bold;
    }}
    QLabel#subtitle {{
        color: {PALETTE['text_dim']};
        font-size: 9px;
        letter-spacing: 3px;
    }}
    QLabel#status_ok {{
        color: {PALETTE['green']};
    }}
    QLabel#status_warn {{
        color: {PALETTE['accent']};
    }}
    QLabel#status_err {{
        color: {PALETTE['accent2']};
    }}
    QProgressBar {{
        background: {PALETTE['bg3']};
        border: 1px solid {PALETTE['border']};
        height: 4px;
        text-align: center;
        color: transparent;
    }}
    QProgressBar::chunk {{
        background: {PALETTE['accent']};
    }}
    QScrollBar:vertical {{
        background: {PALETTE['bg2']};
        width: 8px;
        border: none;
    }}
    QScrollBar::handle:vertical {{
        background: {PALETTE['border']};
        min-height: 20px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {PALETTE['accent']};
    }}
    QScrollBar::add-line:vertical,
    QScrollBar::sub-line:vertical {{ height: 0; }}
    QStatusBar {{
        background: {PALETTE['bg2']};
        border-top: 1px solid {PALETTE['border']};
        color: {PALETTE['text_dim']};
        font-size: 10px;
    }}
    QFrame#separator {{
        background: {PALETTE['border']};
        max-height: 1px;
    }}
    """

    # ═══════════════════════════════════════════════════════════
    #  CANVAS — positive-point-only interactive widget
    # ═══════════════════════════════════════════════════════════
    class ImageCanvas(QLabel):
        """Renders image and captures point clicks.

        Only positive-point mode.  Emits
        ``pointAdded(x, y)`` in image coords on click.
        """

        pointAdded = pyqtSignal(int, int)
        requestRedraw = pyqtSignal()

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

            self._original_image = None
            self._display_pixmap = None
            self._mask = None
            self._points: list[tuple[int, int]] = []

            self.mask_alpha = 0.45
            self.mask_color = np.array(
                [232, 200, 74], dtype=np.uint8,
            )
            self._placeholder()

        def _placeholder(self):
            """Draw empty grid with hint text."""
            pxm = QPixmap(500, 400)
            pxm.fill(QColor(PALETTE['bg3']))
            ptr = QPainter(pxm)
            ptr.setPen(QColor(PALETTE['border']))
            for i in range(0, 500, 30):
                ptr.drawLine(i, 0, i, 400)
            for i in range(0, 400, 30):
                ptr.drawLine(0, i, 500, i)
            ptr.setPen(QColor(PALETTE['accent']))
            ptr.setFont(
                QFont("Courier New", 14, QFont.Bold),
            )
            ptr.drawText(
                pxm.rect(), Qt.AlignCenter,
                "[ DROP IMAGE HERE ]",
            )
            ptr.end()
            self.setPixmap(pxm)

        def _img_rect(self):
            """Rectangle where image is drawn."""
            if self._display_pixmap is None:
                return QRect()
            p_w = self._display_pixmap.width()
            p_h = self._display_pixmap.height()
            l_w, l_h = self.width(), self.height()
            return QRect(
                (l_w - p_w) // 2,
                (l_h - p_h) // 2, p_w, p_h,
            )

        def _widget_to_image(self, w_x, w_y):
            """Map widget coords to image coords."""
            if self._original_image is None:
                return None
            rect = self._img_rect()
            if not rect.contains(w_x, w_y):
                return None
            i_h, i_w = self._original_image.shape[:2]
            r_x = (w_x - rect.x()) / rect.width()
            r_y = (w_y - rect.y()) / rect.height()
            return int(r_x * i_w), int(r_y * i_h)

        def _image_to_widget(self, i_x, i_y):
            """Map image coords to widget coords."""
            rect = self._img_rect()
            i_h, i_w = self._original_image.shape[:2]
            w_x = (
                int(i_x / i_w * rect.width())
                + rect.x()
            )
            w_y = (
                int(i_y / i_h * rect.height())
                + rect.y()
            )
            return QPoint(w_x, w_y)

        def load_image(self, path):
            """Load image from *path* and reset state."""
            img = cv2.imread(path)
            if img is None and PILImage is not None:
                pil = PILImage.open(path).convert("RGB")
                self._original_image = np.array(pil)
            elif img is not None:
                self._original_image = cv2.cvtColor(
                    img, cv2.COLOR_BGR2RGB,
                )
            else:
                return
            self._mask = None
            self._points.clear()
            self._update_display()

        def set_image_array(self, img_rgb):
            """Set image from a numpy RGB array."""
            self._original_image = img_rgb
            self._mask = None
            self._points.clear()
            self._update_display()

        def set_mask(self, mask):
            """Set boolean mask and refresh."""
            self._mask = mask
            self._update_display()

        def clear_prompts(self):
            """Remove all points and mask."""
            self._points.clear()
            self._mask = None
            self._update_display()

        def _update_display(self):
            """Redraw image with mask overlay + points."""
            if self._original_image is None:
                return
            img = self._original_image.copy()
            if self._mask is not None:
                overlay = img.copy()
                clr = self.mask_color
                overlay[self._mask] = (
                    overlay[self._mask]
                    * (1 - self.mask_alpha)
                    + clr * self.mask_alpha
                ).astype(np.uint8)
                m_u8 = (
                    self._mask.astype(np.uint8) * 255
                )
                ctrs, _ = cv2.findContours(
                    m_u8,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(
                    overlay, ctrs, -1,
                    tuple(int(c) for c in clr), 2,
                )
                img = overlay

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

        def _draw_point(self, ptr, point):
            """Draw a positive-point marker."""
            color = QColor(PALETTE['accent'])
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

        def resizeEvent(self, event):
            """Refresh display on resize."""
            super().resizeEvent(event)
            if self._original_image is not None:
                self._update_display()

        def mousePressEvent(self, event):
            """Add a positive point on click."""
            coords = self._widget_to_image(
                event.x(), event.y(),
            )
            if coords is None:
                return
            i_x, i_y = coords
            self._points.append((i_x, i_y))
            self._update_display()
            self.pointAdded.emit(i_x, i_y)

        def dragEnterEvent(self, event):
            """Accept drag events with URLs."""
            if event.mimeData().hasUrls():
                event.acceptProposedAction()

        def dropEvent(self, event):
            """Load the dropped image file."""
            urls = event.mimeData().urls()
            if not urls:
                return
            path = urls[0].toLocalFile()
            exts = (
                '.png', '.jpg', '.jpeg',
                '.bmp', '.tiff', '.webp',
            )
            if path.lower().endswith(exts):
                self.load_image(path)
                self.requestRedraw.emit()

        @property
        def image(self):
            """Original RGB image or None."""
            return self._original_image

        @property
        def points(self):
            """List of positive-point coordinates."""
            return self._points

        @property
        def mask(self):
            """Current boolean mask or None."""
            return self._mask

    # ═══════════════════════════════════════════════════════════
    #  SAM WORKER — background inference thread
    # ═══════════════════════════════════════════════════════════
    class SAMWorker(QThread):
        """Run SAM prediction in a background thread."""

        maskReady = pyqtSignal(np.ndarray, float)
        error = pyqtSignal(str)

        def __init__(self, predictor, image, pos_pts):
            super().__init__()
            self.predictor = predictor
            self.image = image
            self.pos_pts = pos_pts

        def run(self):
            """Execute SAM inference."""
            try:
                self.predictor.set_image(self.image)
                kw = {}
                if self.pos_pts:
                    kw["point_coords"] = np.array(
                        self.pos_pts,
                    )
                    kw["point_labels"] = np.ones(
                        len(self.pos_pts), dtype=int,
                    )
                masks, scores, _ = (
                    self.predictor.predict(
                        **kw, multimask_output=True,
                    )
                )
                best = int(np.argmax(scores))
                self.maskReady.emit(
                    masks[best], float(scores[best]),
                )
            except Exception as exc:
                self.error.emit(str(exc))

    # ═══════════════════════════════════════════════════════════
    #  MAIN WINDOW
    # ═══════════════════════════════════════════════════════════
    class CaptureApp(QMainWindow):
        """Main application window for SAM capture."""

        def __init__(
            self, model_path, data_dir, border_px,
        ):
            super().__init__()
            self.setWindowTitle(
                "SAM SEG — Film Noir Edition",
            )
            self.setMinimumSize(1100, 720)
            self.setAcceptDrops(True)

            self.predictor = None
            self._worker = None
            self._model_path = model_path
            self._saver = MaskSaver(data_dir, border_px)

            self._cap = None
            self._timer = None
            self._frozen = False

            self._build_ui()
            self.setStyleSheet(STYLESHEET)
            self._check_sam()

            if model_path:
                QTimer.singleShot(
                    200,
                    lambda: self._load_model(model_path),
                )

        def _build_ui(self):
            """Build the left panel, toolbar, canvas."""
            central = QWidget()
            self.setCentralWidget(central)
            root = QHBoxLayout(central)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)

            # left panel
            left = QWidget()
            left.setFixedWidth(270)
            left.setStyleSheet(
                f"background:{PALETTE['panel']};"
                " border-right: 1px solid"
                f" {PALETTE['border']};",
            )
            ll = QVBoxLayout(left)
            ll.setContentsMargins(16, 16, 16, 16)
            ll.setSpacing(12)

            title = QLabel("SAM SEG")
            title.setObjectName("title")
            title.setAlignment(Qt.AlignCenter)
            sub = QLabel(
                "SEGMENT ANYTHING · FILM EDITION",
            )
            sub.setObjectName("subtitle")
            sub.setAlignment(Qt.AlignCenter)
            ll.addWidget(title)
            ll.addWidget(sub)

            sep = QFrame()
            sep.setObjectName("separator")
            sep.setFrameShape(QFrame.HLine)
            ll.addWidget(sep)

            grp_m = QGroupBox("MODELO SAM")
            gm = QVBoxLayout(grp_m)
            self.lbl_model = QLabel("Sin cargar")
            self.lbl_model.setObjectName("status_err")
            self.lbl_model.setWordWrap(True)
            self.pb_model = QProgressBar()
            self.pb_model.setRange(0, 0)
            self.pb_model.hide()
            gm.addWidget(self.lbl_model)
            gm.addWidget(self.pb_model)
            ll.addWidget(grp_m)

            grp_i = QGroupBox("IMAGEN")
            gi = QVBoxLayout(grp_i)
            self.btn_cam = QPushButton(
                "[ INICIAR CAMARA ]",
            )
            self.btn_cam.clicked.connect(
                self._toggle_camera,
            )
            gi.addWidget(self.btn_cam)
            self.btn_open = QPushButton(
                "[ ABRIR IMAGEN ]",
            )
            self.btn_open.setObjectName("primary")
            self.btn_open.clicked.connect(
                self._open_image,
            )
            self.lbl_imginfo = QLabel("\u2014")
            self.lbl_imginfo.setStyleSheet(
                f"color:{PALETTE['text_dim']};"
                " font-size:10px;",
            )
            gi.addWidget(self.btn_open)
            gi.addWidget(self.lbl_imginfo)
            ll.addWidget(grp_i)

            grp_h = QGroupBox("CONTROLES")
            gh = QVBoxLayout(grp_h)
            lbl_help = QLabel(
                "SPACE: capturar frame\n"
                "Click: punto positivo\n"
                "ENTER: guardar\n"
                "ESC: descartar / volver\n"
                "Q / X: salir",
            )
            lbl_help.setStyleSheet(
                f"color:{PALETTE['text_dim']};"
                " font-size:10px;",
            )
            gh.addWidget(lbl_help)
            ll.addWidget(grp_h)
            ll.addStretch()

            # center panel
            center = QWidget()
            cl = QVBoxLayout(center)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(0)

            toolbar = QWidget()
            toolbar.setFixedHeight(46)
            toolbar.setStyleSheet(
                f"background:{PALETTE['bg2']};"
                " border-bottom:1px solid"
                f" {PALETTE['border']};",
            )
            tb = QHBoxLayout(toolbar)
            tb.setContentsMargins(12, 0, 12, 0)
            tb.setSpacing(8)

            self.btn_seg = QPushButton("SEGMENTAR")
            self.btn_seg.setObjectName("primary")
            self.btn_seg.setFixedHeight(32)
            self.btn_seg.clicked.connect(
                self._run_segment,
            )
            self.btn_seg.setEnabled(False)

            self.btn_clr = QPushButton("LIMPIAR")
            self.btn_clr.setFixedHeight(32)
            self.btn_clr.clicked.connect(
                self._clear_prompts,
            )

            self.btn_save = QPushButton("GUARDAR")
            self.btn_save.setFixedHeight(32)
            self.btn_save.clicked.connect(
                self._save_pair,
            )

            self.pb_inf = QProgressBar()
            self.pb_inf.setRange(0, 0)
            self.pb_inf.setFixedWidth(120)
            self.pb_inf.hide()

            tb.addWidget(self.btn_seg)
            tb.addWidget(self.btn_clr)
            tb.addWidget(self.btn_save)
            tb.addStretch()
            tb.addWidget(self.pb_inf)

            self.canvas = ImageCanvas()
            self.canvas.setAcceptDrops(True)
            self.canvas.pointAdded.connect(
                self._on_point_added,
            )

            cl.addWidget(toolbar)
            cl.addWidget(self.canvas)

            root.addWidget(left)
            root.addWidget(center)

            sb = QStatusBar()
            sb.showMessage(
                "Listo. Carga modelo SAM y una imagen.",
            )
            self.setStatusBar(sb)

        def _check_sam(self):
            """Update label for SAM availability."""
            if not SAM_AVAILABLE:
                self.lbl_model.setText(
                    "SAM no instalado",
                )
                self.lbl_model.setObjectName(
                    "status_warn",
                )
            else:
                self.lbl_model.setText(
                    "SAM disponible \u00b7 sin modelo",
                )
                self.lbl_model.setObjectName(
                    "status_warn",
                )

        def _load_model(self, path):
            """Load SAM checkpoint from *path*."""
            if not SAM_AVAILABLE:
                QMessageBox.critical(
                    self, "Error",
                    "segment_anything no instalado.",
                )
                return
            if not os.path.exists(path):
                QMessageBox.critical(
                    self, "Error",
                    f"No encontrado:\n{path}",
                )
                return

            self.lbl_model.setText("Cargando...")
            self.pb_model.show()
            QApplication.processEvents()

            try:
                fname = Path(path).stem.lower()
                if "vit_h" in fname:
                    mtype = "vit_h"
                elif "vit_l" in fname:
                    mtype = "vit_l"
                else:
                    mtype = "vit_b"

                device = "cpu"
                if (
                    SAM_AVAILABLE
                    and torch.cuda.is_available()
                ):
                    device = "cuda"

                sam = sam_model_registry[mtype](
                    checkpoint=path,
                )
                sam.to(device=device)
                self.predictor = SamPredictor(sam)

                short = Path(path).name
                self.lbl_model.setText(
                    f"OK {short}\n"
                    f"({mtype} \u00b7 {device.upper()})",
                )
                self.lbl_model.setObjectName(
                    "status_ok",
                )
                self.statusBar().showMessage(
                    f"Modelo: {short}",
                )
                self._update_seg_btn()
            except Exception as exc:
                self.lbl_model.setText(
                    f"Error: {exc}",
                )
                self.lbl_model.setObjectName(
                    "status_err",
                )
            finally:
                self.pb_model.hide()

        def _open_image(self):
            """Open image via file dialog."""
            path, _ = QFileDialog.getOpenFileName(
                self, "Abrir imagen", "",
                "Imagenes (*.png *.jpg *.jpeg"
                " *.bmp *.tiff *.webp);;"
                "Todos (*)",
            )
            if path:
                self._load_image(path)

        def _load_image(self, path):
            """Load image into canvas."""
            self.canvas.load_image(path)
            img = self.canvas.image
            if img is None:
                return
            h, w = img.shape[:2]
            self.lbl_imginfo.setText(
                f"{Path(path).name}\n{w}x{h} px",
            )
            self.statusBar().showMessage(
                f"Imagen: {Path(path).name}",
            )
            self._update_seg_btn()

        def _update_seg_btn(self):
            """Enable segment button when ready."""
            self.btn_seg.setEnabled(
                self.predictor is not None
                and self.canvas.image is not None,
            )

        def _toggle_camera(self):
            """Start or stop the webcam feed."""
            if self._cap is not None:
                self._stop_camera()
            else:
                self._start_camera()

        def _start_camera(self):
            """Open webcam and start live feed."""
            self._cap = cv2.VideoCapture(0)
            if not self._cap.isOpened():
                QMessageBox.critical(
                    self, "Error",
                    "No se pudo abrir la camara.",
                )
                self._cap = None
                return
            self._frozen = False
            self._timer = QTimer(self)
            self._timer.timeout.connect(
                self._update_frame,
            )
            self._timer.start(33)  # ~30 fps
            self.btn_cam.setText("[ DETENER CAMARA ]")
            self.btn_open.setEnabled(False)
            self.statusBar().showMessage(
                "Camara activa. SPACE para capturar.",
            )
            self._update_seg_btn()

        def _stop_camera(self):
            """Release webcam and stop timer."""
            if self._timer is not None:
                self._timer.stop()
                self._timer = None
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._frozen = False
            self.btn_cam.setText("[ INICIAR CAMARA ]")
            self.btn_open.setEnabled(True)
            self.statusBar().showMessage(
                "Camara detenida.",
            )

        def _update_frame(self):
            """Read one frame from webcam into canvas."""
            if self._frozen or self._cap is None:
                return
            ret, frame = self._cap.read()
            if not ret:
                return
            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB,
            )
            self.canvas._original_image = rgb
            self.canvas._mask = None
            self.canvas._points.clear()
            self.canvas._update_display()

        def _freeze_frame(self):
            """Freeze the current frame for annotation."""
            if self._cap is None:
                return
            if self.canvas.image is None:
                return
            self._frozen = True
            self.statusBar().showMessage(
                "Frame congelado. "
                "Click para anotar, ENTER guarda, "
                "ESC descarta.",
            )
            self._update_seg_btn()

        def _unfreeze(self):
            """Return to live camera feed."""
            self._frozen = False
            self.canvas.clear_prompts()
            self.statusBar().showMessage(
                "Camara activa. SPACE para capturar.",
            )
            self._update_seg_btn()

        def _on_point_added(self, x, y):
            """Handle a new positive point."""
            self.statusBar().showMessage(
                f"Punto en ({x}, {y})",
            )

        def _run_segment(self):
            """Launch SAM inference in background."""
            if (
                self.predictor is None
                or self.canvas.image is None
            ):
                return
            pts = self.canvas.points
            if not pts:
                self.statusBar().showMessage(
                    "Agrega puntos primero.",
                )
                return

            self.btn_seg.setEnabled(False)
            self.pb_inf.show()
            self.statusBar().showMessage(
                "Ejecutando SAM...",
            )

            self._worker = SAMWorker(
                self.predictor,
                self.canvas.image,
                pts,
            )
            self._worker.maskReady.connect(
                self._on_mask_ready,
            )
            self._worker.error.connect(
                self._on_sam_error,
            )
            self._worker.start()

        def _on_mask_ready(self, mask, score):
            """Receive the SAM mask result."""
            self.canvas.set_mask(mask)
            pct = int(score * 100)
            self.statusBar().showMessage(
                f"Mascara lista \u00b7 {pct}%",
            )
            self._finish_inference()

        def _on_sam_error(self, msg):
            """Handle SAM inference errors."""
            QMessageBox.critical(
                self, "Error SAM", msg,
            )
            self.statusBar().showMessage(
                f"Error: {msg}",
            )
            self._finish_inference()

        def _finish_inference(self):
            """Re-enable UI after inference."""
            self.pb_inf.hide()
            self.btn_seg.setEnabled(True)

        def _clear_prompts(self):
            """Discard mask and points."""
            self.canvas.clear_prompts()
            self.statusBar().showMessage("Limpiado.")

        def _save_pair(self):
            """Save current image + mask to disk."""
            mask = self.canvas.mask
            img = self.canvas.image
            if mask is None or img is None:
                QMessageBox.information(
                    self, "Sin mascara",
                    "Genera una mascara primero.",
                )
                return
            try:
                base = self._saver.save(img, mask)
                self.statusBar().showMessage(
                    f"Guardado: {base}",
                )
                if self._cap is not None:
                    self._unfreeze()
            except AssertionError as exc:
                self.statusBar().showMessage(
                    f"Validacion fallo: {exc}",
                )

        def keyPressEvent(self, event):
            """Handle keyboard shortcuts."""
            key = event.key()
            cam_active = self._cap is not None

            if key == Qt.Key_Space:
                if cam_active and not self._frozen:
                    self._freeze_frame()
                elif self._frozen:
                    self._save_pair()
                else:
                    self._save_pair()
            elif key in (Qt.Key_Return, Qt.Key_Enter):
                self._save_pair()
            elif key == Qt.Key_Escape:
                if cam_active and self._frozen:
                    self._unfreeze()
                else:
                    self._clear_prompts()
            elif key in (Qt.Key_Q, Qt.Key_X):
                self._stop_camera()
                self.close()
            else:
                super().keyPressEvent(event)

        def dragEnterEvent(self, event):
            """Accept drag with URLs."""
            if event.mimeData().hasUrls():
                event.acceptProposedAction()

        def dropEvent(self, event):
            """Route dropped files to loader."""
            urls = event.mimeData().urls()
            if not urls:
                return
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.pth', '.pt')):
                self._load_model(path)
            elif path.lower().endswith(
                ('.png', '.jpg', '.jpeg',
                 '.bmp', '.tiff', '.webp'),
            ):
                self._load_image(path)

        def closeEvent(self, event):
            """Release camera on window close."""
            self._stop_camera()
            super().closeEvent(event)


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════
def main() -> None:
    """Parse CLI arguments and launch the application."""
    if not QT_AVAILABLE:
        print(
            "PyQt5 no encontrado. Instala con:\n"
            "    pip install PyQt5"
        )
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="SAM capture — Film Noir Edition",
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Ruta al checkpoint .pth de SAM",
    )
    parser.add_argument(
        "--data", type=str, default="./data",
        help="Directorio raiz de datos",
    )
    parser.add_argument(
        "--border", type=int, default=5,
        help="Ancho del borde en pixeles",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    pal = QPalette()
    pal.setColor(
        QPalette.Window, QColor(PALETTE['bg']),
    )
    pal.setColor(
        QPalette.WindowText, QColor(PALETTE['text']),
    )
    pal.setColor(
        QPalette.Base, QColor(PALETTE['bg2']),
    )
    pal.setColor(
        QPalette.AlternateBase,
        QColor(PALETTE['bg3']),
    )
    pal.setColor(
        QPalette.Text, QColor(PALETTE['text']),
    )
    pal.setColor(
        QPalette.Button, QColor(PALETTE['bg3']),
    )
    pal.setColor(
        QPalette.ButtonText, QColor(PALETTE['text']),
    )
    pal.setColor(
        QPalette.Highlight, QColor(PALETTE['accent']),
    )
    pal.setColor(
        QPalette.HighlightedText,
        QColor(PALETTE['bg']),
    )
    app.setPalette(pal)

    win = CaptureApp(
        model_path=args.model,
        data_dir=args.data,
        border_px=args.border,
    )
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
    