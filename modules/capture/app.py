# [MODULO: modules/capture/app.py | v2.0]
"""Main application window for SAM-based image capture.

Wires together ``ImageCanvas``, ``CameraService``,
``SAMService`` / ``SAMWorker``, and ``MaskSaver``.
Contains no inference, saving, or camera logic itself —
only UI construction and signal routing.
"""

from __future__ import annotations
import os
from pathlib import Path

import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QFileDialog, QVBoxLayout,
    QHBoxLayout, QStatusBar, QGroupBox, QFrame,
    QMessageBox, QProgressBar,
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QPalette

from modules.capture.styles import PALETTE, STYLESHEET
from modules.capture.image_canvas import ImageCanvas
from modules.capture.camera_service import CameraService
from modules.capture.mask_saver import MaskSaver

try:
    from modules.capture.sam_service import (
        SAMService, SAMWorker, SAM_AVAILABLE,
    )
except ImportError:
    SAM_AVAILABLE = False


class CaptureApp(QMainWindow):
    """Orchestrator window for capture workflow.

    Keyboard shortcuts:
        Space       — freeze frame (camera) or save
        Enter       — save image + mask
        Escape      — discard / unfreeze
        q / x       — quit

    Args:
        model_path: Path to SAM ``.pth`` checkpoint.
        data_dir: Root directory for saved pairs.
        border_px: Morphological kernel size.
    """

    def __init__(
        self,
        model_path: str,
        data_dir: str = "./data",
        border_px: int = 5,
    ) -> None:
        super().__init__()
        self.setWindowTitle(
            "SAM SEG \u2014 Film Noir Edition",
        )
        self.setMinimumSize(1100, 720)
        self.setAcceptDrops(True)

        self._sam_service: SAMService | None = None
        self._worker: SAMWorker | None = None
        self._model_path = model_path
        self._frozen = False

        self._saver = MaskSaver(data_dir, border_px)
        self._cam = CameraService()

        self._build_ui()
        self.setStyleSheet(STYLESHEET)
        self._apply_dark_palette()

        self._cam.frame_ready.connect(
            self._on_camera_frame,
        )
        self._cam.error_occurred.connect(
            self._on_camera_error,
        )

        self._check_sam()
        if model_path and os.path.exists(model_path):
            QTimer.singleShot(
                200,
                lambda: self._load_model(model_path),
            )

    # ── UI construction ────────────────────────────────────

    def _build_ui(self) -> None:
        """Assemble left panel, toolbar, and canvas."""
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_left_panel())
        root.addWidget(self._build_center_panel())

        status = QStatusBar()
        status.showMessage(
            "Listo. Carga modelo SAM e inicia camara.",
        )
        self.setStatusBar(status)

    def _build_left_panel(self) -> QWidget:
        """Build the left control panel."""
        left = QWidget()
        left.setFixedWidth(270)
        left.setStyleSheet(
            f"background:{PALETTE['panel']};"
            " border-right: 1px solid"
            f" {PALETTE['border']};",
        )
        layout = QVBoxLayout(left)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel("SAM SEG")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignCenter)
        sub = QLabel(
            "SEGMENT ANYTHING \u00b7 FILM EDITION",
        )
        sub.setObjectName("subtitle")
        sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        layout.addWidget(sub)

        sep = QFrame()
        sep.setObjectName("separator")
        sep.setFrameShape(QFrame.HLine)
        layout.addWidget(sep)

        layout.addWidget(self._grp_model())
        layout.addWidget(self._grp_source())
        layout.addWidget(self._grp_controls())
        layout.addStretch()
        return left

    def _grp_model(self) -> QGroupBox:
        """Model status group."""
        grp = QGroupBox("MODELO SAM")
        lay = QVBoxLayout(grp)
        self.lbl_model = QLabel("Sin cargar")
        self.lbl_model.setObjectName("status_err")
        self.lbl_model.setWordWrap(True)
        self.pb_model = QProgressBar()
        self.pb_model.setRange(0, 0)
        self.pb_model.hide()
        lay.addWidget(self.lbl_model)
        lay.addWidget(self.pb_model)
        return grp

    def _grp_source(self) -> QGroupBox:
        """Image source group (camera + file)."""
        grp = QGroupBox("IMAGEN")
        lay = QVBoxLayout(grp)
        self.btn_cam = QPushButton(
            "[ INICIAR CAMARA ]",
        )
        self.btn_cam.clicked.connect(
            self._toggle_camera,
        )
        self.btn_open = QPushButton("[ ABRIR IMAGEN ]")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self._open_image)
        self.lbl_imginfo = QLabel("\u2014")
        self.lbl_imginfo.setStyleSheet(
            f"color:{PALETTE['text_dim']};"
            " font-size:10px;",
        )
        lay.addWidget(self.btn_cam)
        lay.addWidget(self.btn_open)
        lay.addWidget(self.lbl_imginfo)
        return grp

    def _grp_controls(self) -> QGroupBox:
        """Keyboard help group."""
        grp = QGroupBox("CONTROLES")
        lay = QVBoxLayout(grp)
        lbl = QLabel(
            "SPACE: capturar frame\n"
            "Click: punto positivo\n"
            "ENTER: guardar\n"
            "ESC: descartar / volver\n"
            "Q / X: salir",
        )
        lbl.setStyleSheet(
            f"color:{PALETTE['text_dim']};"
            " font-size:10px;",
        )
        lay.addWidget(lbl)
        return grp

    def _build_center_panel(self) -> QWidget:
        """Build toolbar + canvas area."""
        center = QWidget()
        lay = QVBoxLayout(center)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        toolbar = QWidget()
        toolbar.setFixedHeight(46)
        toolbar.setStyleSheet(
            f"background:{PALETTE['bg_secondary']};"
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
        self.btn_save.clicked.connect(self._save_pair)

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
        self.canvas.point_added.connect(
            self._on_point_added,
        )

        lay.addWidget(toolbar)
        lay.addWidget(self.canvas)
        return center

    def _apply_dark_palette(self) -> None:
        """Set a Fusion dark palette on the app."""
        app = QApplication.instance()
        if app is None:
            return
        app.setStyle("Fusion")
        pal = QPalette()
        pal.setColor(
            QPalette.Window,
            QColor(PALETTE["bg_main"]),
        )
        pal.setColor(
            QPalette.WindowText,
            QColor(PALETTE["text_main"]),
        )
        pal.setColor(
            QPalette.Base,
            QColor(PALETTE["bg_secondary"]),
        )
        pal.setColor(
            QPalette.Text,
            QColor(PALETTE["text_main"]),
        )
        pal.setColor(
            QPalette.Button,
            QColor(PALETTE["bg_tertiary"]),
        )
        pal.setColor(
            QPalette.ButtonText,
            QColor(PALETTE["text_main"]),
        )
        pal.setColor(
            QPalette.Highlight,
            QColor(PALETTE["accent_amber"]),
        )
        pal.setColor(
            QPalette.HighlightedText,
            QColor(PALETTE["bg_main"]),
        )
        app.setPalette(pal)

    # ── SAM check / load ───────────────────────────────────

    def _check_sam(self) -> None:
        """Update model label for SAM availability."""
        if not SAM_AVAILABLE:
            self.lbl_model.setText(
                "SAM no instalado",
            )
            self.lbl_model.setObjectName("status_warn")
        else:
            self.lbl_model.setText(
                "SAM disponible \u00b7 sin modelo",
            )
            self.lbl_model.setObjectName("status_warn")

    def _load_model(self, path: str) -> None:
        """Load a SAM checkpoint from *path*."""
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
            import torch  # pylint: disable=import-outside-toplevel
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
            self._sam_service = SAMService(
                path, device=device,
            )
            short = Path(path).name
            mtype = self._sam_service.model_type
            self.lbl_model.setText(
                f"OK {short}\n"
                f"({mtype} \u00b7 {device.upper()})",
            )
            self.lbl_model.setObjectName("status_ok")
            self.statusBar().showMessage(
                f"Modelo: {short}",
            )
            self._update_seg_btn()
        except Exception as exc:  # pylint: disable=broad-except
            self.lbl_model.setText(f"Error: {exc}")
            self.lbl_model.setObjectName("status_err")
        finally:
            self.pb_model.hide()

    # ── camera ─────────────────────────────────────────────

    def _toggle_camera(self) -> None:
        """Start or stop the webcam feed."""
        if self._cam.is_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self) -> None:
        """Open webcam and begin live feed."""
        self._frozen = False
        self._cam.start()
        if not self._cam.is_active:
            return
        self.btn_cam.setText("[ DETENER CAMARA ]")
        self.btn_open.setEnabled(False)
        self.statusBar().showMessage(
            "Camara activa. SPACE para capturar.",
        )

    def _stop_camera(self) -> None:
        """Release webcam."""
        self._cam.stop()
        self._frozen = False
        self.btn_cam.setText("[ INICIAR CAMARA ]")
        self.btn_open.setEnabled(True)
        self.statusBar().showMessage(
            "Camara detenida.",
        )

    def _on_camera_frame(
        self, frame: np.ndarray,
    ) -> None:
        """Receive a live frame from CameraService."""
        if self._frozen:
            return
        self.canvas.set_image_from_array(frame)
        h, w = frame.shape[:2]
        self.lbl_imginfo.setText(
            f"CAM LIVE\n{w}x{h} px",
        )
        self._update_seg_btn()

    def _on_camera_error(self, msg: str) -> None:
        """Handle camera hardware errors."""
        self.statusBar().showMessage(
            f"Error camara: {msg}",
        )
        self._stop_camera()

    # ── image loading ──────────────────────────────────────

    def _open_image(self) -> None:
        """Open image via file dialog."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir imagen", "",
            "Imagenes (*.png *.jpg *.jpeg"
            " *.bmp *.tiff *.webp);;"
            "Todos (*)",
        )
        if path:
            self.canvas.load_image(path)
            img = self.canvas.image
            if img is not None:
                h, w = img.shape[:2]
                self.lbl_imginfo.setText(
                    f"{Path(path).name}\n{w}x{h} px",
                )
            self._update_seg_btn()

    # ── segment ────────────────────────────────────────────

    def _update_seg_btn(self) -> None:
        """Enable segment button when ready."""
        self.btn_seg.setEnabled(
            self._sam_service is not None
            and self.canvas.image is not None,
        )

    def _on_point_added(self, x: int, y: int) -> None:
        """Handle a new positive point."""
        self.statusBar().showMessage(
            f"Punto en ({x}, {y})",
        )

    def _run_segment(self) -> None:
        """Launch SAM inference in background."""
        if (
            self._sam_service is None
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

        labels = [1] * len(pts)
        self._worker = SAMWorker(
            self._sam_service,
            self.canvas.image,
            pts,
            labels,
        )
        self._worker.mask_ready.connect(
            self._on_mask_ready,
        )
        self._worker.error_occurred.connect(
            self._on_sam_error,
        )
        self._worker.start()

    def _on_mask_ready(
        self, mask: np.ndarray, score: float,
    ) -> None:
        """Receive SAM mask result."""
        self.canvas.set_mask(mask)
        pct = int(score * 100)
        self.statusBar().showMessage(
            f"Mascara lista \u00b7 {pct}%",
        )
        self._finish_inference()

    def _on_sam_error(self, msg: str) -> None:
        """Handle SAM inference errors."""
        QMessageBox.critical(
            self, "Error SAM", msg,
        )
        self.statusBar().showMessage(
            f"Error: {msg}",
        )
        self._finish_inference()

    def _finish_inference(self) -> None:
        """Re-enable UI after inference."""
        self.pb_inf.hide()
        self.btn_seg.setEnabled(True)

    # ── save / clear ───────────────────────────────────────

    def _clear_prompts(self) -> None:
        """Discard mask and points."""
        self.canvas.clear_prompts()
        self.statusBar().showMessage("Limpiado.")

    def _save_pair(self) -> None:
        """Save current image + mask via MaskSaver."""
        mask = self.canvas.mask
        img = self.canvas.image
        if mask is None or img is None:
            QMessageBox.information(
                self, "Sin mascara",
                "Genera una mascara primero.",
            )
            return
        try:
            num = self._saver.save(img, mask)
            self.statusBar().showMessage(
                f"Guardado: img_{num:03d}",
            )
            if self._cam.is_active:
                self._unfreeze()
        except AssertionError as exc:
            self.statusBar().showMessage(
                f"Validacion fallo: {exc}",
            )

    def _freeze_frame(self) -> None:
        """Freeze current camera frame for annotation."""
        if not self._cam.is_active:
            return
        if self.canvas.image is None:
            return
        self._frozen = True
        self.statusBar().showMessage(
            "Frame congelado. Click para anotar, "
            "ENTER guarda, ESC descarta.",
        )
        self._update_seg_btn()

    def _unfreeze(self) -> None:
        """Return to live camera feed."""
        self._frozen = False
        self.canvas.clear_prompts()
        self.statusBar().showMessage(
            "Camara activa. SPACE para capturar.",
        )
        self._update_seg_btn()

    # ── keyboard ───────────────────────────────────────────

    def keyPressEvent(self, event) -> None:
        """Handle keyboard shortcuts."""
        key = event.key()
        cam_on = self._cam.is_active

        if key == Qt.Key_Space:
            if cam_on and not self._frozen:
                self._freeze_frame()
            else:
                self._save_pair()
        elif key in (Qt.Key_Return, Qt.Key_Enter):
            self._save_pair()
        elif key == Qt.Key_Escape:
            if cam_on and self._frozen:
                self._unfreeze()
            else:
                self._clear_prompts()
        elif key in (Qt.Key_Q, Qt.Key_X):
            self._stop_camera()
            self.close()
        else:
            super().keyPressEvent(event)

    # ── drag & drop ────────────────────────────────────────

    def dragEnterEvent(self, event) -> None:
        """Accept drag with URLs."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        """Route dropped files to model or image."""
        urls = event.mimeData().urls()
        if not urls:
            return
        path = urls[0].toLocalFile()
        if path.lower().endswith((".pth", ".pt")):
            self._load_model(path)
        elif path.lower().endswith(
            (".png", ".jpg", ".jpeg",
             ".bmp", ".tiff", ".webp"),
        ):
            self.canvas.load_image(path)
            self._update_seg_btn()

    def closeEvent(self, event) -> None:
        """Release camera on window close."""
        self._stop_camera()
        super().closeEvent(event)
