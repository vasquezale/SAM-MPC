"""CaptureApp — ventana principal de captura con SAM."""
import sys
from typing import Optional
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QStatusBar,
    QFileDialog, QMessageBox, QProgressBar,
    QGroupBox, QComboBox, QSlider, QCheckBox,
    QFrame, QApplication
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPalette, QColor

from modules.common.camera_service import CameraService
from modules.capture.sam_service import SAMService, SAMWorker, SAM_AVAILABLE
from modules.capture.image_canvas import ImageCanvas
from modules.capture.mask_saver import MaskSaver
from modules.capture.styles import PALETTE, STYLESHEET


class CaptureApp(QMainWindow):
    """
    Orquestador principal de la aplicación.

    Gestiona la UI, la conexión entre servicios (SAM, Cámara)
    y el flujo de trabajo: Captura -> Segmentación -> Guardado.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        data_dir: str = "./data",
        border_px: int = 5
    ):
        """Inicializa la ventana y los servicios."""
        super().__init__()
        self.setWindowTitle("SAM SEG — Film Noir Edition")
        self.setMinimumSize(1100, 720)
        self.setAcceptDrops(True)

        # Servicios y estado
        self.service: Optional[SAMService] = None
        self.cam_svc: Optional[CameraService] = None
        self._worker: Optional[SAMWorker] = None
        self._score: float = 0.0
        self._model_path = model_path
        self._auto_segment = False
        self._mask_saver = MaskSaver(
            data_dir=data_dir,
            border_px=border_px
        )

        self._build_ui()
        self.setStyleSheet(STYLESHEET)
        self._check_sam_installation()

        self.cam_svc = CameraService()
        self.cam_svc.frame_ready.connect(self._on_camera_frame)
        self.cam_svc.error_occurred.connect(self._on_camera_error)

        if model_path:
            QTimer.singleShot(200, lambda: self._load_model(model_path))

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        """Construye la disposición jerárquica de widgets."""
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_left_panel())
        root.addWidget(self._build_center_panel())

        sb = QStatusBar()
        sb.showMessage("Listo. Carga un modelo SAM y una imagen.")
        self.setStatusBar(sb)

    def _build_left_panel(self) -> QWidget:
        """Construye el panel de control izquierdo."""
        left = QWidget()
        left.setFixedWidth(270)
        left.setStyleSheet(
            f"background:{PALETTE['panel']};"
            f"border-right: 1px solid {PALETTE['border']};"
        )
        lv = QVBoxLayout(left)
        lv.setContentsMargins(16, 16, 16, 16)
        lv.setSpacing(12)

        title = QLabel("SAM SEG")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignCenter)
        sub = QLabel("SEGMENT ANYTHING · FILM EDITION")
        sub.setObjectName("subtitle")
        sub.setAlignment(Qt.AlignCenter)
        lv.addWidget(title)
        lv.addWidget(sub)

        sep = QFrame()
        sep.setObjectName("separator")
        sep.setFrameShape(QFrame.HLine)
        lv.addWidget(sep)

        lv.addWidget(self._build_model_group())
        lv.addWidget(self._build_image_group())
        lv.addWidget(self._build_mode_group())
        lv.addWidget(self._build_vis_group())
        lv.addWidget(self._build_score_group())
        lv.addStretch()
        return left

    def _build_model_group(self) -> QGroupBox:
        """Panel de carga del modelo SAM."""
        grp = QGroupBox("MODELO SAM")
        lay = QVBoxLayout(grp)
        self.lbl_model = QLabel("Sin cargar")
        self.lbl_model.setObjectName("status_err")
        self.lbl_model.setWordWrap(True)
        self.btn_load_model = QPushButton("[ CARGAR MODELO ]")
        self.btn_load_model.clicked.connect(self._browse_model)
        self.pb_model = QProgressBar()
        self.pb_model.setRange(0, 0)
        self.pb_model.hide()
        lay.addWidget(self.lbl_model)
        lay.addWidget(self.btn_load_model)
        lay.addWidget(self.pb_model)
        return grp

    def _build_image_group(self) -> QGroupBox:
        """Panel de fuente de imagen."""
        grp = QGroupBox("FUENTE DE IMAGEN")
        lay = QVBoxLayout(grp)
        self.btn_open = QPushButton("[ ABRIR ARCHIVO ]")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self._open_image)
        self.btn_camera = QPushButton("[ \U0001f4f7 INICIAR CÁMARA ]")
        self.btn_camera.clicked.connect(self._toggle_camera)
        self.lbl_imginfo = QLabel("—")
        self.lbl_imginfo.setStyleSheet(
            f"color:{PALETTE['text_dim']}; font-size:10px;"
        )
        lay.addWidget(self.btn_open)
        lay.addWidget(self.btn_camera)
        lay.addWidget(self.lbl_imginfo)
        return grp

    def _build_mode_group(self) -> QGroupBox:
        """Panel de modo de selección."""
        grp = QGroupBox("MODO DE SELECCIÓN")
        lay = QVBoxLayout(grp)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems([
            "\u2795  Punto positivo",
            "\u2796  Punto negativo",
            "\u25ad   Bounding box",
            "\u2716   Área a ignorar (128)",
        ])
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        self.chk_auto = QCheckBox("Segmentar al agregar punto")
        self.chk_auto.stateChanged.connect(
            lambda s: setattr(self, '_auto_segment', bool(s))
        )
        lay.addWidget(self.combo_mode)
        lay.addWidget(self.chk_auto)
        return grp

    def _build_vis_group(self) -> QGroupBox:
        """Panel de opciones de visualización."""
        grp = QGroupBox("VISUALIZACIÓN")
        lay = QVBoxLayout(grp)
        self.chk_mask = QCheckBox("Mostrar máscara")
        self.chk_mask.setChecked(True)
        self.chk_mask.stateChanged.connect(self._on_vis_changed)
        self.chk_points = QCheckBox("Mostrar puntos")
        self.chk_points.setChecked(True)
        self.chk_points.stateChanged.connect(self._on_vis_changed)
        lbl_alpha = QLabel("Opacidad máscara")
        self.sld_alpha = QSlider(Qt.Horizontal)
        self.sld_alpha.setRange(0, 100)
        self.sld_alpha.setValue(45)
        self.sld_alpha.valueChanged.connect(self._on_alpha_changed)
        lay.addWidget(self.chk_mask)
        lay.addWidget(self.chk_points)
        lay.addWidget(lbl_alpha)
        lay.addWidget(self.sld_alpha)
        return grp

    def _build_score_group(self) -> QGroupBox:
        """Panel de confianza SAM."""
        grp = QGroupBox("CONFIANZA")
        lay = QVBoxLayout(grp)
        self.lbl_score = QLabel("—")
        self.lbl_score.setAlignment(Qt.AlignCenter)
        self.lbl_score.setStyleSheet(
            f"font-size:22px; color:{PALETTE['accent_amber']};"
            "letter-spacing:3px;"
        )
        lay.addWidget(self.lbl_score)
        return grp

    def _build_center_panel(self) -> QWidget:
        """Construye el panel central con toolbar y canvas."""
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)

        toolbar = QWidget()
        toolbar.setFixedHeight(46)
        toolbar.setStyleSheet(
            f"background:{PALETTE['bg_secondary']};"
            f"border-bottom:1px solid {PALETTE['border']};"
        )
        tl = QHBoxLayout(toolbar)
        tl.setContentsMargins(12, 0, 12, 0)
        tl.setSpacing(8)

        self.btn_segment = QPushButton("\u26a1  SEGMENTAR")
        self.btn_segment.setObjectName("primary")
        self.btn_segment.setFixedHeight(32)
        self.btn_segment.clicked.connect(self._run_segment)
        self.btn_segment.setEnabled(False)

        self.btn_clear = QPushButton("\u2715  LIMPIAR")
        self.btn_clear.setFixedHeight(32)
        self.btn_clear.clicked.connect(self._clear_prompts)

        self.btn_save = QPushButton("\U0001f4be  GUARDAR")
        self.btn_save.setFixedHeight(32)
        self.btn_save.clicked.connect(self._save_mask)

        self.pb_inference = QProgressBar()
        self.pb_inference.setRange(0, 0)
        self.pb_inference.setFixedWidth(120)
        self.pb_inference.hide()

        tl.addWidget(self.btn_segment)
        tl.addWidget(self.btn_clear)
        tl.addWidget(self.btn_save)
        tl.addStretch()
        tl.addWidget(self.pb_inference)

        self.canvas = ImageCanvas()
        self.canvas.setAcceptDrops(True)
        self.canvas.pointAdded.connect(self._on_point_added)
        self.canvas.boxDrawn.connect(self._on_box_drawn)

        cv.addWidget(toolbar)
        cv.addWidget(self.canvas)
        return center

    # ── SAM check ─────────────────────────────────────────────────────────────
    def _check_sam_installation(self):
        """Informa al usuario si SAM está disponible."""
        if not SAM_AVAILABLE:
            self.lbl_model.setText("\u26a0 SAM no instalado")
            self.lbl_model.setObjectName("status_warn")
        else:
            self.lbl_model.setText("SAM disponible \u00b7 sin modelo")
            self.lbl_model.setObjectName("status_warn")

    # ── Modelo ────────────────────────────────────────────────────────────────
    def _browse_model(self):
        """Abre diálogo para seleccionar checkpoint .pth."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar checkpoint SAM", "",
            "PyTorch (*.pth *.pt);;Todos (*)"
        )
        if path:
            self._load_model(path)

    def _load_model(self, path: str):
        """Inicializa el SAMService con el checkpoint indicado."""
        if not SAM_AVAILABLE:
            return
        self.lbl_model.setText("Cargando modelo\u2026")
        self.btn_load_model.setEnabled(False)
        self.pb_model.show()
        QApplication.processEvents()
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.service = SAMService(path, device=device)
            short_name = Path(path).name
            self.lbl_model.setText(
                f"\u2713 {short_name}\n({device.upper()})"
            )
            self.lbl_model.setObjectName("status_ok")
            self._update_ui_state()
        except Exception as ex:  # pylint: disable=broad-except
            self.lbl_model.setText(f"Error: {ex}")
            self.lbl_model.setObjectName("status_err")
        finally:
            self.pb_model.hide()
            self.btn_load_model.setEnabled(True)

    # ── Cámara ────────────────────────────────────────────────────────────────
    def _toggle_camera(self):
        """Inicia o detiene el stream de video."""
        if self.cam_svc.is_active:
            self.cam_svc.stop()
            self.btn_camera.setText("[ \U0001f4f7 INICIAR CÁMARA ]")
            self.btn_open.setEnabled(True)
            self.statusBar().showMessage("Cámara detenida.")
            self._update_ui_state()
        else:
            self.cam_svc.start()
            self.btn_camera.setText("[ \u23f9 DETENER / CAPTURAR ]")
            self.btn_open.setEnabled(False)
            self.statusBar().showMessage("Cámara activa.")

    def _on_camera_frame(self, frame: np.ndarray):
        """Recibe frames desde CameraService."""
        self.canvas.set_image_from_array(frame)
        h, w = frame.shape[:2]
        self.lbl_imginfo.setText(f"CAM LIVE\n{w}\u00d7{h} px")

    def _on_camera_error(self, msg: str):
        """Manejo de errores de hardware de cámara."""
        self.statusBar().showMessage(f"Error cámara: {msg}")
        self.cam_svc.stop()
        self.btn_camera.setText("[ \U0001f4f7 INICIAR CÁMARA ]")
        self.btn_open.setEnabled(True)

    # ── Imagen ────────────────────────────────────────────────────────────────
    def _open_image(self):
        """Abre diálogo para cargar imagen estática."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir imagen", "",
            "Imágenes (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;Todos (*)"
        )
        if path:
            self._load_image(path)

    def _load_image(self, path: str):
        """Carga la imagen al canvas y actualiza metadata."""
        self.canvas.load_image(path)
        img = self.canvas.image
        h, w = img.shape[:2]
        self.lbl_imginfo.setText(f"{Path(path).name}\n{w}\u00d7{h} px")
        self._update_ui_state()

    def _update_ui_state(self):
        """Habilita botones según estado de carga."""
        has_reqs = (
            self.service is not None
            and self.canvas.image is not None
        )
        self.btn_segment.setEnabled(has_reqs)

    # ── Interacción ───────────────────────────────────────────────────────────
    def _on_mode_changed(self, idx: int):
        """Cambia el modo del canvas."""
        modes = ["point", "negpoint", "box", "ignore"]
        self.canvas.set_mode(modes[idx])

    def _on_point_added(self, x, y, positive):
        """Callback de clic en canvas."""
        if self._auto_segment:
            self._run_segment()

    def _on_box_drawn(self, x1, y1, x2, y2):
        """Callback de bounding box en canvas."""
        if self._auto_segment:
            self._run_segment()

    # ── Segmentación ──────────────────────────────────────────────────────────
    def _run_segment(self):
        """Lanza SAMWorker en hilo secundario."""
        if self.service is None or self.canvas.image is None:
            return
        pos, neg = self.canvas.points
        if not pos and not neg and self.canvas.box is None:
            return
        self.btn_segment.setEnabled(False)
        self.pb_inference.show()
        data = {
            'image':   self.canvas.image,
            'pos_pts': pos,
            'neg_pts': neg,
            'box':     self.canvas.box
        }
        self._worker = SAMWorker(self.service, data)
        self._worker.mask_ready.connect(self._on_mask_ready)
        self._worker.error_occurred.connect(self._on_sam_error)
        self._worker.start()

    def _on_mask_ready(self, mask: np.ndarray, score: float):
        """Recibe máscara calculada desde SAMWorker."""
        self.canvas.set_mask(mask)
        self._score = score
        pct = int(score * 100)
        self.lbl_score.setText(f"{pct}%")
        if pct > 80:
            color = PALETTE['green_ok']
        elif pct > 50:
            color = PALETTE['accent_amber']
        else:
            color = PALETTE['accent_red']
        self.lbl_score.setStyleSheet(
            f"font-size:28px; color:{color}; letter-spacing:3px;"
        )
        self.pb_inference.hide()
        self.btn_segment.setEnabled(True)

    def _on_sam_error(self, msg: str):
        """Maneja errores de inferencia SAM."""
        QMessageBox.critical(self, "Error SAM", msg)
        self.pb_inference.hide()
        self.btn_segment.setEnabled(True)

    # ── Guardado ──────────────────────────────────────────────────────────────
    def _save_mask(self):
        """Guarda imagen + máscara usando MaskSaver (FR-2)."""
        mask = self.canvas.mask
        img = self.canvas.image
        if mask is None or img is None:
            QMessageBox.information(
                self, "Sin datos",
                "Genera una máscara antes de guardar."
            )
            return
        try:
            num = self._mask_saver.save(img, mask)
            self.statusBar().showMessage(f"Guardado: img_{num:03d}.png")
        except Exception as ex:  # pylint: disable=broad-except
            QMessageBox.critical(self, "Error guardando", str(ex))

    def _export_mask(self):
        """Exporta la máscara a una ruta elegida por el usuario."""
        mask = self.canvas.mask
        if mask is None:
            QMessageBox.information(
                self, "Sin máscara", "Primero genera una máscara."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar máscara", "mascara.png", "PNG (*.png)"
        )
        if path:
            final_mask = (mask * 255).astype(np.uint8)
            Image.fromarray(final_mask).save(path)
            self.statusBar().showMessage(f"Máscara exportada: {path}")

    # ── Visualización ─────────────────────────────────────────────────────────
    def _clear_prompts(self):
        """Limpia anotaciones y máscara."""
        self.canvas.clear_prompts()
        self.lbl_score.setText("—")
        self.lbl_score.setStyleSheet(
            f"font-size:22px; color:{PALETTE['accent_amber']};"
            "letter-spacing:3px;"
        )

    def _on_vis_changed(self):
        """Toggle de capas visuales."""
        self.canvas.show_mask = self.chk_mask.isChecked()
        self.canvas.show_points = self.chk_points.isChecked()
        if self.canvas.image is not None:
            self.canvas._update_display()  # pylint: disable=protected-access

    def _on_alpha_changed(self, val: int):
        """Ajusta opacidad de la máscara."""
        self.canvas.mask_alpha = val / 100.0
        if self.canvas.mask is not None:
            self.canvas._update_display()  # pylint: disable=protected-access

    # ── Drag & Drop ───────────────────────────────────────────────────────────
    def dragEnterEvent(self, event):
        """Acepta archivos arrastrados a la ventana."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Carga modelo o imagen según extensión."""
        urls = event.mimeData().urls()
        if not urls:
            return
        path = urls[0].toLocalFile()
        if path.lower().endswith(('.pth', '.pt')):
            self._load_model(path)
        elif path.lower().endswith(
            ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')
        ):
            self._load_image(path)
