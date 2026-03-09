# [MODULO: modules/capture/capture_gui_modular.py | v2.0]
import sys
import os
import argparse
import numpy as np
import torch
from pathlib import Path
from PIL import Image
import cv2

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QComboBox, QSlider,
    QCheckBox, QStatusBar, QGroupBox, QSizePolicy, QFrame,
    QMessageBox, QProgressBar
)
from PyQt5.QtCore import Qt, QTimer, QPoint, QRect
from PyQt5.QtGui import QColor, QPalette

from modules.capture.styles import PALETTE, STYLESHEET
from modules.capture.image_canvas import ImageCanvas
from modules.common.camera_service import CameraService
from modules.capture.sam_service import SAMService, SAMWorker

# ── SAM ───────────────────────────────────────────────────────────────────────
SAM_AVAILABLE = False
try:
    import torch
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    pass

# Version_1.7 (Exact Logic from Fabian)
# Author: Fabian (code-assisted by Gemini)

class CaptureApp(QMainWindow):
    """
    Orquestador principal de la aplicación.
    Gestiona la composición de la UI, la conexión entre servicios (SAM, Cámara)
    y el flujo de trabajo del usuario (Captura -> Segmentación -> Exportación).
    """

    def __init__(self, model_path: str | None = None, data_dir: str = "./data", border_px: int = 5):
        super().__init__()
        self.setWindowTitle("SAM SEG — Film Noir Edition")
        self.setMinimumSize(1100, 720)
        self.setAcceptDrops(True)

        # Servicios y estado
        self.service:   SAMService    | None = None
        self.cam_svc:   CameraService | None = None
        self._worker:   SAMWorker     | None = None
        self._score:    float = 0.0
        self._model_path = model_path
        self._auto_segment = False
        self._data_dir = data_dir
        self._border_px = border_px

        self._build_ui()
        self.setStyleSheet(STYLESHEET)
        self._apply_dark_palette()
        self._check_sam_installation()

        # Inicialización del servicio de cámara
        self.cam_svc = CameraService()
        self.cam_svc.frame_ready.connect(self._on_camera_frame)
        self.cam_svc.error_occurred.connect(self._on_camera_error)

        # Cargar modelo inicial si se pasó por argumento
        if model_path and os.path.exists(model_path):
            QTimer.singleShot(200, lambda: self._load_model(model_path))

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- Panel de Control (Izquierdo) ---
        left = QWidget()
        left.setFixedWidth(270)
        left.setStyleSheet(f"background:{PALETTE['panel']}; border-right: 1px solid {PALETTE['border']};")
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

        sep = QFrame(); sep.setObjectName("separator"); sep.setFrameShape(QFrame.HLine)
        lv.addWidget(sep)

        # Secciones del Panel
        lv.addWidget(self._grp_model())
        lv.addWidget(self._grp_source())
        lv.addWidget(self._grp_interaction())
        lv.addWidget(self._grp_visualization())
        lv.addWidget(self._grp_score())
        lv.addStretch()

        # --- Panel Central ---
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)

        toolbar = QWidget()
        toolbar.setFixedHeight(46)
        toolbar.setStyleSheet(f"background:{PALETTE['bg_secondary']}; border-bottom:1px solid {PALETTE['border']};")
        tl = QHBoxLayout(toolbar)
        tl.setContentsMargins(12, 0, 12, 0)
        tl.setSpacing(8)

        self.btn_segment = QPushButton("⚡  SEGMENTAR")
        self.btn_segment.setObjectName("primary")
        self.btn_segment.setFixedHeight(32)
        self.btn_segment.clicked.connect(self._run_segment)
        self.btn_segment.setEnabled(False)

        self.btn_clear = QPushButton("✕  LIMPIAR")
        self.btn_clear.setFixedHeight(32)
        self.btn_clear.clicked.connect(self._clear_prompts)

        self.btn_export_mask = QPushButton("↯  EXPORTAR MÁSCARA")
        self.btn_export_mask.setFixedHeight(32)
        self.btn_export_mask.clicked.connect(self._export_mask)

        self.pb_inference = QProgressBar()
        self.pb_inference.setRange(0,0)
        self.pb_inference.setFixedWidth(120)
        self.pb_inference.hide()

        tl.addWidget(self.btn_segment)
        tl.addWidget(self.btn_clear)
        tl.addWidget(self.btn_export_mask)
        tl.addStretch()
        tl.addWidget(self.pb_inference)

        self.canvas = ImageCanvas()
        self.canvas.pointAdded.connect(self._on_point_added)
        self.canvas.boxDrawn.connect(self._on_box_drawn)

        cv.addWidget(toolbar)
        cv.addWidget(self.canvas)

        root.addWidget(left)
        root.addWidget(center)

        sb = QStatusBar()
        sb.showMessage("Listo. Carga un modelo SAM y una imagen para comenzar.")
        self.setStatusBar(sb)

    def _grp_model(self):
        grp = QGroupBox("MODELO SAM")
        lay = QVBoxLayout(grp)
        self.lbl_model = QLabel("Sin cargar")
        self.lbl_model.setObjectName("status_err")
        self.lbl_model.setWordWrap(True)
        self.btn_load_model = QPushButton("[ CARGAR MODELO ]")
        self.btn_load_model.clicked.connect(self._browse_model)
        self.pb_model = QProgressBar()
        self.pb_model.setRange(0,0)
        self.pb_model.hide()
        lay.addWidget(self.lbl_model)
        lay.addWidget(self.btn_load_model)
        lay.addWidget(self.pb_model)
        return grp

    def _grp_source(self):
        grp = QGroupBox("FUENTE DE IMAGEN")
        lay = QVBoxLayout(grp)
        self.btn_open = QPushButton("[ ABRIR ARCHIVO ]")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self._open_image)
        self.btn_camera = QPushButton("[ 📷 INICIAR CÁMARA ]")
        self.btn_camera.clicked.connect(self._toggle_camera)
        self.lbl_imginfo = QLabel("—")
        self.lbl_imginfo.setStyleSheet(f"color:{PALETTE['text_dim']}; font-size:10px;")
        lay.addWidget(self.btn_open)
        lay.addWidget(self.btn_camera)
        lay.addWidget(self.lbl_imginfo)
        return grp

    def _grp_interaction(self):
        grp = QGroupBox("MODO DE SELECCIÓN")
        lay = QVBoxLayout(grp)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["➕  Punto positivo", "➖  Punto negativo", "▭   Bounding box", "✖   Área a ignorar (128)"])
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        lay.addWidget(self.combo_mode)
        self.chk_auto = QCheckBox("Segmentar al agregar punto")
        self.chk_auto.stateChanged.connect(lambda s: setattr(self, '_auto_segment', bool(s)))
        lay.addWidget(self.chk_auto)
        return grp

    def _grp_visualization(self):
        grp = QGroupBox("VISUALIZACIÓN")
        lay = QVBoxLayout(grp)
        self.chk_mask = QCheckBox("Mostrar máscara")
        self.chk_mask.setChecked(True)
        self.chk_mask.stateChanged.connect(self._on_vis_changed)
        self.chk_points = QCheckBox("Mostrar puntos")
        self.chk_points.setChecked(True)
        self.chk_points.stateChanged.connect(self._on_vis_changed)
        self.sld_alpha = QSlider(Qt.Horizontal)
        self.sld_alpha.setRange(0, 100); self.sld_alpha.setValue(45)
        self.sld_alpha.valueChanged.connect(self._on_alpha_changed)
        lay.addWidget(self.chk_mask); lay.addWidget(self.chk_points); lay.addWidget(QLabel("Opacidad")); lay.addWidget(self.sld_alpha)
        return grp

    def _grp_score(self):
        grp = QGroupBox("CONFIANZA")
        lay = QVBoxLayout(grp)
        self.lbl_score = QLabel("—")
        self.lbl_score.setAlignment(Qt.AlignCenter)
        self.lbl_score.setStyleSheet(f"font-size:22px; color:{PALETTE['accent_amber']}; letter-spacing:3px;")
        lay.addWidget(self.lbl_score)
        return grp

    def _check_sam_installation(self):
        """Informa al usuario si las dependencias de IA están presentes."""
        if not SAM_AVAILABLE:
            self.lbl_model.setText("⚠ SAM no instalado")
            self.lbl_model.setObjectName("status_warn")
        else:
            self.lbl_model.setText("SAM disponible · sin modelo")
            self.lbl_model.setObjectName("status_warn")

    # ── Lógica de Eventos ─────────────────────────────────────────────────────
    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Seleccionar checkpoint SAM", "", "PyTorch (*.pth *.pt);;Todos (*)")
        if path: self._load_model(path)

    def _load_model(self, path: str):
        self.lbl_model.setText("Cargando modelo…")
        self.btn_load_model.setEnabled(False)
        self.pb_model.show()
        QApplication.processEvents()
        try:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
                
            self.service = SAMService(path, device=device)
            self.lbl_model.setText(f"✓ {Path(path).name}\n({device.upper()})")
            self.lbl_model.setObjectName("status_ok")
            self._update_ui_state()
        except Exception as ex:
            self.lbl_model.setText(f"Error: {ex}"); self.lbl_model.setObjectName("status_err")
        finally:
            self.pb_model.hide(); self.btn_load_model.setEnabled(True)

    def _toggle_camera(self):
        if self.cam_svc.is_active:
            self.cam_svc.stop()
            self.btn_camera.setText("[ 📷 INICIAR CÁMARA ]")
            self.btn_open.setEnabled(True)
            self.statusBar().showMessage("Cámara detenida. Frame capturado.")
            self._update_ui_state()
        else:
            self.cam_svc.start()
            self.btn_camera.setText("[ ⏹ DETENER / CAPTURAR ]")
            self.btn_open.setEnabled(False)
            self.statusBar().showMessage("Cámara activa. Presiona DETENER para capturar.")

    def _on_camera_frame(self, frame):
        self.canvas.set_image_from_array(frame)
        h, w = frame.shape[:2]
        self.lbl_imginfo.setText(f"CAM LIVE\n{w}×{h} px")

    def _on_camera_error(self, msg):
        self.statusBar().showMessage(f"Error cámara: {msg}")
        self.cam_svc.stop(); self.btn_camera.setText("[ 📷 INICIAR CÁMARA ]"); self.btn_open.setEnabled(True)

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Abrir imagen", "", "Imágenes (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;Todos (*)")
        if path:
            self.canvas.load_image(path)
            img = self.canvas.image
            h, w = img.shape[:2]
            self.lbl_imginfo.setText(f"{Path(path).name}\n{w}×{h} px")
            self._update_ui_state()

    def _update_ui_state(self):
        has_reqs = self.service is not None and self.canvas.image is not None
        self.btn_segment.setEnabled(has_reqs)

    def _on_mode_changed(self, idx):
        self.canvas.set_mode(["point", "negpoint", "box", "ignore"][idx])

    def _on_point_added(self, x, y, positive):
        if self._auto_segment: self._run_segment()

    def _on_box_drawn(self, x1, y1, x2, y2):
        if self._auto_segment: self._run_segment()

    def _run_segment(self):
        if self.service is None or self.canvas.image is None: return
        pos, neg = self.canvas.points
        if not pos and not neg and self.canvas.box is None: return
        self.btn_segment.setEnabled(False); self.pb_inference.show()
        data = {'image': self.canvas.image, 'pos_pts': pos, 'neg_pts': neg, 'box': self.canvas.box}
        self._worker = SAMWorker(self.service, data)
        self._worker.mask_ready.connect(self._on_mask_ready)
        self._worker.error_occurred.connect(self._on_sam_error)
        self._worker.start()

    def _on_mask_ready(self, mask, score):
        self.canvas.set_mask(mask)
        self._score = score
        pct = int(score * 100)
        self.lbl_score.setText(f"{pct}%")
        color = PALETTE['green_ok'] if pct > 80 else PALETTE['accent_amber'] if pct > 50 else PALETTE['accent_red']
        self.lbl_score.setStyleSheet(f"font-size:28px; color:{color}; letter-spacing:3px;")
        self.pb_inference.hide(); self.btn_segment.setEnabled(True)

    def _on_sam_error(self, msg):
        QMessageBox.critical(self, "Error SAM", msg); self.pb_inference.hide(); self.btn_segment.setEnabled(True)

    def _export_mask(self):
        mask = self.canvas.mask
        if mask is None: return
        path, _ = QFileDialog.getSaveFileName(self, "Guardar máscara 8-bit", "mascara.png", "PNG (*.png)")
        if path:
            final_mask = (mask * 255).astype(np.uint8)
            ibox = self.canvas._ignore_box
            if ibox is not None:
                x1, y1, x2, y2 = ibox
                final_mask[y1:y2, x1:x2] = 128
            Image.fromarray(final_mask).save(path)
            self.statusBar().showMessage(f"Máscara exportada: {path}")

    def _clear_prompts(self):
        self.canvas.clear_prompts(); self.lbl_score.setText("—")
        self.lbl_score.setStyleSheet(f"font-size:22px; color:{PALETTE['accent_amber']}; letter-spacing:3px;")

    def _on_vis_changed(self):
        self.canvas.show_mask = self.chk_mask.isChecked()
        self.canvas.show_points = self.chk_points.isChecked()
        if self.canvas.image is not None: self.canvas._update_display()

    def _on_alpha_changed(self, val):
        self.canvas.mask_alpha = val / 100.0
        if self.canvas.mask is not None: self.canvas._update_display()

    def _apply_dark_palette(self) -> None:
        app = QApplication.instance()
        if app is None: return
        app.setStyle("Fusion")
        pal = QPalette()
        pal.setColor(QPalette.Window, QColor(PALETTE['bg_main']))
        pal.setColor(QPalette.WindowText, QColor(PALETTE['text_main']))
        pal.setColor(QPalette.Base, QColor(PALETTE['bg_secondary']))
        pal.setColor(QPalette.AlternateBase, QColor(PALETTE['bg_tertiary']))
        pal.setColor(QPalette.ToolTipBase, QColor(PALETTE['bg_secondary']))
        pal.setColor(QPalette.ToolTipText, QColor(PALETTE['text_main']))
        pal.setColor(QPalette.Text, QColor(PALETTE['text_main']))
        pal.setColor(QPalette.Button, QColor(PALETTE['bg_tertiary']))
        pal.setColor(QPalette.ButtonText, QColor(PALETTE['text_main']))
        pal.setColor(QPalette.BrightText, QColor(PALETTE['text_bright']))
        pal.setColor(QPalette.Highlight, QColor(PALETTE['accent_amber']))
        pal.setColor(QPalette.HighlightedText, QColor(PALETTE['bg_main']))
        app.setPalette(pal)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls(): event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.pth','.pt')): self._load_model(path)
            elif path.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff','.webp')): self._load_image(path)
