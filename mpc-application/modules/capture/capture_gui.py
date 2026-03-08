"""
███████╗ █████╗ ███╗   ███╗    ███████╗███████╗ ██████╗
██╔════╝██╔══██╗████╗ ████║    ██╔════╝██╔════╝██╔════╝
███████╗███████║██╔████╔██║    ███████╗█████╗  ██║  ███╗
╚════██║██╔══██║██║╚██╔╝██║    ╚════██║██╔══╝  ██║   ██║
███████║██║  ██║██║ ╚═╝ ██║    ███████║███████╗╚██████╔╝
╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝    ╚══════╝╚══════╝ ╚═════╝

SAM Film Noir — Segment Anything, cinematically.

INSTALACIÓN:
    pip install PyQt5 torch torchvision segment-anything opencv-python Pillow numpy

DESCARGAR EL MODELO SAM:
    wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    O usa sam_vit_b_01ec64.pth (más liviano)

USO:
    python sam_film_gui.py
    python sam_film_gui.py --model sam_vit_b_01ec64.pth
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

# ── Qt ─────────────────────────────────────────────────────────────────────────
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel, QPushButton,
        QFileDialog, QVBoxLayout, QHBoxLayout, QComboBox, QSlider,
        QCheckBox, QStatusBar, QGroupBox, QSizePolicy, QFrame,
        QMessageBox, QProgressBar, QSplitter, QScrollArea
    )
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QPoint, QRect
    from PyQt5.QtGui import (
        QPixmap, QImage, QColor, QPainter, QPen, QBrush,
        QFont, QFontDatabase, QPalette, QCursor, QIcon
    )
except ImportError:
    print("❌  PyQt5 no encontrado. Instala con:\n    pip install PyQt5")
    sys.exit(1)

# ── PIL / CV2 ──────────────────────────────────────────────────────────────────
try:
    from PIL import Image
    import cv2
except ImportError:
    print("❌  Faltan dependencias. Instala:\n    pip install opencv-python Pillow numpy")
    sys.exit(1)

# ── SAM ───────────────────────────────────────────────────────────────────────
SAM_AVAILABLE = False
try:
    import torch
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    pass  # handled gracefully in UI

# ══════════════════════════════════════════════════════════════════════════════
#  PALETA FILM NOIR
# ══════════════════════════════════════════════════════════════════════════════
PALETTE = {
    "bg":          "#0a0a0a",
    "bg2":         "#111111",
    "bg3":         "#1a1a1a",
    "panel":       "#141414",
    "border":      "#2a2a2a",
    "accent":      "#e8c84a",   # amber cinema
    "accent2":     "#c0392b",   # blood red
    "accent3":     "#4a9ade",   # cold blue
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
QPushButton#danger {{
    background-color: transparent;
    color: {PALETTE['accent2']};
    border: 1px solid {PALETTE['accent2']};
}}
QPushButton#danger:hover {{
    background-color: {PALETTE['accent2']};
    color: white;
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

QComboBox {{
    background-color: {PALETTE['bg3']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border']};
    padding: 5px 8px;
    font-family: 'Courier New', monospace;
}}
QComboBox:hover {{ border-color: {PALETTE['accent']}; }}
QComboBox QAbstractItemView {{
    background: {PALETTE['bg2']};
    color: {PALETTE['text']};
    selection-background-color: {PALETTE['accent']};
    selection-color: {PALETTE['bg']};
    border: 1px solid {PALETTE['border']};
}}

QSlider::groove:horizontal {{
    height: 3px;
    background: {PALETTE['border']};
}}
QSlider::handle:horizontal {{
    background: {PALETTE['accent']};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::sub-page:horizontal {{
    background: {PALETTE['accent']};
}}

QCheckBox {{
    color: {PALETTE['text']};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {PALETTE['border']};
    background: {PALETTE['bg3']};
}}
QCheckBox::indicator:checked {{
    background: {PALETTE['accent']};
    border-color: {PALETTE['accent']};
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

QSplitter::handle {{
    background: {PALETTE['border']};
    width: 2px;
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
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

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

# ══════════════════════════════════════════════════════════════════════════════
#  CANVAS  — lienzo interactivo con puntos y bounding box
# ══════════════════════════════════════════════════════════════════════════════
class ImageCanvas(QLabel):
    """Widget que renderiza la imagen y captura interacciones del usuario."""

    pointAdded    = pyqtSignal(int, int, bool)   # x, y, positive
    boxDrawn      = pyqtSignal(int, int, int, int)  # x1,y1,x2,y2
    requestRedraw = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(500, 400)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

        # Estado
        self._original_image: np.ndarray | None = None   # RGB numpy
        self._display_pixmap: QPixmap | None      = None
        self._mask: np.ndarray | None             = None  # bool HxW
        self._points_pos: list[tuple[int,int]]    = []    # coords imagen
        self._points_neg: list[tuple[int,int]]    = []
        self._box: tuple[int,int,int,int] | None  = None  # imagen coords
        self._mode: str = "point"   # "point" | "box" | "negpoint"
        self._drawing_box: bool = False
        self._box_start: QPoint | None = None
        self._box_end:   QPoint | None = None

        # Opciones visuales
        self.mask_alpha    = 0.45
        self.mask_color    = np.array([232, 200, 74], dtype=np.uint8)   # amber
        self.show_mask     = True
        self.show_points   = True

        self._placeholder()

    # ── placeholder ───────────────────────────────────────────────────────────
    def _placeholder(self):
        pm = QPixmap(500, 400)
        pm.fill(QColor(PALETTE['bg3']))
        p = QPainter(pm)
        p.setPen(QColor(PALETTE['border']))
        for i in range(0, 500, 30):
            p.drawLine(i, 0, i, 400)
        for i in range(0, 400, 30):
            p.drawLine(0, i, 500, i)
        p.setPen(QColor(PALETTE['accent']))
        p.setFont(QFont("Courier New", 14, QFont.Bold))
        p.drawText(pm.rect(), Qt.AlignCenter, "[ DROP IMAGE HERE ]")
        p.end()
        self.setPixmap(pm)

    # ── helpers de coordenadas ────────────────────────────────────────────────
    def _img_rect(self) -> QRect:
        """Rectángulo donde se dibuja la imagen dentro del QLabel."""
        if self._display_pixmap is None:
            return QRect()
        pw, ph = self._display_pixmap.width(), self._display_pixmap.height()
        lw, lh = self.width(), self.height()
        x0 = (lw - pw) // 2
        y0 = (lh - ph) // 2
        return QRect(x0, y0, pw, ph)

    def _widget_to_image(self, wx: int, wy: int) -> tuple[int,int] | None:
        if self._original_image is None: return None
        r = self._img_rect()
        if not r.contains(wx, wy): return None
        ih, iw = self._original_image.shape[:2]
        rx = (wx - r.x()) / r.width()
        ry = (wy - r.y()) / r.height()
        return int(rx * iw), int(ry * ih)

    def _image_to_widget(self, ix: int, iy: int) -> QPoint:
        r = self._img_rect()
        ih, iw = self._original_image.shape[:2]
        wx = int(ix / iw * r.width()) + r.x()
        wy = int(iy / ih * r.height()) + r.y()
        return QPoint(wx, wy)

    # ── carga de imagen ───────────────────────────────────────────────────────
    def load_image(self, path: str):
        img = cv2.imread(path)
        if img is None:
            img_pil = np.array(Image.open(path).convert("RGB"))
            self._original_image = img_pil
        else:
            self._original_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._mask = None
        self._points_pos.clear()
        self._points_neg.clear()
        self._box = None
        self._update_display()

    def set_mask(self, mask: np.ndarray):
        self._mask = mask
        self._update_display()

    def clear_prompts(self):
        self._points_pos.clear()
        self._points_neg.clear()
        self._box = None
        self._mask = None
        self._update_display()

    def set_mode(self, mode: str):
        self._mode = mode
        cursors = {"point": Qt.CrossCursor, "negpoint": Qt.ForbiddenCursor, "box": Qt.SizeFDiagCursor}
        self.setCursor(cursors.get(mode, Qt.CrossCursor))

    # ── render ────────────────────────────────────────────────────────────────
    def _update_display(self):
        if self._original_image is None:
            return

        img = self._original_image.copy()
        h, w = img.shape[:2]

        # Máscara
        if self._mask is not None and self.show_mask:
            overlay = img.copy()
            color   = self.mask_color
            overlay[self._mask] = (
                overlay[self._mask] * (1 - self.mask_alpha) +
                color * self.mask_alpha
            ).astype(np.uint8)
            # contorno
            mask_u8 = self._mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, tuple(int(c) for c in color), 2)
            img = overlay

        # Convertir a QPixmap escalada
        qimg = QImage(img.data, w, h, 3*w, QImage.Format_RGB888)
        pm   = QPixmap.fromImage(qimg)
        scaled = pm.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._display_pixmap = scaled

        # Pintar puntos y box encima
        painter = QPainter(scaled)
        painter.setRenderHint(QPainter.Antialiasing)

        if self.show_points:
            for px, py in self._points_pos:
                wp = self._image_to_widget(px, py)
                rp = QPoint(wp.x() - self._img_rect().x(), wp.y() - self._img_rect().y())
                self._draw_point(painter, rp, positive=True)
            for px, py in self._points_neg:
                wp = self._image_to_widget(px, py)
                rp = QPoint(wp.x() - self._img_rect().x(), wp.y() - self._img_rect().y())
                self._draw_point(painter, rp, positive=False)

        if self._box is not None:
            bx1,by1,bx2,by2 = self._box
            wp1 = self._image_to_widget(bx1, by1)
            wp2 = self._image_to_widget(bx2, by2)
            r   = self._img_rect()
            rect = QRect(
                wp1.x()-r.x(), wp1.y()-r.y(),
                wp2.x()-wp1.x(), wp2.y()-wp1.y()
            )
            pen = QPen(QColor(PALETTE['accent3']), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rect)

        painter.end()
        self.setPixmap(scaled)

    def _draw_point(self, p: QPainter, pt: QPoint, positive: bool):
        color = QColor(PALETTE['accent']) if positive else QColor(PALETTE['accent2'])
        p.setPen(QPen(Qt.black, 1))
        p.setBrush(QBrush(color))
        p.drawEllipse(pt, 8, 8)
        p.setPen(QPen(Qt.white, 2))
        if positive:
            p.drawLine(pt.x()-4, pt.y(), pt.x()+4, pt.y())
            p.drawLine(pt.x(), pt.y()-4, pt.x(), pt.y()+4)
        else:
            p.drawLine(pt.x()-4, pt.y(), pt.x()+4, pt.y())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._original_image is not None:
            self._update_display()

    # ── eventos de mouse ──────────────────────────────────────────────────────
    def mousePressEvent(self, e):
        coords = self._widget_to_image(e.x(), e.y())
        if coords is None: return
        ix, iy = coords

        if self._mode == "box":
            self._drawing_box = True
            self._box_start   = e.pos()
            self._box_end     = e.pos()
        elif self._mode == "point":
            self._points_pos.append((ix, iy))
            self._update_display()
            self.pointAdded.emit(ix, iy, True)
        elif self._mode == "negpoint":
            self._points_neg.append((ix, iy))
            self._update_display()
            self.pointAdded.emit(ix, iy, False)

    def mouseMoveEvent(self, e):
        if self._drawing_box:
            self._box_end = e.pos()
            self._draw_temp_box()

    def mouseReleaseEvent(self, e):
        if self._drawing_box:
            self._drawing_box = False
            s = self._widget_to_image(self._box_start.x(), self._box_start.y())
            end = self._widget_to_image(e.x(), e.y())
            if s and end:
                x1,y1 = min(s[0],end[0]), min(s[1],end[1])
                x2,y2 = max(s[0],end[0]), max(s[1],end[1])
                if abs(x2-x1)>10 and abs(y2-y1)>10:
                    self._box = (x1,y1,x2,y2)
                    self._update_display()
                    self.boxDrawn.emit(x1,y1,x2,y2)

    def _draw_temp_box(self):
        """Dibuja el box mientras el usuario lo arrastra."""
        if self._display_pixmap is None: return
        pm = self._display_pixmap.copy()
        p  = QPainter(pm)
        r  = self._img_rect()
        pen = QPen(QColor(PALETTE['accent3']), 2, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(QBrush(QColor(74, 154, 222, 30)))
        sx, sy = self._box_start.x()-r.x(), self._box_start.y()-r.y()
        ex, ey = self._box_end.x()-r.x(), self._box_end.y()-r.y()
        p.drawRect(QRect(QPoint(sx,sy), QPoint(ex,ey)))
        p.end()
        self.setPixmap(pm)

    # ── drag & drop ───────────────────────────────────────────────────────────
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff','.webp')):
                self.load_image(path)
                self.requestRedraw.emit()

    # ── propiedades públicas ──────────────────────────────────────────────────
    @property
    def image(self) -> np.ndarray | None:
        return self._original_image

    @property
    def points(self) -> tuple[list, list]:
        return self._points_pos, self._points_neg

    @property
    def box(self) -> tuple | None:
        return self._box

    @property
    def mask(self) -> np.ndarray | None:
        return self._mask


# ══════════════════════════════════════════════════════════════════════════════
#  WORKER THREAD — SAM inference en background
# ══════════════════════════════════════════════════════════════════════════════
class SAMWorker(QThread):
    maskReady = pyqtSignal(np.ndarray, float)
    error     = pyqtSignal(str)

    def __init__(self, predictor, image, pos_pts, neg_pts, box):
        super().__init__()
        self.predictor = predictor
        self.image     = image
        self.pos_pts   = pos_pts
        self.neg_pts   = neg_pts
        self.box       = box

    def run(self):
        try:
            self.predictor.set_image(self.image)

            # Preparar inputs
            all_pts   = self.pos_pts + self.neg_pts
            all_labels= ([1]*len(self.pos_pts)) + ([0]*len(self.neg_pts))

            kw = {}
            if all_pts:
                kw["point_coords"]  = np.array(all_pts)
                kw["point_labels"]  = np.array(all_labels)
            if self.box is not None:
                kw["box"] = np.array(self.box)

            masks, scores, _ = self.predictor.predict(
                **kw,
                multimask_output=True
            )
            best_idx = int(np.argmax(scores))
            self.maskReady.emit(masks[best_idx], float(scores[best_idx]))
            
            # Liberar caché de CUDA para evitar fragmentación
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as ex:
            self.error.emit(str(ex))


# ══════════════════════════════════════════════════════════════════════════════
#  VENTANA PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
class SAMFilmApp(QMainWindow):

    def __init__(self, model_path: str | None = None):
        super().__init__()
        self.setWindowTitle("SAM SEG — Film Noir Edition")
        self.setMinimumSize(1100, 720)
        self.setAcceptDrops(True)

        self.predictor: SamPredictor | None = None
        self._worker:   SAMWorker   | None  = None
        self._score: float = 0.0
        self._model_path = model_path
        self._auto_segment = False

        self._build_ui()
        self.setStyleSheet(STYLESHEET)
        self._check_sam()

        if model_path:
            QTimer.singleShot(200, lambda: self._load_model(model_path))

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── panel izquierdo ──────────────────────────────────────────────────
        left = QWidget()
        left.setFixedWidth(270)
        left.setStyleSheet(f"background:{PALETTE['panel']}; border-right: 1px solid {PALETTE['border']};")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(16, 16, 16, 16)
        lv.setSpacing(12)

        # título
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

        # modelo
        grp_model = QGroupBox("MODELO SAM")
        gm_lay = QVBoxLayout(grp_model)
        self.lbl_model = QLabel("Sin cargar")
        self.lbl_model.setObjectName("status_err")
        self.lbl_model.setWordWrap(True)
        self.btn_load_model = QPushButton("[ CARGAR MODELO ]")
        self.btn_load_model.clicked.connect(self._browse_model)
        self.pb_model = QProgressBar()
        self.pb_model.setRange(0,0)
        self.pb_model.hide()
        gm_lay.addWidget(self.lbl_model)
        gm_lay.addWidget(self.btn_load_model)
        gm_lay.addWidget(self.pb_model)
        lv.addWidget(grp_model)

        # imagen
        grp_img = QGroupBox("IMAGEN")
        gi_lay = QVBoxLayout(grp_img)
        self.btn_open = QPushButton("[ ABRIR IMAGEN ]")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self._open_image)
        self.lbl_imginfo = QLabel("—")
        self.lbl_imginfo.setStyleSheet(f"color:{PALETTE['text_dim']}; font-size:10px;")
        gi_lay.addWidget(self.btn_open)
        gi_lay.addWidget(self.lbl_imginfo)
        lv.addWidget(grp_img)

        # modo de interacción
        grp_mode = QGroupBox("MODO DE SELECCIÓN")
        gmo_lay = QVBoxLayout(grp_mode)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems([
            "➕  Punto positivo",
            "➖  Punto negativo",
            "▭   Bounding box",
        ])
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        gmo_lay.addWidget(self.combo_mode)

        self.chk_auto = QCheckBox("Segmentar al agregar punto")
        self.chk_auto.stateChanged.connect(lambda s: setattr(self, '_auto_segment', bool(s)))
        gmo_lay.addWidget(self.chk_auto)
        lv.addWidget(grp_mode)

        # opciones de visualización
        grp_vis = QGroupBox("VISUALIZACIÓN")
        gv_lay = QVBoxLayout(grp_vis)
        self.chk_mask  = QCheckBox("Mostrar máscara")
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

        lbl_color = QLabel("Color máscara")
        self.combo_color = QComboBox()
        self.combo_color.addItems(["Amber (cine)", "Azul frío", "Rojo sangre", "Verde"])
        self.combo_color.currentIndexChanged.connect(self._on_color_changed)
        gv_lay.addWidget(self.chk_mask)
        gv_lay.addWidget(self.chk_points)
        gv_lay.addWidget(lbl_alpha)
        gv_lay.addWidget(self.sld_alpha)
        gv_lay.addWidget(lbl_color)
        gv_lay.addWidget(self.combo_color)
        lv.addWidget(grp_vis)

        # score
        grp_score = QGroupBox("CONFIANZA")
        gs_lay = QVBoxLayout(grp_score)
        self.lbl_score = QLabel("—")
        self.lbl_score.setAlignment(Qt.AlignCenter)
        self.lbl_score.setStyleSheet(f"font-size:22px; color:{PALETTE['accent']}; letter-spacing:3px;")
        gs_lay.addWidget(self.lbl_score)
        lv.addWidget(grp_score)

        lv.addStretch()

        # ── panel central ─────────────────────────────────────────────────────
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)

        # toolbar
        toolbar = QWidget()
        toolbar.setFixedHeight(46)
        toolbar.setStyleSheet(f"background:{PALETTE['bg2']}; border-bottom:1px solid {PALETTE['border']};")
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

        self.btn_export_cutout = QPushButton("✂  RECORTAR OBJETO")
        self.btn_export_cutout.setFixedHeight(32)
        self.btn_export_cutout.clicked.connect(self._export_cutout)

        self.pb_inference = QProgressBar()
        self.pb_inference.setRange(0,0)
        self.pb_inference.setFixedWidth(120)
        self.pb_inference.hide()

        tl.addWidget(self.btn_segment)
        tl.addWidget(self.btn_clear)
        tl.addWidget(self.btn_export_mask)
        tl.addWidget(self.btn_export_cutout)
        tl.addStretch()
        tl.addWidget(self.pb_inference)

        self.canvas = ImageCanvas()
        self.canvas.setAcceptDrops(True)
        self.canvas.pointAdded.connect(self._on_point_added)
        self.canvas.boxDrawn.connect(self._on_box_drawn)

        cv.addWidget(toolbar)
        cv.addWidget(self.canvas)

        # splitter
        root.addWidget(left)
        root.addWidget(center)

        # status bar
        sb = QStatusBar()
        sb.showMessage("Listo. Carga un modelo SAM y una imagen para comenzar.")
        self.setStatusBar(sb)

    # ── SAM check ─────────────────────────────────────────────────────────────
    def _check_sam(self):
        if not SAM_AVAILABLE:
            self.lbl_model.setText("⚠ SAM no instalado")
            self.lbl_model.setObjectName("status_warn")
            self.statusBar().showMessage(
                "Instala SAM: pip install torch torchvision segment-anything"
            )
        else:
            self.lbl_model.setText("SAM disponible · sin modelo")
            self.lbl_model.setObjectName("status_warn")

    # ── cargar modelo ─────────────────────────────────────────────────────────
    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar checkpoint SAM", "",
            "PyTorch (*.pth *.pt);;Todos (*)"
        )
        if path: self._load_model(path)

    def _load_model(self, path: str):
        if not SAM_AVAILABLE:
            QMessageBox.critical(self, "Error", "segment_anything no está instalado.\n\npip install segment-anything torch torchvision")
            return
        if not os.path.exists(path):
            QMessageBox.critical(self, "Error", f"Archivo no encontrado:\n{path}")
            return

        self.lbl_model.setText("Cargando modelo…")
        self.btn_load_model.setEnabled(False)
        self.pb_model.show()
        QApplication.processEvents()

        try:
            # auto-detectar tipo por nombre
            fname = Path(path).stem.lower()
            if "vit_h" in fname:  mtype = "vit_h"
            elif "vit_l" in fname: mtype = "vit_l"
            else:                  mtype = "vit_b"

            device = "cuda" if (SAM_AVAILABLE and torch.cuda.is_available()) else "cpu"
            sam    = sam_model_registry[mtype](checkpoint=path)
            sam.to(device=device)
            self.predictor = SamPredictor(sam)

            short = Path(path).name
            self.lbl_model.setText(f"✓ {short}\n({mtype} · {device.upper()})")
            self.lbl_model.setObjectName("status_ok")
            self.statusBar().showMessage(f"Modelo cargado: {short} en {device.upper()}")
            self._update_segment_btn()
        except Exception as ex:
            self.lbl_model.setText(f"Error: {ex}")
            self.lbl_model.setObjectName("status_err")
        finally:
            self.pb_model.hide()
            self.btn_load_model.setEnabled(True)

    # ── abrir imagen ──────────────────────────────────────────────────────────
    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir imagen", "",
            "Imágenes (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;Todos (*)"
        )
        if path: self._load_image(path)

    def _load_image(self, path: str):
        self.canvas.load_image(path)
        img = self.canvas.image
        h, w = img.shape[:2]
        self.lbl_imginfo.setText(f"{Path(path).name}\n{w}×{h} px")
        self.statusBar().showMessage(f"Imagen cargada: {Path(path).name}")
        self._update_segment_btn()

    def _update_segment_btn(self):
        ok = self.predictor is not None and self.canvas.image is not None
        self.btn_segment.setEnabled(ok)

    # ── modos ─────────────────────────────────────────────────────────────────
    def _on_mode_changed(self, idx: int):
        modes = ["point", "negpoint", "box"]
        self.canvas.set_mode(modes[idx])

    # ── callbacks de interacción ──────────────────────────────────────────────
    def _on_point_added(self, x, y, positive):
        kind = "positivo" if positive else "negativo"
        self.statusBar().showMessage(f"Punto {kind} en ({x}, {y})")
        if self._auto_segment:
            self._run_segment()

    def _on_box_drawn(self, x1, y1, x2, y2):
        self.statusBar().showMessage(f"Bounding box: ({x1},{y1}) → ({x2},{y2})")
        if self._auto_segment:
            self._run_segment()

    # ── segmentación ─────────────────────────────────────────────────────────
    def _run_segment(self):
        if self.predictor is None or self.canvas.image is None:
            return
        pos_pts, neg_pts = self.canvas.points
        box = self.canvas.box
        if not pos_pts and not neg_pts and box is None:
            self.statusBar().showMessage("Agrega puntos o un bounding box primero.")
            return

        self.btn_segment.setEnabled(False)
        self.pb_inference.show()
        self.statusBar().showMessage("Ejecutando SAM…")

        self._worker = SAMWorker(
            self.predictor,
            self.canvas.image,
            pos_pts, neg_pts, box
        )
        self._worker.maskReady.connect(self._on_mask_ready)
        self._worker.error.connect(self._on_sam_error)
        self._worker.start()

    def _on_mask_ready(self, mask: np.ndarray, score: float):
        self.canvas.set_mask(mask)
        self._score = score
        pct = int(score * 100)
        self.lbl_score.setText(f"{pct}%")
        color = PALETTE['green'] if pct>80 else PALETTE['accent'] if pct>50 else PALETTE['accent2']
        self.lbl_score.setStyleSheet(f"font-size:28px; color:{color}; letter-spacing:3px;")
        self.statusBar().showMessage(f"Máscara lista · confianza {pct}%")
        self._finish_inference()

    def _on_sam_error(self, msg: str):
        QMessageBox.critical(self, "Error SAM", msg)
        self.statusBar().showMessage(f"Error: {msg}")
        self._finish_inference()

    def _finish_inference(self):
        self.pb_inference.hide()
        self.btn_segment.setEnabled(True)

    # ── limpiar ───────────────────────────────────────────────────────────────
    def _clear_prompts(self):
        self.canvas.clear_prompts()
        self.lbl_score.setText("—")
        self.lbl_score.setStyleSheet(f"font-size:22px; color:{PALETTE['accent']}; letter-spacing:3px;")
        self.statusBar().showMessage("Puntos y máscara limpiados.")

    # ── exportar ──────────────────────────────────────────────────────────────
    def _export_mask(self):
        mask = self.canvas.mask
        if mask is None:
            QMessageBox.information(self, "Sin máscara", "Primero genera una máscara.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Guardar máscara", "mascara.png", "PNG (*.png)")
        if path:
            mask_img = Image.fromarray((mask * 255).astype(np.uint8))
            mask_img.save(path)
            self.statusBar().showMessage(f"Máscara exportada: {path}")

    def _export_cutout(self):
        mask = self.canvas.mask
        img  = self.canvas.image
        if mask is None or img is None:
            QMessageBox.information(self, "Sin máscara", "Primero genera una máscara.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Guardar recorte", "recorte.png", "PNG (*.png)")
        if path:
            rgba = np.dstack([img, (mask * 255).astype(np.uint8)])
            Image.fromarray(rgba, "RGBA").save(path)
            self.statusBar().showMessage(f"Recorte exportado: {path}")

    # ── opciones de visualización ─────────────────────────────────────────────
    def _on_vis_changed(self):
        self.canvas.show_mask   = self.chk_mask.isChecked()
        self.canvas.show_points = self.chk_points.isChecked()
        if self.canvas.image is not None:
            self.canvas._update_display()

    def _on_alpha_changed(self, val: int):
        self.canvas.mask_alpha = val / 100.0
        if self.canvas.mask is not None:
            self.canvas._update_display()

    def _on_color_changed(self, idx: int):
        colors = [
            np.array([232, 200, 74],  dtype=np.uint8),  # amber
            np.array([74,  154, 222], dtype=np.uint8),  # blue
            np.array([192,  57,  43], dtype=np.uint8),  # red
            np.array([ 46, 204, 113], dtype=np.uint8),  # green
        ]
        self.canvas.mask_color = colors[idx]
        if self.canvas.mask is not None:
            self.canvas._update_display()

    # ── drag & drop en ventana ────────────────────────────────────────────────
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.pth','.pt')):
                self._load_model(path)
            elif path.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff','.webp')):
                self._load_image(path)


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="SAM Film Noir GUI")
    parser.add_argument("--model", type=str, default=None, help="Ruta al checkpoint .pth de SAM")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # paleta Qt base oscura
    pal = QPalette()
    pal.setColor(QPalette.Window,          QColor(PALETTE['bg']))
    pal.setColor(QPalette.WindowText,      QColor(PALETTE['text']))
    pal.setColor(QPalette.Base,            QColor(PALETTE['bg2']))
    pal.setColor(QPalette.AlternateBase,   QColor(PALETTE['bg3']))
    pal.setColor(QPalette.ToolTipBase,     QColor(PALETTE['bg2']))
    pal.setColor(QPalette.ToolTipText,     QColor(PALETTE['text']))
    pal.setColor(QPalette.Text,            QColor(PALETTE['text']))
    pal.setColor(QPalette.Button,          QColor(PALETTE['bg3']))
    pal.setColor(QPalette.ButtonText,      QColor(PALETTE['text']))
    pal.setColor(QPalette.BrightText,      QColor(PALETTE['text_bright']))
    pal.setColor(QPalette.Highlight,       QColor(PALETTE['accent']))
    pal.setColor(QPalette.HighlightedText, QColor(PALETTE['bg']))
    app.setPalette(pal)

    win = SAMFilmApp(model_path=args.model)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
