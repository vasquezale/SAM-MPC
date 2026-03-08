"""
███████╗ █████╗ ███╗   ███╗    ███████╗███████╗ ██████╗
██╔════╝██╔══██╗████╗ ████║    ██╔════╝██╔════╝██╔════╝
███████╗███████║██╔████╔██║    ███████╗█████╗  ██║  ███╗
╚════██║██╔══██║██║╚██╔╝██║    ╚════██║██╔══╝  ██║   ██║
███████║██║  ██║██║ ╚═╝ ██║    ███████║███████╗╚██████╔╝
╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝    ╚══════╝╚══════╝ ╚═════╝

SAM Film Noir — Segment Anything, cinematically.
# Version_1.6
# Author: Fabian (code-assisted by Gemini)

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
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QPoint, QRect, QObject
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
#  PALETA FILM NOIR (PEP8: Variables descriptivas y ordenadas)
# ══════════════════════════════════════════════════════════════════════════════
PALETTE = {
    "bg_main":     "#0a0a0a",
    "bg_secondary":"#111111",
    "bg_tertiary": "#1a1a1a",
    "panel":       "#141414",
    "border":      "#2a2a2a",
    "accent_amber":"#e8c84a",   # Cine amber
    "accent_red":  "#c0392b",   # Blood red
    "accent_blue": "#4a9ade",   # Cold blue
    "text_main":   "#d4cfc8",
    "text_dim":    "#5a5550",
    "text_bright": "#f0ebe3",
    "green_ok":    "#2ecc71",
    "hover":       "#1f1f1f",
}

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {PALETTE['bg_main']};
    color: {PALETTE['text_main']};
    font-family: 'Courier New', 'Consolas', monospace;
    font-size: 12px;
}}

QGroupBox {{
    border: 1px solid {PALETTE['border']};
    border-top: 2px solid {PALETTE['accent_amber']};
    margin-top: 8px;
    padding-top: 10px;
    color: {PALETTE['accent_amber']};
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top center;
    padding: 0 5px;
}}

QPushButton {{
    background-color: {PALETTE['bg_tertiary']};
    border: 1px solid {PALETTE['border']};
    padding: 8px 15px;
    color: {PALETTE['text_main']};
    text-transform: uppercase;
    font-weight: bold;
    letter-spacing: 1px;
}}
QPushButton:hover {{
    background-color: {PALETTE['hover']};
    border-color: {PALETTE['accent_amber']};
}}
QPushButton#primary {{
    border: 1px solid {PALETTE['accent_amber']};
    color: {PALETTE['accent_amber']};
}}
QPushButton#primary:hover {{
    background-color: {PALETTE['accent_amber']};
    color: {PALETTE['bg_main']};
}}
QPushButton:disabled {{
    color: {PALETTE['text_dim']};
    border-color: {PALETTE['bg_tertiary']};
}}

QLabel {{
    color: {PALETTE['text_main']};
    background: transparent;
}}
QLabel#title {{
    color: {PALETTE['accent_amber']};
    font-size: 22px;
    letter-spacing: 6px;
    font-weight: bold;
}}
QLabel#subtitle {{
    color: {PALETTE['text_dim']};
    font-size: 9px;
    letter-spacing: 3px;
}}
QLabel#status_ok {{ color: {PALETTE['green_ok']}; }}
QLabel#status_warn {{ color: {PALETTE['accent_amber']}; }}
QLabel#status_err {{ color: {PALETTE['accent_red']}; }}

QComboBox {{
    background-color: {PALETTE['bg_tertiary']};
    color: {PALETTE['text_main']};
    border: 1px solid {PALETTE['border']};
    padding: 5px 8px;
}}
QComboBox:hover {{ border-color: {PALETTE['accent_amber']}; }}

QSlider::groove:horizontal {{
    height: 3px;
    background: {PALETTE['border']};
}}
QSlider::handle:horizontal {{
    background: {PALETTE['accent_amber']};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}

QCheckBox {{ color: {PALETTE['text_main']}; spacing: 8px; }}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {PALETTE['border']};
    background: {PALETTE['bg_tertiary']};
}}
QCheckBox::indicator:checked {{
    background: {PALETTE['accent_amber']};
    border-color: {PALETTE['accent_amber']};
}}

QProgressBar {{
    background: {PALETTE['bg_tertiary']};
    border: 1px solid {PALETTE['border']};
    height: 4px;
    text-align: center;
}}
QProgressBar::chunk {{ background: {PALETTE['accent_amber']}; }}

QStatusBar {{
    background: {PALETTE['bg_secondary']};
    border-top: 1px solid {PALETTE['border']};
    color: {PALETTE['text_dim']};
    font-size: 10px;
}}

QFrame#separator {{ background: {PALETTE['border']}; max-height: 1px; }}
"""


# ══════════════════════════════════════════════════════════════════════════════
#  LOGIC — SAM SERVICE (SOLID: SRP/DIP)
# ══════════════════════════════════════════════════════════════════════════════
class SAMService:
    """
    Clase de servicio que encapsula todas las operaciones con el modelo SAM.
    Sigue el principio de Responsabilidad Única (SRP), separando la lógica
    de inferencia de la interfaz gráfica.
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        """
        Inicializa el servicio cargando el modelo SAM.
        :param model_path: Ruta al archivo .pth del checkpoint.
        :param device: Dispositivo de cómputo ('cuda' o 'cpu').
        """
        self.model_path = model_path
        self.device = device
        self.predictor = self._initialize_predictor()

    def _initialize_predictor(self) -> SamPredictor:
        """
        Configura e instancia el predictor de SAM detectando el tipo de arquitectura
        (Base, Large, Huge) automáticamente a partir del nombre del archivo.
        """
        fname = Path(self.model_path).stem.lower()
        if "vit_h" in fname:
            mtype = "vit_h"
        elif "vit_l" in fname:
            mtype = "vit_l"
        else:
            mtype = "vit_b"

        # Cargar modelo desde el registro oficial de SAM
        sam = sam_model_registry[mtype](checkpoint=self.model_path)
        sam.to(device=self.device)
        return SamPredictor(sam)

    def predict(self, image: np.ndarray, points: list, labels: list, box: np.ndarray = None):
        """
        Ejecuta la inferencia sobre una imagen dada y devuelve la máscara con mayor score.
        :param image: Array RGB de la imagen.
        :param points: Lista de coordenadas (x, y).
        :param labels: Lista de tipos (1=pos, 0=neg).
        :param box: Bounding box opcional [x1, y1, x2, y2].
        """
        self.predictor.set_image(image)

        kw = {}
        if points:
            kw["point_coords"] = np.array(points)
            kw["point_labels"] = np.array(labels)
        if box is not None:
            kw["box"] = np.array(box)

        # Inferencia multinivel para obtener la mejor segmentación posible
        masks, scores, _ = self.predictor.predict(**kw, multimask_output=True)
        best_idx = int(np.argmax(scores))

        # Liberar memoria de GPU para evitar fragmentación en tarjetas con poca VRAM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return masks[best_idx], float(scores[best_idx])


# ══════════════════════════════════════════════════════════════════════════════
#  LOGIC — CAMERA SERVICE (SOLID: SRP)
# ══════════════════════════════════════════════════════════════════════════════
class CameraService(QObject):
    """
    Servicio dedicado a la gestión del stream de video usando OpenCV.
    Hereda de QObject para permitir comunicación vía señales en hilos secundarios.
    """
    frame_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.cap = None
        self._is_running = False
        # El timer actúa como el 'reloj' del stream (~30Hz)
        self._timer = QTimer()
        self._timer.timeout.connect(self._read_frame)

    @property
    def is_active(self) -> bool:
        return self._is_running

    def start(self):
        """Inicializa la captura de video."""
        if self._is_running: return
        
        # Intenta abrir cámara con backend default
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            # Fallback a V4L2 en Linux si el backend default falla
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
        
        if not self.cap.isOpened():
            self.error_occurred.emit(f"No se pudo abrir la cámara {self.camera_index}")
            return

        self._is_running = True
        self._timer.start(30)  # Frecuencia de actualización de ~33ms per frame

    def stop(self):
        """Detiene el stream y libera el hardware de la cámara."""
        self._is_running = False
        self._timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    def _read_frame(self):
        """Lectura interna de frames y conversión de espacio de color."""
        if self.cap and self._is_running:
            ret, frame = self.cap.read()
            if ret:
                # SAM y Qt esperan formato RGB, OpenCV entrega BGR por defecto
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(frame_rgb)


# ══════════════════════════════════════════════════════════════════════════════
#  CANVAS — Lienzo interactivo
# ══════════════════════════════════════════════════════════════════════════════
class ImageCanvas(QLabel):
    """
    Widget basado en QLabel que renderiza la imagen y gestiona la interacción
    espacial del usuario (clics para puntos y arrastre para cajas).
    Realiza conversiones de coordenadas entre el espacio del widget (UI)
    y el espacio de píxeles de la imagen original.
    """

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

        # Estado de datos
        self._original_image: np.ndarray | None = None   # Imagen en RGB (H, W, 3)
        self._display_pixmap: QPixmap | None      = None # Pixmap base para dibujo
        self._mask: np.ndarray | None             = None # Máscara booleana (H, W)
        self._points_pos: list[tuple[int,int]]    = []   # Puntos positivos SAM
        self._points_neg: list[tuple[int,int]]    = []   # Puntos negativos SAM
        self._box: tuple[int,int,int,int] | None  = None # Bounding box objeto
        self._ignore_box: tuple[int,int,int,int] | None = None # Área gris 128
        
        # Estado de UI
        self._mode: str = "point"   # Modo actual: "point" | "box" | "negpoint" | "ignore"
        self._drawing_box: bool = False
        self._box_start: QPoint | None = None
        self._box_end:   QPoint | None = None

        # Configuración visual
        self.mask_alpha    = 0.45
        self.mask_color    = np.array([30, 144, 255], dtype=np.uint8)   # Azul SAM
        self.show_mask     = True
        self.show_points   = True

    def load_image(self, path: str):
        """Lee imagen de disco y resetea el estado de anotación."""
        img_bgr = cv2.imread(path)
        if img_bgr is None: return
        self._original_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.clear_prompts()
        self._update_display()

    def set_image_from_array(self, image_rgb: np.ndarray):
        """Establece la imagen directamente desde memoria (feed de cámara)."""
        self._original_image = image_rgb.copy()
        self._mask = None # Resetear máscara al cambiar frame
        self._update_display()

    def clear_prompts(self):
        """Limpia todas las anotaciones manuales y resultados de segmentación."""
        self._points_pos = []
        self._points_neg = []
        self._box = None
        self._ignore_box = None
        self._mask = None
        self._update_display()

    def set_mode(self, mode: str):
        """Cambia el modo de interacción del cursor."""
        self._mode = mode

    def set_mask(self, mask: np.ndarray):
        """Recibe y almacena el resultado de la inferencia de SAM."""
        self._mask = mask
        self._update_display()

    # ── lógica de dibujo ──────────────────────────────────────────────────────
    def _img_rect(self) -> QRect:
        """Obtiene el rectángulo ocupado por el Pixmap dentro del Label centrado."""
        if self.pixmap() is None: return QRect()
        return self.pixmap().rect()

    def _widget_to_image(self, wx, wy) -> tuple[int, int] | None:
        """
        Mapea coordenadas de pantalla (widget) a píxeles de la imagen original,
        teniendo en cuenta el escalado 'KeepAspectRatio' y el centrado.
        """
        if self._original_image is None or self.pixmap() is None: return None
        
        pw, ph = self.pixmap().width(), self.pixmap().height()
        lw, lh = self.width(), self.height()
        
        # Calcular márgenes del centrado
        ox = (lw - pw) // 2
        oy = (lh - ph) // 2
        
        # Conversión proporcional
        ix = int((wx - ox) * self._original_image.shape[1] / pw)
        iy = int((wy - oy) * self._original_image.shape[0] / ph)
        
        # Validar límites
        if 0 <= ix < self._original_image.shape[1] and 0 <= iy < self._original_image.shape[0]:
            return ix, iy
        return None

    def _image_to_widget(self, ix, iy) -> QPoint:
        """Transformación inversa: de píxel de imagen a posición en el widget."""
        pw, ph = self.pixmap().width(), self.pixmap().height()
        lw, lh = self.width(), self.height()
        ox, oy = (lw - pw) // 2, (lh - ph) // 2
        
        wx = int(ix * pw / self._original_image.shape[1]) + ox
        wy = int(iy * ph / self._original_image.shape[0]) + oy
        return QPoint(wx, wy)

    def _update_display(self):
        """
        Corazón del renderizado: compone la imagen base, la máscara semitransparente,
        los puntos SAM y las cajas de selección (Objeto e Ignore).
        """
        if self._original_image is None: return
        
        h, w = self._original_image.shape[:2]
        # Crear imagen base para Qt
        qimg = QImage(self._original_image.data, w, h, 3*w, QImage.Format_RGB888)
        base_pixmap = QPixmap.fromImage(qimg)
        
        # Escalar dinámicamente al tamaño actual de la ventana
        scaled = base_pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._display_pixmap = scaled.copy()
        
        # --- Capa 1: Máscara SAM (Alpha Blending) ---
        if self.show_mask and self._mask is not None:
            # Crear overlay RGBA
            mask_overlay = np.zeros((h, w, 4), dtype=np.uint8)
            mask_overlay[self._mask] = [*self.mask_color, int(255 * self.mask_alpha)]
            qmask = QImage(mask_overlay.data, w, h, 4*w, QImage.Format_RGBA8888)
            
            painter = QPainter(scaled)
            # Pintar máscara escalada sobre la imagen base
            painter.drawPixmap(0, 0, QPixmap.fromImage(qmask).scaled(
                scaled.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            painter.end()

        # --- Capa 2: Gráficos Vectoriales (Puntos y Cajas) ---
        painter = QPainter(scaled)
        painter.setRenderHint(QPainter.Antialiasing)

        if self.show_points:
            # Dibujar puntos de prompt
            for px, py in self._points_pos:
                wp = self._image_to_widget(px, py)
                # Offset para alinear con el pixmap interno
                rp = QPoint(wp.x() - self._img_rect().x(), wp.y() - self._img_rect().y())
                self._draw_point(painter, rp, positive=True)
            for px, py in self._points_neg:
                wp = self._image_to_widget(px, py)
                rp = QPoint(wp.x() - self._img_rect().x(), wp.y() - self._img_rect().y())
                self._draw_point(painter, rp, positive=False)

        # Dibujar Bounding Box principal (Azul)
        if self._box is not None:
            bx1,by1,bx2,by2 = self._box
            wp1, wp2 = self._image_to_widget(bx1, by1), self._image_to_widget(bx2, by2)
            r = self._img_rect()
            rect = QRect(wp1.x()-r.x(), wp1.y()-r.y(), wp2.x()-wp1.x(), wp2.y()-wp1.y())
            painter.setPen(QPen(QColor(PALETTE['accent_blue']), 2, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rect)

        # Dibujar Caja de Ignorar (Gris - Valor 128)
        if self._ignore_box is not None:
            bx1, by1, bx2, by2 = self._ignore_box
            wp1, wp2 = self._image_to_widget(bx1, by1), self._image_to_widget(bx2, by2)
            r = self._img_rect()
            rect = QRect(wp1.x()-r.x(), wp1.y()-r.y(), wp2.x()-wp1.x(), wp2.y()-wp1.y())
            painter.setPen(QPen(QColor(128, 128, 128), 2, Qt.DashLine))
            painter.setBrush(QBrush(QColor(128, 128, 128, 40))) # Sombreado gris
            painter.drawRect(rect)

        painter.end()
        self.setPixmap(scaled)

    def _draw_point(self, p: QPainter, pt: QPoint, positive: bool):
        """Dibuja un icono de punto (cruz para positivo, guion para negativo)."""
        color = QColor(PALETTE['accent_amber']) if positive else QColor(PALETTE['accent_red'])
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

        if self._mode in ["box", "ignore"]:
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
                    if self._mode == "box":
                        self._box = (x1,y1,x2,y2)
                        self.boxDrawn.emit(x1,y1,x2,y2)
                    else: # ignore
                        self._ignore_box = (x1,y1,x2,y2)
                    self._update_display()

    def _draw_temp_box(self):
        """Dibuja el box mientras el usuario lo arrastra."""
        if self._display_pixmap is None: return
        pm = self._display_pixmap.copy()
        p  = QPainter(pm)
        r  = self._img_rect()
        pen = QPen(QColor(PALETTE['accent_blue']), 2, Qt.DashLine)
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
#  WORKER — Inferencia en background (SOLID: SRP)
# ══════════════════════════════════════════════════════════════════════════════
class SAMWorker(QThread):
    """
    Hilo de ejecución secundario para realizar la inferencia de SAM sin congelar
    la interfaz de usuario (GUI). Comunicación mediante señales seguras.
    """
    mask_ready = pyqtSignal(np.ndarray, float)
    error_occurred = pyqtSignal(str)

    def __init__(self, service: SAMService, data: dict):
        super().__init__()
        self.service = service
        self.data = data

    def run(self):
        """Método ejecutado en el hilo secundario."""
        try:
            # Delegar la inferencia al servicio lógico
            mask, score = self.service.predict(
                self.data['image'],
                self.data['pos_pts'] + self.data['neg_pts'],
                ([1]*len(self.data['pos_pts'])) + ([0]*len(self.data['neg_pts'])),
                np.array(self.data['box']) if self.data['box'] is not None else None
            )
            # Notificar resultado a la UI
            self.mask_ready.emit(mask, score)
        except Exception as ex:
            self.error_occurred.emit(str(ex))


# ══════════════════════════════════════════════════════════════════════════════
#  VENTANA PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
class SAMFilmApp(QMainWindow):
    """
    Orquestador principal de la aplicación.
    Gestiona la composición de la UI, la conexión entre servicios (SAM, Cámara)
    y el flujo de trabajo del usuario (Captura -> Segmentación -> Exportación).
    """

    def __init__(self, model_path: str | None = None):
        super().__init__()
        self.setWindowTitle("SAM SEG — Film Noir Edition")
        self.setMinimumSize(1100, 720)
        self.setAcceptDrops(True) # Permitir arrastrar archivos a la ventana

        # Servicios y estado
        self.service:   SAMService    | None = None
        self.cam_svc:   CameraService | None = None
        self._worker:   SAMWorker     | None = None
        self._score:    float = 0.0
        self._model_path = model_path
        self._auto_segment = False

        self._build_ui()
        self.setStyleSheet(STYLESHEET)
        self._check_sam_installation()

        # Inicialización del servicio de cámara (OpenCV)
        self.cam_svc = CameraService()
        self.cam_svc.frame_ready.connect(self._on_camera_frame)
        self.cam_svc.error_occurred.connect(self._on_camera_error)

        # Cargar modelo inicial si se pasó por argumento
        if model_path:
            QTimer.singleShot(200, lambda: self._load_model(model_path))

    # ── UI Construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        """Construye la disposición jerárquica de widgets (Layouts)."""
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

        # Encabezado Cinematográfico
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

        # Sección de Modelo
        grp_model = QGroupBox("MODELO SAM")
        gm_lay = QVBoxLayout(grp_model)
        self.lbl_model = QLabel("Sin cargar")
        self.lbl_model.setObjectName("status_err")
        self.lbl_model.setWordWrap(True)
        self.btn_load_model = QPushButton("[ CARGAR MODELO ]")
        self.btn_load_model.clicked.connect(self._browse_model)
        self.pb_model = QProgressBar()
        self.pb_model.setRange(0,0) # Modo indeterminado
        self.pb_model.hide()
        gm_lay.addWidget(self.lbl_model)
        gm_lay.addWidget(self.btn_load_model)
        gm_lay.addWidget(self.pb_model)
        lv.addWidget(grp_model)

        # Sección de Adquisición (FR-1)
        grp_img = QGroupBox("FUENTE DE IMAGEN")
        gi_lay = QVBoxLayout(grp_img)
        self.btn_open = QPushButton("[ ABRIR ARCHIVO ]")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self._open_image)
        self.btn_camera = QPushButton("[ 📷 INICIAR CÁMARA ]")
        self.btn_camera.clicked.connect(self._toggle_camera)
        self.lbl_imginfo = QLabel("—")
        self.lbl_imginfo.setStyleSheet(f"color:{PALETTE['text_dim']}; font-size:10px;")
        gi_lay.addWidget(self.btn_open)
        gi_lay.addWidget(self.btn_camera)
        gi_lay.addWidget(self.lbl_imginfo)
        lv.addWidget(grp_img)

        # Sección de Interacción (Modos SAM e Ignore)
        grp_mode = QGroupBox("MODO DE SELECCIÓN")
        gmo_lay = QVBoxLayout(grp_mode)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems([
            "➕  Punto positivo",
            "➖  Punto negativo",
            "▭   Bounding box",
            "✖   Área a ignorar (128)",
        ])
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        gmo_lay.addWidget(self.combo_mode)

        self.chk_auto = QCheckBox("Segmentar al agregar punto")
        self.chk_auto.stateChanged.connect(lambda s: setattr(self, '_auto_segment', bool(s)))
        gmo_lay.addWidget(self.chk_auto)
        lv.addWidget(grp_mode)

        # Opciones de Visualización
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
        gv_lay.addWidget(self.chk_mask)
        gv_lay.addWidget(self.chk_points)
        gv_lay.addWidget(lbl_alpha)
        gv_lay.addWidget(self.sld_alpha)
        lv.addWidget(grp_vis)

        # Score de Confianza
        grp_score = QGroupBox("CONFIANZA")
        gs_lay = QVBoxLayout(grp_score)
        self.lbl_score = QLabel("—")
        self.lbl_score.setAlignment(Qt.AlignCenter)
        self.lbl_score.setStyleSheet(f"font-size:22px; color:{PALETTE['accent_amber']}; letter-spacing:3px;")
        gs_lay.addWidget(self.lbl_score)
        lv.addWidget(grp_score)

        lv.addStretch()

        # --- Panel Central (Lienzo) ---
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)

        # Toolbar Superior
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

        # El Canvas Interactivo
        self.canvas = ImageCanvas()
        self.canvas.setAcceptDrops(True)
        self.canvas.pointAdded.connect(self._on_point_added)
        self.canvas.boxDrawn.connect(self._on_box_drawn)

        cv.addWidget(toolbar)
        cv.addWidget(self.canvas)

        root.addWidget(left)
        root.addWidget(center)

        # Status Bar para feedback instantáneo
        sb = QStatusBar()
        sb.showMessage("Listo. Carga un modelo SAM y una imagen para comenzar.")
        self.setStatusBar(sb)

    # ── SAM installation check ────────────────────────────────────────────────
    def _check_sam_installation(self):
        """Informa al usuario si las dependencias de IA están presentes."""
        if not SAM_AVAILABLE:
            self.lbl_model.setText("⚠ SAM no instalado")
            self.lbl_model.setObjectName("status_warn")
        else:
            self.lbl_model.setText("SAM disponible · sin modelo")
            self.lbl_model.setObjectName("status_warn")

    # ── Carga de Modelo ───────────────────────────────────────────────────────
    def _browse_model(self):
        """Abre diálogo para seleccionar checkpoint .pth."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar checkpoint SAM", "",
            "PyTorch (*.pth *.pt);;Todos (*)"
        )
        if path: self._load_model(path)

    def _load_model(self, path: str):
        """Inicializa el SAMService. Se ejecuta en el hilo principal ya que es una carga puntual."""
        if not SAM_AVAILABLE: return

        self.lbl_model.setText("Cargando modelo…")
        self.btn_load_model.setEnabled(False)
        self.pb_model.show()
        QApplication.processEvents()

        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # Instanciar el servicio lógico
            self.service = SAMService(path, device=device)

            short_name = Path(path).name
            self.lbl_model.setText(f"✓ {short_name}\n({device.upper()})")
            self.lbl_model.setObjectName("status_ok")
            self._update_ui_state()
        except Exception as ex:
            self.lbl_model.setText(f"Error: {ex}")
            self.lbl_model.setObjectName("status_err")
        finally:
            self.pb_model.hide()
            self.btn_load_model.setEnabled(True)

    # ── Gestión de Cámara ─────────────────────────────────────────────────────
    def _toggle_camera(self):
        """Inicia o detiene el stream de video de OpenCV."""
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

    def _on_camera_frame(self, frame: np.ndarray):
        """Slot que recibe frames desde el CameraService."""
        self.canvas.set_image_from_array(frame)
        h, w = frame.shape[:2]
        self.lbl_imginfo.setText(f"CAM LIVE\n{w}×{h} px")

    def _on_camera_error(self, msg: str):
        """Manejo de errores de hardware de cámara."""
        self.statusBar().showMessage(f"Error cámara: {msg}")
        self.cam_svc.stop()
        self.btn_camera.setText("[ 📷 INICIAR CÁMARA ]")
        self.btn_open.setEnabled(True)

    # ── Gestión de Archivos ───────────────────────────────────────────────────
    def _open_image(self):
        """Abre diálogo para cargar imagen estática."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir imagen", "",
            "Imágenes (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;Todos (*)"
        )
        if path: self._load_image(path)

    def _load_image(self, path: str):
        """Carga la imagen al canvas y actualiza metadata."""
        self.canvas.load_image(path)
        img = self.canvas.image
        h, w = img.shape[:2]
        self.lbl_imginfo.setText(f"{Path(path).name}\n{w}×{h} px")
        self._update_ui_state()

    def _update_ui_state(self):
        """Habilita/Deshabilita botones según el estado de carga de datos."""
        has_reqs = self.service is not None and self.canvas.image is not None
        self.btn_segment.setEnabled(has_reqs)

    # ── Interacción ───────────────────────────────────────────────────────────
    def _on_mode_changed(self, idx: int):
        """Cambia el comportamiento del ratón en el canvas."""
        modes = ["point", "negpoint", "box", "ignore"]
        self.canvas.set_mode(modes[idx])

    def _on_point_added(self, x, y, positive):
        """Callback ejecutado cuando el usuario hace clic en el canvas."""
        if self._auto_segment:
            self._run_segment()

    def _on_box_drawn(self, x1, y1, x2, y2):
        """Callback ejecutado cuando el usuario termina de dibujar una caja."""
        if self._auto_segment:
            self._run_segment()

    # ── Inferencia SAM ────────────────────────────────────────────────────────
    def _run_segment(self):
        """
        Inicia el proceso de segmentación en un hilo secundario.
        Prepara el diccionario de datos 'prompts' para el Worker.
        """
        if self.service is None or self.canvas.image is None:
            return

        pos, neg = self.canvas.points
        if not pos and not neg and self.canvas.box is None:
            return # Nada que segmentar

        self.btn_segment.setEnabled(False)
        self.pb_inference.show()

        data = {
            'image':   self.canvas.image,
            'pos_pts': pos,
            'neg_pts': neg,
            'box':     self.canvas.box
        }

        # Lanzar el hilo de trabajo (Worker)
        self._worker = SAMWorker(self.service, data)
        self._worker.mask_ready.connect(self._on_mask_ready)
        self._worker.error_occurred.connect(self._on_sam_error)
        self._worker.start()

    def _on_mask_ready(self, mask: np.ndarray, score: float):
        """Slot que recibe la máscara calculada desde el Worker."""
        self.canvas.set_mask(mask)
        self._score = score
        pct = int(score * 100)
        self.lbl_score.setText(f"{pct}%")

        # Color dinámico según la confianza del modelo
        color = PALETTE['green_ok'] if pct > 80 else PALETTE['accent_amber'] if pct > 50 else PALETTE['accent_red']
        self.lbl_score.setStyleSheet(f"font-size:28px; color:{color}; letter-spacing:3px;")

        self.pb_inference.hide()
        self.btn_segment.setEnabled(True)

    def _on_sam_error(self, msg: str):
        """Slot para manejar excepciones ocurridas durante la inferencia."""
        QMessageBox.critical(self, "Error SAM", msg)
        self.pb_inference.hide()
        self.btn_segment.setEnabled(True)

    # ── Exportación (FR-2) ────────────────────────────────────────────────────
    def _export_mask(self):
        """
        Guarda la máscara final en disco cumpliendo los requisitos FR-2.1, 2.2 y 2.3.
        Valores: 255 (Objeto), 0 (Fondo), 128 (Ignorar).
        """
        mask = self.canvas.mask
        if mask is None:
            QMessageBox.information(self, "Sin máscara", "Primero genera una máscara con clics.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Guardar máscara 8-bit", "mascara.png", "PNG (*.png)")
        if path:
            # 1. Convertir máscara binaria de SAM a uint8 (Objeto=255, Fondo=0)
            final_mask = (mask * 255).astype(np.uint8)

            # 2. Aplicar área a ignorar (Valor 128) si el usuario definió una caja
            ibox = self.canvas._ignore_box
            if ibox is not None:
                x1, y1, x2, y2 = ibox
                final_mask[y1:y2, x1:x2] = 128

            # Guardar usando Pillow para asegurar formato 8-bit grayscale
            mask_img = Image.fromarray(final_mask)
            mask_img.save(path)
            self.statusBar().showMessage(f"Máscara exportada: {path}")

    # ── Miscelánea ────────────────────────────────────────────────────────────
    def _clear_prompts(self):
        """Limpia el estado visual y de datos."""
        self.canvas.clear_prompts()
        self.lbl_score.setText("—")
        self.lbl_score.setStyleSheet(f"font-size:22px; color:{PALETTE['accent_amber']}; letter-spacing:3px;")

    def _on_vis_changed(self):
        """Toggle para mostrar/ocultar capas visuales."""
        self.canvas.show_mask   = self.chk_mask.isChecked()
        self.canvas.show_points = self.chk_points.isChecked()
        if self.canvas.image is not None:
            self.canvas._update_display()

    def _on_alpha_changed(self, val: int):
        """Ajusta la opacidad de la máscara azul."""
        self.canvas.mask_alpha = val / 100.0
        if self.canvas.mask is not None:
            self.canvas._update_display()

    # ── Drag & Drop Events ────────────────────────────────────────────────────
    def dragEnterEvent(self, e):
        """Valida archivos al arrastrarlos a la ventana."""
        if e.mimeData().hasUrls(): e.acceptProposedAction()

    def dropEvent(self, e):
        """Carga automáticamente modelos o imágenes según la extensión."""
        urls = e.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.pth','.pt')):
                self._load_model(path)
            elif path.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff','.webp')):
                self._load_image(path)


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
    pal.setColor(QPalette.Window,          QColor(PALETTE['bg_main']))
    pal.setColor(QPalette.WindowText,      QColor(PALETTE['text_main']))
    pal.setColor(QPalette.Base,            QColor(PALETTE['bg_secondary']))
    pal.setColor(QPalette.AlternateBase,   QColor(PALETTE['bg_tertiary']))
    pal.setColor(QPalette.ToolTipBase,     QColor(PALETTE['bg_secondary']))
    pal.setColor(QPalette.ToolTipText,     QColor(PALETTE['text_main']))
    pal.setColor(QPalette.Text,            QColor(PALETTE['text_main']))
    pal.setColor(QPalette.Button,          QColor(PALETTE['bg_tertiary']))
    pal.setColor(QPalette.ButtonText,      QColor(PALETTE['text_main']))
    pal.setColor(QPalette.BrightText,      QColor(PALETTE['text_bright']))
    pal.setColor(QPalette.Highlight,       QColor(PALETTE['accent_amber']))
    pal.setColor(QPalette.HighlightedText, QColor(PALETTE['bg_main']))
    app.setPalette(pal)

    win = SAMFilmApp(model_path=args.model)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
