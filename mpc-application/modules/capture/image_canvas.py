# [MODULO: modules/capture/image_canvas.py | v2.0]
from typing import Optional
import numpy as np
import cv2
from PyQt5.QtWidgets import QLabel, QSizePolicy
from PyQt5.QtCore import Qt, pyqtSignal, QPoint, QRect
from PyQt5.QtGui import QPixmap, QImage, QColor, QPainter, QPen, QBrush

from modules.capture.styles import PALETTE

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
        self._original_image: Optional[np.ndarray] = None   # Imagen en RGB (H, W, 3)
        self._display_pixmap: Optional[QPixmap]      = None # Pixmap base para dibujo
        self._mask: Optional[np.ndarray]             = None # Máscara booleana (H, W)
        self._points_pos: list[tuple[int,int]]    = []   # Puntos positivos SAM
        self._points_neg: list[tuple[int,int]]    = []   # Puntos negativos SAM
        self._box: Optional[tuple]  = None # Bounding box objeto
        self._ignore_box: Optional[tuple] = None # Área gris 128
        
        # Estado de UI
        self._mode: str = "point"   # Modo actual: "point" | "box" | "negpoint" | "ignore"
        self._drawing_box: bool = False
        self._box_start: Optional[QPoint] = None
        self._box_end:   Optional[QPoint] = None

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

    def _widget_to_image(self, wx, wy) -> Optional[tuple]:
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
    def image(self) -> Optional[np.ndarray]:
        return self._original_image

    @property
    def points(self) -> tuple[list, list]:
        return self._points_pos, self._points_neg

    @property
    def box(self) -> Optional[tuple]:
        return self._box

    @property
    def mask(self) -> Optional[np.ndarray]:
        return self._mask
