import cv2
import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal, QTimer

# Version_1.0
# Author: Fabian (code-assisted by Gemini)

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
        """Indica si el stream de video está en ejecución."""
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
