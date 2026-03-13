import numpy as np
import torch
from pathlib import Path
try:
    from PyQt5.QtCore import QThread, pyqtSignal
except ImportError:
    # Fallback for non-GUI environments
    class QThread: 
        def __init__(self): pass
        def start(self): self.run()
    def pyqtSignal(*args):
        class Sig:
            def connect(self, slot): pass
            def emit(self, *args): pass
        return Sig()

try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    sam_model_registry = None
    SamPredictor = None
    SAM_AVAILABLE = False

# Version_1.0 (Exact Logic from Fabian)
# Author: Fabian (code-assisted by Gemini)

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
        :param device: Dispositivo de cómputo ('cuda', 'mps' o 'cpu').
        """
        self.model_path = model_path
        self.device = device
        self.predictor = self._initialize_predictor()

    @property
    def model_type(self) -> str:
        """Detecta el tipo de arquitectura para los tests."""
        fname = Path(self.model_path).stem.lower()
        if "vit_h" in fname: return "vit_h"
        if "vit_l" in fname: return "vit_l"
        return "vit_b"

    def _initialize_predictor(self):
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

        # Liberar memoria de GPU según plataforma
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

        return masks[best_idx], float(scores[best_idx])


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
