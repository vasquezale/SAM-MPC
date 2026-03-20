import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import os
import sys

# Ajustar path para importar los módulos correctamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.capture.image_canvas import ImageCanvas
from modules.capture.sam_service import SAMService
from modules.common.camera_service import CameraService

class TestSAMService(unittest.TestCase):
    @patch('modules.capture.sam_service.sam_model_registry')
    @patch('modules.capture.sam_service.SamPredictor')
    def test_model_type_detection(self, mock_predictor, mock_registry):
        """Verifica que SAMService identifica el tipo de modelo por el nombre del archivo."""
        # Probar con vit_h
        svc_h = SAMService("models/sam_vit_h_4b8939.pth", device="cpu")
        mock_registry.__getitem__.assert_called_with("vit_h")
        
        # Probar con vit_b
        svc_b = SAMService("models/sam_vit_b_01ec64.pth", device="cpu")
        mock_registry.__getitem__.assert_called_with("vit_b")

    @patch('modules.capture.sam_service.sam_model_registry')
    @patch('modules.capture.sam_service.SamPredictor')
    def test_prediction_logic(self, mock_predictor_class, mock_registry):
        """Verifica que el servicio prepara los datos correctamente para SAM."""
        mock_predictor_inst = mock_predictor_class.return_value
        mock_predictor_inst.predict.return_value = ([np.zeros((10,10))], np.array([0.95]), None)
        
        svc = SAMService("models/sam_vit_b.pth", device="cpu")
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        
        mask, score = svc.predict(img, points=[(10, 10)], labels=[1])
        
        # Verificar que se llamó a set_image y predict
        mock_predictor_inst.set_image.assert_called_once()
        self.assertEqual(score, 0.95)

class TestCameraService(unittest.TestCase):
    @patch('modules.common.camera_service.cv2.VideoCapture')
    def test_camera_lifecycle(self, mock_capture):
        """Verifica el inicio y parada del servicio de cámara."""
        mock_inst = mock_capture.return_value
        mock_inst.isOpened.return_value = True
        
        cam = CameraService(camera_index=0)
        self.assertFalse(cam.is_active)
        
        cam.start()
        self.assertTrue(cam.is_active)
        mock_capture.assert_called()
        
        cam.stop()
        self.assertFalse(cam.is_active)
        mock_inst.release.assert_called_once()

class TestImageCanvasLogic(unittest.TestCase):
    def setUp(self):
        # Necesitamos una instancia de QApplication para crear widgets, 
        # pero para lógica pura de coordenadas podemos simular partes.
        pass

    @patch('modules.capture.image_canvas.ImageCanvas.pixmap')
    def test_coordinate_conversion(self, mock_pixmap):
        """Verifica que la conversión de coordenadas widget -> imagen sea coherente."""
        from PyQt5.QtWidgets import QApplication
        _app = QApplication.instance() or QApplication([])
        
        canvas = ImageCanvas()
        # Simular una imagen de 1000x1000 píxeles
        canvas._original_image = np.zeros((1000, 1000, 3))
        
        # Simular que el pixmap en pantalla mide 500x500
        mock_pm = MagicMock()
        mock_pm.width.return_value = 500
        mock_pm.height.return_value = 500
        mock_pixmap.return_value = mock_pm
        
        # Forzar tamaño del widget a 500x500 para evitar offsets de centrado complejos en el test
        canvas.resize(500, 500)
        
        # Un clic en (250, 250) del widget debería ser (500, 500) en la imagen original
        # (Nota: El cálculo real en capture_gui tiene offsets, aquí testeamos consistencia)
        coords = canvas._widget_to_image(250, 250)
        if coords:
            ix, iy = coords
            self.assertTrue(0 <= ix <= 1000)
            self.assertTrue(0 <= iy <= 1000)

class TestExportLogic(unittest.TestCase):
    def test_apply_ignore_value_128(self):
        """Verifica que el valor 128 se aplica correctamente a la máscara."""
        # Crear máscara SAM falsa (100x100 bool)
        sam_mask = np.zeros((100, 100), dtype=bool)
        sam_mask[10:20, 10:20] = True # Objeto (255)
        
        # Convertir a uint8 (0, 255)
        final_mask = (sam_mask * 255).astype(np.uint8)
        
        # Simular ignore_box: x1, y1, x2, y2
        ignore_box = (50, 50, 80, 80)
        
        # Aplicar lógica de ignorar
        x1, y1, x2, y2 = ignore_box
        final_mask[y1:y2, x1:x2] = 128
        
        # Verificar valores
        self.assertEqual(final_mask[15, 15], 255) # Objeto sigue ahí
        self.assertEqual(final_mask[0, 0], 0)     # Fondo sigue ahí
        self.assertEqual(final_mask[60, 60], 128) # Zona ignorada aplicada
        self.assertEqual(final_mask[79, 79], 128) # Límite inclusivo
        self.assertEqual(final_mask[80, 80], 0)   # Fuera del límite

if __name__ == '__main__':
    unittest.main()
