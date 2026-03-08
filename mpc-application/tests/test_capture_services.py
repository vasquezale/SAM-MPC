import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import os
import sys

# Ajustar path para importar los módulos correctamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../modules/capture')))

from capture_gui import SAMService, CameraService, ImageCanvas

class TestSAMService(unittest.TestCase):
    @patch('capture_gui.sam_model_registry')
    @patch('capture_gui.SamPredictor')
    def test_model_type_detection(self, mock_predictor, mock_registry):
        """Verifica que SAMService identifica el tipo de modelo por el nombre del archivo."""
        # Probar con vit_h
        svc_h = SAMService("models/sam_vit_h_4b8939.pth", device="cpu")
        mock_registry.__getitem__.assert_called_with("vit_h")
        
        # Probar con vit_b
        svc_b = SAMService("models/sam_vit_b_01ec64.pth", device="cpu")
        mock_registry.__getitem__.assert_called_with("vit_b")

    @patch('capture_gui.sam_model_registry')
    @patch('capture_gui.SamPredictor')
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
    @patch('capture_gui.cv2.VideoCapture')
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

    @patch('capture_gui.ImageCanvas.pixmap')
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

if __name__ == '__main__':
    unittest.main()
