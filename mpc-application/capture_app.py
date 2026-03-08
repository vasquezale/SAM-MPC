# [PUNTO DE ENTRADA: mpc-application/capture_app.py]
import sys
import os
import argparse
from PyQt5.QtWidgets import QApplication

# Asegurar que el directorio de módulos sea visible
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.capture.capture_gui_modular import CaptureApp

def main() -> None:
    """Parse CLI arguments and launch the GUI."""
    parser = argparse.ArgumentParser(
        description="SAM capture Film Noir Edition",
    )
    parser.add_argument(
        "--model", required=True,
        help="Ruta al checkpoint .pth de SAM",
    )
    parser.add_argument(
        "--data", default="./data",
        help="Directorio raiz de datos",
    )
    parser.add_argument(
        "--border", type=int, default=5,
        help="Ancho del borde morfologico (px)",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    
    # La clase CaptureApp ahora tiene la lógica exacta de Fabian
    win = CaptureApp(
        model_path=args.model,
        data_dir=args.data,
        border_px=args.border
    )
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
