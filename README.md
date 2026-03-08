# 🎬 SAM Film Noir — Estación de Trabajo MPC

Este repositorio contiene un ecosistema modular avanzado para la creación de datasets de segmentación y el entrenamiento de **Mapas de Probabilidad de Color (MPC)**. La aplicación integra el modelo **Segment Anything (SAM)** de Meta con una interfaz cinematográfica.

## 🚀 Flujo de Trabajo (End-to-End)

1.  **Captura Inteligente (`capture_app.py`)**: Captura imágenes desde la webcam o cárgalas desde el disco. Genera máscaras de alta precisión usando prompts de IA.
2.  **Curación de Datos**: La app genera automáticamente máscaras de 3 valores (**0: Fondo, 255: Objeto, 128: Borde/Ignorar**) usando operadores morfológicos.
3.  **Entrenamiento (`train.py`)**: Procesa el dataset generado para calcular histogramas 3D y modelos de color.
4.  **Validación (`showhistograms.py`)**: Visualiza la separación de clases en el espacio de color.

## 📁 Arquitectura Modular (`mpc-application/`)

El proyecto ha sido refactorizado siguiendo principios **SOLID** para asegurar mantenibilidad y testeabilidad:

*   **`capture_app.py`**: Orquestador principal de la interfaz gráfica (PyQt5).
*   **`modules/capture/`**: Núcleo de interacción. Contiene el lienzo dinámico (`ImageCanvas`), el servicio de inferencia (`SAMService`) y los estilos "Film Noir".
*   **`modules/common/`**: Servicios compartidos, incluyendo la gestión asíncrona de cámara.
*   **`modules/train/`**: Lógica matemática de los **GMM (Gaussian Mixture Models)** y entrenamiento de histogramas.
*   **`shared/`**: Validaciones críticas, contratos de datos y matrices de proyección.
*   **`tests/`**: Suite completa de 35 pruebas unitarias que garantizan la integridad del sistema.

## 🛠️ Instalación y Configuración

### 1. Preparar el Entorno
Recomendamos el uso de **`uv`** para una gestión de dependencias ultra-rápida:
```bash
cd mpc-application
./setup_env_uv.sh
```

### 2. Descargar Modelos SAM
Ejecuta el script de automatización para obtener los checkpoints de PyTorch:
```bash
./download_sam.sh
```

## 🖥️ Guía de Uso

### Lanzar la Aplicación de Captura
```bash
uv run capture_app.py --model models/sam_vit_b_01ec64.pth
```

**Interacción en el Canvas:**
*   **Puntos**: Click para añadir guía positiva (Ámbar) o negativa (Rojo).
*   **Cajas**: Arrastra para definir el área del objeto (Azul) o zonas a ignorar (Gris - 128).
*   **Auto-segmentar**: Activa el checkbox para ver resultados en tiempo real tras cada clic.
*   **Atajos**: `SPACE` (Congelar), `ENTER` (Guardar), `ESC` (Limpiar).

### Entrenamiento de Modelos
Una vez capturadas las imágenes en la carpeta por defecto `./data`:
```bash
uv run modules/train/train.py
```
