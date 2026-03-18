# 🎬 SAM Film Noir — Estación de Trabajo MPC

Este repositorio contiene un ecosistema modular avanzado para la creación de datasets de segmentación y el entrenamiento de **Mapas de Probabilidad de Color (MPC)**. La aplicación integra el modelo **Segment Anything (SAM)** de Meta con una interfaz cinematográfica.

## 🚀 Flujo de Trabajo (End-to-End)

1.  **Captura Inteligente (`capture_app.py`)**: Captura imágenes desde la webcam o cárgalas desde el disco. Genera máscaras de alta precisión usando prompts de IA (SAM).
2.  **Curación de Datos**: La app genera automáticamente máscaras de 3 valores (**0: Fondo, 255: Objeto, 128: Borde/Ignorar**) usando operadores morfológicos.
3.  **Entrenamiento (`train_app.py`)**: Procesa el dataset para entrenar modelos de **GMM (Gaussian Mixture Models)** e Histogramas, con proyección de color opcional (matriz A). Genera una **curva de aprendizaje** para diagnosticar la convergencia del costo.
4.  **Inferencia en Tiempo Real (`infer_app.py`)**: Aplica el modelo entrenado sobre el flujo de la cámara para segmentar el objeto en tiempo real.
5.  **Visualización GMM (`view_app.py`)**: Herramienta interactiva para visualizar las distribuciones GMM en el espacio de color (3D o marginales 2D con rango 3-sigma).
6.  **Generación de Resultados (`scripts/generate_results.py`)**: Automatiza la creación de gráficas y tablas para el informe final (`RESULTS.md`).

## 📁 Arquitectura Modular (`mpc-application/`)

El proyecto ha sido refactorizado siguiendo principios **SOLID** y una arquitectura de servicios:

*   **`capture_app.py`, `train_app.py`, `infer_app.py`, `view_app.py`**: Puntos de entrada de las aplicaciones principales.
*   **`modules/capture/`**: Interfaz de anotación (ImageCanvas) y servicio de inferencia SAM.
*   **`modules/train/`**: Implementación matemática de GMM (gradiente descendente), Histogramas y serialización atómica de modelos.
*   **`modules/infer/`**: Motores de inferencia optimizados para segmentación en tiempo real.
*   **`modules/view/`**: Lógica de visualización científica para modelos probabilísticos.
*   **`shared/`**: Contratos de datos (validación estricta), funciones de proyección y utilidades comunes.
*   **`tests/`**: Suite completa de **94 pruebas automatizadas** que garantizan la integridad matemática y funcional. Incluye benchmarks de rendimiento con `pytest-benchmark`.

## 🛠️ Instalación y Configuración

### 1. Preparar el Entorno
Utilizamos **`uv`** para una gestión de dependencias ultra-rápida y entornos virtuales aislados:
```bash
cd mpc-application
chmod +x setup_env_uv.sh
./setup_env_uv.sh
```

### 2. Descargar Modelos SAM
Obtén los checkpoints oficiales de Meta (por defecto descarga `vit_b` para mayor velocidad):
```bash
./download_sam.sh
```

## 🖥️ Guía de Uso Rápido

### Lanzar Captura
```bash
uv run capture_app.py --model models/sam_vit_b_01ec64.pth
```

### Entrenar Modelo GMM
```bash
uv run train_app.py --type gmm --k 4 --lambda 0.01
```

### Ejecutar Inferencia GMM
```bash
uv run infer_app.py --model models/model.npz
```

### Visualizar Modelo
```bash
uv run view_app.py --model models/model.npz
```

### Generar Reporte de Tarea
```bash
uv run scripts/generate_results.py
```

---
**Nota Técnica**: El sistema de visualización GMM utiliza un rango dinámico de **3-sigma** para garantizar que las distribuciones sean visibles independientemente de su varianza, y el motor de inferencia ha sido corregido para alinear las coordenadas espaciales con el entrenamiento.
