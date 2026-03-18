# 🎬 SAM Film Noir — Estación de Trabajo MPC

Este repositorio contiene un ecosistema modular avanzado para la creación de datasets de segmentación y el entrenamiento de **Mapas de Probabilidad de Color (MPC)**. La aplicación integra el modelo **Segment Anything (SAM)** de Meta con una interfaz cinematográfica.

##  Flujo de Trabajo (End-to-End)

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

##  Guía de Uso Rápido

### Lanzar Captura
```bash
uv run capture_app.py --model models/sam_vit_b_01ec64.pth
```

### Entrenar Modelo GMM
```bash
# Entrenamiento estándar (Proyecta R^5 -> R^3 usando matriz A)
uv run train_app.py --type gmm --k 4 --lambda 0.01

# Entrenamiento en alta dimensión (Usa R,G,B,x,y directamente)
uv run train_app.py --type gmm --k 6 --no-project
```

### Ejecutar Inferencia con Refinamiento
```bash
# Inferencia con Refinamiento Bayesiano para suavizar la máscara
uv run infer_app.py --model models/model.npz --iterations 5 --sigma 1.0
```

### Visualización Científica (Avanzado)
Herramienta para inspeccionar las distribuciones aprendidas en el espacio de color y posición:
```bash
# Inspección total: Genera una cuadrícula con todos los pares de dimensiones (RGBxy)
uv run view_app.py --model models/model.npz --all-pairs

# Análisis de Color 3D: Proyección interactiva en cubo RGB
uv run view_app.py --model models/model.npz --dims R G B

# Comparativa: Visualizar la distribución del Fondo (Background)
uv run view_app.py --model models/model.npz --class background --all-pairs

# Modo No-Interactivo: Guardar diagnóstico para el reporte
uv run view_app.py --model models/model.npz --all-pairs --save diagnostic_plot.png
```

### Generar Reporte de Tarea
```bash
uv run scripts/generate_results.py
```

## 📖 Referencia de CLI

A continuación se detallan todas las opciones disponibles para cada aplicación. Haz clic en cada sección para expandirla.

<details>
<summary><b>capture_app.py</b> — Anotación asistida por SAM</summary>

```text
usage: capture_app.py [-h] --model MODEL [--data DATA] [--border BORDER]

options:
  -h, --help       show this help message and exit
  --model MODEL    Ruta al checkpoint .pth de SAM
  --data DATA      Directorio raiz de datos
  --border BORDER  Ancho del borde morfologico (px)
```
</details>

<details>
<summary><b>train_app.py</b> — Entrenamiento de modelos GMM e Histograma</summary>

```text
usage: train_app.py [-h] [--data DATA] [--model MODEL]
                    [--type {gmm,histogram}] [--k K] [--lambda LAMBDA_REG]
                    [--lr LR] [--iter N_ITER] [--seed SEED] [--no-project]
                    [--plot-history PLOT_HISTORY]

options:
  -h, --help            show this help message and exit
  --data DATA           Root data directory (default: ./data)
  --model MODEL         Output model path
  --type {gmm,histogram}
                        Model type (default: gmm)
  --k K                 GMM components (default: 4)
  --lambda LAMBDA_REG   Regularisation weight (default: 0.01)
  --lr LR               Learning rate (default: 0.001)
  --iter N_ITER         GD iterations (default: 100)
  --seed SEED           Random seed (default: 42)
  --no-project          Skip projection A (use z in R^5)
  --plot-history PLOT_HISTORY
                        Path to save training cost history plot.
```
</details>

<details>
<summary><b>infer_app.py</b> — Inferencia en tiempo real</summary>

```text
usage: infer_app.py [-h] --model MODEL [--camera CAMERA] [--no-project]
                    [--iterations ITERATIONS] [--kernel-size KERNEL_SIZE]
                    [--sigma SIGMA] [--fps-limit FPS_LIMIT] [--width WIDTH]
                    [--height HEIGHT]

options:
  -h, --help            show this help message and exit
  --model MODEL         Path to trained model (.npz)
  --camera CAMERA       Camera device index (default: 0)
  --no-project          Disable projection matrix (use 5D features)
  --iterations ITERATIONS
                        Bayesian refinement iterations (default: 0)
  --kernel-size KERNEL_SIZE
                        Gaussian kernel size for refinement (default: 5)
  --sigma SIGMA         Gaussian sigma for refinement (default: 1.0)
  --fps-limit FPS_LIMIT
                        Limit FPS (0 = no limit, default: 0)
  --width WIDTH         Camera frame width (default: 640)
  --height HEIGHT       Camera frame height (default: 480)
```
</details>

<details>
<summary><b>view_app.py</b> — Visualización de distribuciones</summary>

```text
usage: view_app.py [-h] --model MODEL [--type {gmm,histogram,auto}]
                   [--class {object,background,bg}] [--dims DIMS [DIMS ...]]
                   [--all-pairs] [--save SAVE] [--interactive]

options:
  -h, --help            show this help message and exit
  --model MODEL         Path to trained model (.npz)
  --type {gmm,histogram,auto}
                        Model type (auto-detect if not specified)
  --class {object,background,bg}
                        Which class to visualize
  --dims DIMS [DIMS ...]
                        Dimensions to visualize (e.g., R G B)
  --all-pairs           Show all 2D dimension pairs
  --save SAVE           Save figure to file
  --interactive         Show interactive plot (default: True)
```
</details>

---
**Nota Técnica**: El sistema de visualización GMM utiliza un rango dinámico de **3-sigma** para garantizar que las distribuciones sean visibles independientemente de su varianza, y el motor de inferencia ha sido corregido para alinear las coordenadas espaciales con el entrenamiento.
