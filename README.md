# SAM Film Noir — Estacion de Trabajo MPC

Este repositorio contiene un ecosistema modular para la creacion de datasets de segmentacion y el entrenamiento de **Mapas de Probabilidad de Color (MPC)**. Integra el modelo **Segment Anything (SAM)** de Meta para anotacion automatica de mascaras.

## Flujo de Trabajo (End-to-End)

1. **Captura (`capture_app.py`)**: Captura imagenes desde la webcam o las carga desde disco. Genera mascaras de alta precision usando prompts de IA (SAM). Produce mascaras de 3 valores (0: Fondo, 255: Objeto, 128: Borde/Ignorar) via operadores morfologicos.
2. **Entrenamiento (`train_app.py`)**: Entrena modelos GMM o Histograma sobre el dataset capturado. Soporta proyeccion al espacio nulo (R^5 -> R^3 via matriz A) o modo de alta dimension (R^5 directo). Genera curva de aprendizaje y monitorea separacion minima entre medias (NFR-3).
3. **Inferencia (`infer_app.py`)**: Aplica el modelo entrenado sobre el flujo de camara en tiempo real (>= 10 FPS). Soporta refinamiento Bayesiano iterativo para suavizar la mascara de probabilidad.
4. **Visualizacion (`view_app.py`)**: Inspecciona las distribuciones aprendidas. Genera graficas 2D/3D de marginals GMM o histogramas para cualquier par de dimensiones.

## Arquitectura Modular (`mpc-application/`)

```
capture_app.py      — Anotacion asistida por SAM (PyQt5 GUI)
train_app.py        — Entrenamiento GMM / Histograma
infer_app.py        — Inferencia en tiempo real + refinamiento Bayesiano
view_app.py         — Visualizacion de distribuciones entrenadas
modules/
  capture/          — ImageCanvas, SAMService, MaskSaver
  train/            — GMMModel, HistogramModel, gradiente analitico, serializador
  infer/            — GMMInference, HistogramInference, BayesianRefiner
  view/             — GMMViewer, HistogramViewer
shared/             — Contratos de datos, matriz de proyeccion A
tests/              — 78 pruebas automatizadas (pytest)
```

## Instalacion

```bash
cd mpc-application
chmod +x setup_env_uv.sh
./setup_env_uv.sh          # crea .venv con todas las dependencias
./download_sam.sh          # descarga checkpoint SAM vit_b (~375 MB)
```

## Guia de Uso Rapido

### 1. Captura de imagenes y mascaras

```bash
# Lanzar GUI de captura (requiere camara y SAM checkpoint)
uv run capture_app.py --model models/sam_vit_b_01ec64.pth

# Directorio de datos personalizado y borde morfologico de 8 px
uv run capture_app.py --model models/sam_vit_b_01ec64.pth --data ./mi_dataset --border 8
```

### 2. Entrenamiento

```bash
# GMM estandar: proyecta R^5 -> R^3 via matriz A (recomendado)
uv run train_app.py --type gmm --k 4 --lambda 0.01

# GMM en espacio completo R^5 (sin proyeccion)
uv run train_app.py --type gmm --k 6 --no-project

# GMM con hiperparametros personalizados y guardado de curva
uv run train_app.py --type gmm --k 4 --lambda 0.005 --lr 0.002 --iter 200 \
    --plot-history models/mi_curva.png

# GMM con umbral de separacion NFR-3 estricto
uv run train_app.py --type gmm --k 4 --delta-min 0.2

# Histograma con bins por defecto (32 color, 3 espacial)
uv run train_app.py --type histogram

# Histograma con bins personalizados
uv run train_app.py --type histogram --bins-color 16 --bins-spatial 4

# Guardar modelo en ruta personalizada
uv run train_app.py --type gmm --k 4 --model models/mi_modelo.npz
```

### 3. Inferencia en tiempo real

```bash
# Inferencia basica (sin refinamiento)
uv run infer_app.py --model models/model.npz

# Con refinamiento Bayesiano iterativo (FR-14)
uv run infer_app.py --model models/model.npz --iterations 5 --sigma 1.0

# Modelo 5D (entrenado con --no-project)
uv run infer_app.py --model models/model_5d.npz --no-project

# Histograma con camara secundaria y resolucion personalizada
uv run infer_app.py --model models/model_hist.npz --camera 1 --width 1280 --height 720

# Limitar FPS y ajustar kernel de suavizado
uv run infer_app.py --model models/model.npz --iterations 3 --kernel-size 9 \
    --sigma 2.0 --fps-limit 15

# Controles interactivos durante inferencia:
#   +/-    aumentar/reducir iteraciones de refinamiento
#   [/]    disminuir/aumentar sigma del kernel Gaussiano
#   q/ESC  salir
```

### 4. Visualizacion de distribuciones

```bash
# Todos los pares 2D (objeto, auto-detecta tipo)
uv run view_app.py --model models/model.npz --all-pairs

# Par especifico de dimensiones R y G
uv run view_app.py --model models/model.npz --dims R G

# Tres dimensiones (plot 3D de componentes)
uv run view_app.py --model models/model.npz --dims R G B

# Visualizar clase fondo en vez de objeto
uv run view_app.py --model models/model.npz --class background --all-pairs

# Modelo 5D: usar dimensiones espaciales
uv run view_app.py --model models/model_5d.npz --dims x y

# Guardar figura sin abrir ventana interactiva
uv run view_app.py --model models/model.npz --all-pairs --save diagnostico.png

# Forzar tipo de modelo (sin auto-deteccion)
uv run view_app.py --model models/model.npz --type gmm --dims R G --save out.png
```

## Referencia Completa de CLI

<details>
<summary><b>capture_app.py</b> — Anotacion asistida por SAM</summary>

```text
usage: capture_app.py [-h] --model MODEL [--data DATA] [--border BORDER]

options:
  -h, --help       show this help message and exit
  --model MODEL    Ruta al checkpoint .pth de SAM (requerido)
  --data DATA      Directorio raiz de datos (default: ./data)
  --border BORDER  Ancho del borde morfologico en px (default: 5)
```

Genera pares `data/images/img_NNN.png` y `data/masks/img_NNN.png`.
Las mascaras tienen valores `{0=fondo, 128=borde, 255=objeto}`.
</details>

<details>
<summary><b>train_app.py</b> — Entrenamiento de modelos GMM e Histograma</summary>

```text
usage: train_app.py [-h] [--data DATA] [--model MODEL]
                    [--type {gmm,histogram}] [--k K] [--lambda LAMBDA_REG]
                    [--lr LR] [--iter N_ITER] [--seed SEED] [--no-project]
                    [--bins-color BINS_COLOR] [--bins-spatial BINS_SPATIAL]
                    [--plot-history PLOT_HISTORY] [--delta-min DELTA_MIN]

options:
  -h, --help                   show this help message and exit
  --data DATA                  Directorio raiz de datos (default: ./data)
  --model MODEL                Ruta de salida del modelo (default: ./models/model.npz)
  --type {gmm,histogram}       Tipo de modelo (default: gmm)
  --k K                        Componentes GMM (default: 4)
  --lambda LAMBDA_REG          Peso de regularizacion de repulsion (default: 0.01)
  --lr LR                      Tasa de aprendizaje del gradiente (default: 0.001)
  --iter N_ITER                Iteraciones de gradiente descendente (default: 100)
  --seed SEED                  Semilla aleatoria para reproducibilidad (default: 42)
  --no-project                 No proyectar: usa z en R^5 en vez de R^3
  --bins-color BINS_COLOR      Bins por canal R,G,B en histograma (default: 32)
  --bins-spatial BINS_SPATIAL  Bins por coordenada x,y en histograma (default: 3)
  --plot-history PLOT_HISTORY  Ruta PNG para la curva de entrenamiento
                               (default: models/training_diagnostic.png)
  --delta-min DELTA_MIN        NFR-3: separacion minima entre medias GMM (default: 0.1)
                               Se imprime un aviso si se viola en alguna iteracion.
```

**Notas:**
- `--bins-color` y `--bins-spatial` solo aplican a `--type histogram`.
- `--k`, `--lambda`, `--lr`, `--iter`, `--no-project`, `--delta-min` solo aplican a `--type gmm`.
- El gradiente es **analitico** (CON-2): ~360 ms/paso con N=1.2M muestras en R^3.
- Guarda ademas `data/homography.npz` con la matriz de proyeccion A (3x5).
</details>

<details>
<summary><b>infer_app.py</b> — Inferencia en tiempo real</summary>

```text
usage: infer_app.py [-h] --model MODEL [--camera CAMERA] [--no-project]
                    [--iterations ITERATIONS] [--kernel-size KERNEL_SIZE]
                    [--sigma SIGMA] [--fps-limit FPS_LIMIT]
                    [--width WIDTH] [--height HEIGHT]

options:
  -h, --help                     show this help message and exit
  --model MODEL                  Ruta al modelo entrenado .npz (requerido)
  --camera CAMERA                Indice del dispositivo de camara (default: 0)
  --no-project                   Desactivar proyeccion A (usar features 5D)
  --iterations ITERATIONS        Iteraciones de refinamiento Bayesiano (default: 0)
  --kernel-size KERNEL_SIZE      Tamano del kernel Gaussiano para refinamiento (default: 5)
  --sigma SIGMA                  Sigma del kernel Gaussiano (default: 1.0)
  --fps-limit FPS_LIMIT          Limitar FPS, 0 = sin limite (default: 0)
  --width WIDTH                  Ancho del frame de camara (default: 640)
  --height HEIGHT                Alto del frame de camara (default: 480)
```

**Controles en tiempo real:**

| Tecla | Accion |
|-------|--------|
| `+` / `=` | Aumentar iteraciones de refinamiento |
| `-` / `_` | Reducir iteraciones de refinamiento |
| `]` | Aumentar sigma del kernel (+0.1) |
| `[` | Reducir sigma del kernel (-0.1) |
| `q` / `ESC` | Salir |

**Notas:**
- Si el modelo fue entrenado con `--no-project`, usar `--no-project` tambien en inferencia.
- Auto-detecta si el modelo es GMM o Histograma al cargar.
- El mapa de probabilidad se muestra en escala de grises: negro=0, blanco=1.
</details>

<details>
<summary><b>view_app.py</b> — Visualizacion de distribuciones aprendidas</summary>

```text
usage: view_app.py [-h] --model MODEL [--type {gmm,histogram,auto}]
                   [--class {object,background,bg}]
                   [--dims DIMS [DIMS ...]]
                   [--all-pairs] [--save SAVE] [--interactive]

options:
  -h, --help                        show this help message and exit
  --model MODEL                     Ruta al modelo .npz (requerido)
  --type {gmm,histogram,auto}       Tipo de modelo (default: auto)
  --class {object,background,bg}    Clase a visualizar (default: object)
  --dims DIMS [DIMS ...]            Dimensiones a graficar (default: R G)
                                    Nombres validos: R G B x y
                                    Para modelos 3D: Proj0 Proj1 Proj2 o 0 1 2
  --all-pairs                       Graficar todos los pares 2D posibles
  --save SAVE                       Guardar figura en archivo PNG/PDF
  --interactive                     Mostrar ventana interactiva (default: True)
```

**Nombres de dimensiones aceptados para `--dims`:**

| Nombre | Indice | Descripcion |
|--------|--------|-------------|
| `R` | 0 | Canal rojo (modelos 5D) |
| `G` | 1 | Canal verde (modelos 5D) |
| `B` | 2 | Canal azul (modelos 5D) |
| `x` | 3 | Coordenada horizontal normalizada (modelos 5D) |
| `y` | 4 | Coordenada vertical normalizada (modelos 5D) |
| `0` `1` `2` | 0 1 2 | Dimensiones proyectadas (modelos 3D con matriz A) |
| `Proj0` `Proj1` `Proj2` | 0 1 2 | Idem, nombre largo |

**Notas:**
- `--all-pairs` genera una cuadricula con todos los pares 2D (3 pares para 3D, 10 para 5D).
- Para modelos GMM 3D entrenados con proyeccion, `--dims R G` se mapea automaticamente a indices `[0, 1]`.
- Los contornos GMM usan rango dinamico de 3-sigma por componente.
</details>

## Notas Tecnicas

- **Gradiente analitico (CON-2)**: implementacion vectorizada sin loops sobre datos. Verificado contra diferencias finitas con error maximo < 2.75e-10.
- **Proyeccion A (NFR-1, NFR-2)**: matriz 3x5 construida via SVD, cumple `A@[1,1,1,0,0]=0` (invarianza a iluminacion) y `A@[0,0,0,0,1]=0` (invarianza a traslacion vertical).
- **Mascaras tri-valor**: `{0=fondo, 128=borde ignorado, 255=objeto}` generadas con dilatacion/erosion morfologica.
- **Pylint**: 9.31/10 (requisito CON-6: >= 8.0).
- **Tests**: 98 pruebas automatizadas (excluye capture por dependencia PyQt5).
