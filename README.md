[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=22956228&assignment_repo_type=AssignmentRepo)
# Mapas de Probabilidad de Color

Este directorio contiene un ejemplo que usa PyTorch, NumPy y OpenCV
para crear mapas de probabilidad de color. El flujo de trabajo
completo permite capturar imágenes, entrenar histogramas de color
basados en máscaras de segmentación, visualizar dichos histogramas y
aplicar los mapas de probabilidad resultantes para inferir qué píxeles
corresponden al objeto de interés.

## Requisitos y Preparación del Entorno

Este proyecto utiliza **[uv](https://astral.sh/uv/)** para una gestión de dependencias rápida y eficiente. Para configurar el entorno, siga estos pasos:

### 1. Configuración del Entorno Virtual
Ejecute el script de configuración para crear el entorno virtual e instalar las dependencias necesarias:

```bash
chmod +x setup_env_uv.sh
./setup_env_uv.sh
```

Este script instalará automáticamente `PyTorch`, `OpenCV`, `PyQt5`, `Segment Anything` y otras dependencias listadas en `requirements.txt`.

### 2. Descarga del Modelo SAM
Para utilizar las funciones de segmentación asistida (SAM), es necesario descargar el modelo pre-entrenado:

```bash
chmod +x download_sam.sh
./download_sam.sh
```

El modelo se guardará en la carpeta `models/`.

### 3. Activación del Entorno
Una vez configurado, puede activar el entorno virtual:

```bash
source .venv/bin/activate
```

O simplemente ejecutar los scripts anteponiendo `uv run`:

```bash
uv run train.py ...
```

## Estructura del Proyecto

La aplicación está organizada siguiendo principios **SOLID** para permitir la reutilización de componentes entre los diferentes módulos del pipeline:

```text
mpc-application/
├── modules/
│   ├── common/             # Lógica compartida por múltiples aplicaciones
│   │   └── camera_service.py  # Gestión de OpenCV y VideoCapture
│   ├── capture/            # Aplicación de adquisición y segmentación
│   │   ├── capture_gui.py     # Interfaz gráfica (PyQt5)
│   │   └── sam_wrapper.py     # Servicio de inferencia Segment Anything
│   ├── train/              # Lógica de entrenamiento (GMM, Histogramas)
│   └── view/               # Visualización de resultados
├── tests/                  # Pruebas unitarias (pytest)
├── models/                 # Checkpoints de modelos (SAM)
├── download_sam.sh         # Script de automatización de descarga
├── setup_env_uv.sh         # Script de configuración de entorno
└── requirements.txt        # Dependencias del proyecto
```

---

## Flujo de Uso

El sistema consta de cuatro programas principales diseñados para
usarse en orden:

### 1. Captura (`capture.py`)

Utilizado para capturar las imágenes desde la cámara web que serán
usadas para el entrenamiento. Las imágenes se guardan presionando
`ESPACIO` o `ENTER`. Para salir, presiona `q` o `x`.

**Uso:**

```bash
python capture.py [-h] [-i IMAGENAME] [-d IMAGEDIR]

```

* `-i`, `--imagename`: Prefijo del nombre del archivo de imagen (por defecto: `img`).
* `-d`, `--imagedir`: Directorio donde se guardarán las imágenes (por defecto: `./img`).

### 2. Etiquetado (Manual)

Antes de entrenar, es necesario crear máscaras para las imágenes
capturadas. Se requiere una máscara de 8 bits (escala de grises) por
cada imagen, donde:

* **Blanco (cercano a 255):** Píxeles que pertenecen al objeto.
* **Negro (cercano a 0):** Píxeles que son "no-objeto" (fondo).
* **Gris (aprox. 128):** Píxeles ambiguos que el algoritmo ignorará.

### 3. Entrenamiento (`train.py`)

Lee las imágenes y sus respectivas máscaras para crear los histogramas
de color 3D tanto del objeto como del fondo ("no-objeto"),
guardándolos en un archivo tensorial de PyTorch.

**Uso:**

```bash
python train.py [-h] [-d IMAGEDIR] [-m MASKDIR] [-i IMAGENAME] [-n MASKNAME] [-t OBJECT_THRESHOLD] [-o NOT_OBJECT_THRESHOLD] [-b BINS] [-f HISTOGRAMS_FILE]

```

* `-d`, `--imagedir`: Directorio de imágenes capturadas (por defecto: `./img`).
* `-m`, `--maskdir`: Directorio de máscaras (por defecto: `./masks`).
* `-i`, `--imagename`: Prefijo de la imagen (por defecto: `img`).
* `-n`, `--maskname`: Prefijo de la máscara (por defecto: `mask`).
* `-t`, `--object_threshold`: Umbral para considerar un píxel como objeto (por defecto: 229).
* `-o`, `--not_object_threshold`: Umbral para considerar un píxel como fondo (por defecto: 25).
* `-b`, `--bins`: Número de subdivisiones (bins) para el histograma 3D (por defecto: 32).
* `-f`, `--histograms_file`: Archivo de salida (por defecto: `histograms.pt`).

### 4. Visualización (`showhistograms.py`)

Permite visualizar en un gráfico 3D interactivo (usando Matplotlib)
los histogramas de color generados en el paso de entrenamiento.

**Uso:**

```bash
python showhistograms.py [-h] [-f HISTOGRAMS] [-t THRESHOLD] [-o] [-n]

```

* `-f`, `--histograms`: Archivo de histogramas a cargar (por defecto: `histograms.pt`).
* `-t`, `--threshold`: Umbral de visualización como fracción del valor máximo para filtrar ruido (por defecto: `0.1`).
* `-o`, `--object`: Bandera para mostrar el histograma del objeto.
* `-n`, `--not_object`: Bandera para mostrar el histograma del "no-objeto" (fondo).

### 5. Inferencia (`cpm.py`)

Utiliza el archivo de histogramas entrenado para inferir qué píxeles
de una imagen nueva o del flujo de video en vivo corresponden al
objeto basándose en su probabilidad de color.

**Uso:**

```bash
python cpm.py [-h] [-f HISTOGRAMS] [-p PRIOR] [images ...]

```

* `-f`, `--histograms`: Archivo de histogramas (por defecto: `histograms.pt`).
* `-p`, `--prior`: Probabilidad a-priori de que un píxel sea un objeto (por defecto: `0.5`).
* `images`: (Opcional) Rutas a archivos de imagen específicos. Si no se proveen imágenes, el script iniciará la captura en vivo desde la cámara web.

