#!/bin/bash

# [SETUP: setup_env_uv.sh | v2.0]
# Script multiplataforma para configurar el entorno de desarrollo usando 'uv'.

set -e

echo "🚀 Iniciando configuración del entorno (Multiplataforma)..."

# 1. Verificar si 'uv' está instalado
if ! command -v uv &> /dev/null
then
    echo "❌ 'uv' no encontrado. Instálalo con: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

# 2. Crear entorno virtual si no existe
if [ ! -d ".venv" ]; then
    echo "⏳ Creando entorno virtual local..."
    uv venv
fi

# 3. Instalar dependencias
echo "⏳ Instalando dependencias desde requirements.txt..."
uv pip install -r requirements.txt

# 4. Verificación de Módulos Críticos
echo "--------------------------------------------------------"
echo "🔍 Verificando instalación..."

verify_module() {
    module=$1
    label=$2
    if uv run python -c "import $module" &> /dev/null; then
        echo "✅ $label: OK"
    else
        echo "❌ $label: FALLÓ"
    fi
}

verify_module "numpy" "NumPy"
verify_module "cv2" "OpenCV"
verify_module "torch" "PyTorch"
verify_module "PyQt5" "PyQt5"
verify_module "segment_anything" "Segment Anything"
verify_module "PIL" "Pillow"

# 5. Detección de Aceleración por Hardware
echo "--------------------------------------------------------"
echo "🎮 Verificando aceleración por Hardware..."
uv run python -c "
import torch
if torch.cuda.is_available():
    print('✅ Aceleración: CUDA (NVIDIA) detectada.')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('✅ Aceleración: MPS (Apple Silicon) detectada.')
else:
    print('ℹ️  Aceleración: No detectada. Usando CPU.')
"

echo "--------------------------------------------------------"
echo "✨ Configuración completada exitosamente."
echo "Para activar el entorno: source .venv/bin/activate"
echo "--------------------------------------------------------"
