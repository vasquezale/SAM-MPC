#!/bin/bash
# Script para configurar el entorno de Python usando uv

set -e  # Detener si hay errores

# 1. Verificar si uv está instalado
if ! command -v uv &> /dev/null; then
    echo "❌ ERROR: 'uv' no encontrado. Instálalo con:"
    echo "   curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "--------------------------------------------------------"
echo "🎬 SAM Film Noir: Configurando entorno con UV"
echo "--------------------------------------------------------"

# 2. Crear el entorno virtual (.venv) si no existe
if [ ! -d ".venv" ]; then
    echo "✨ Creando entorno virtual..."
    uv venv
else
    echo "✅ El entorno virtual .venv ya existe."
fi

# 3. Instalar dependencias desde requirements.txt
echo "📥 Instalando dependencias (esto será rápido)..."
uv pip install -r requirements.txt

# 4. Verificar instalación de componentes clave
echo ""
echo "🔍 Verificando dependencias instaladas:"
echo "--------------------------------------------------------"

# Función para verificar un módulo
verify_module() {
    local module=$1
    local name=$2
    if uv run python -c "import $module" &> /dev/null; then
        version=$(uv run python -c "import $module; print(getattr($module, '__version__', 'OK'))")
        echo "✅ $name ($version)"
    else
        echo "❌ $name NO encontrado"
    fi
}

verify_module "numpy" "NumPy"
verify_module "cv2" "OpenCV"
verify_module "torch" "PyTorch"
verify_module "PyQt5" "PyQt5"
verify_module "segment_anything" "Segment Anything"
verify_module "PIL" "Pillow"

echo "--------------------------------------------------------"
echo "🚀 Entorno configurado correctamente."
echo "Para activarlo usa: source .venv/bin/activate"
echo "O simplemente ejecuta scripts con: uv run <script.py>"
echo "--------------------------------------------------------"
