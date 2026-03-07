#!/bin/bash
# Script para descargar el modelo Segment Anything (SAM) de Meta

set -e

echo "--------------------------------------------------------"
echo "🎬 SAM Film Noir: Descargando modelo Segment Anything"
echo "--------------------------------------------------------"

# Crear directorio de modelos si no existe
mkdir -p models
cd models

# URL del modelo (VIT-H es el modelo base por defecto en muchos ejemplos)
# Puedes cambiarlo a vit_b o vit_l si prefieres otros tamaños
MODEL_URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
MODEL_FILE="sam_vit_h_4b8939.pth"

# Descargar modelo
if [ -f "$MODEL_FILE" ]; then
    echo "✅ El modelo $MODEL_FILE ya existe. Saltando descarga."
else
    echo "📥 Descargando desde: $MODEL_URL"
    # Usamos -c para continuar la descarga si se interrumpe
    wget -c -O "$MODEL_FILE" "$MODEL_URL"
fi

# Verificar que el modelo existe y no está vacío
if [ -s "$MODEL_FILE" ]; then
    echo "✨ Modelo descargado correctamente: $MODEL_FILE"
    ls -lh "$MODEL_FILE"
else
    echo "❌ Error: $MODEL_FILE no se descargó correctamente o está vacío."
    exit 1
fi

cd ..

echo ""
echo "🚀 Proceso completado. El modelo está listo en la carpeta 'models/'"
echo ""
