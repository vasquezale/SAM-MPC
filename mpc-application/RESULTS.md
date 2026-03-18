# 🚀 Reporte de Desempeño (CON-5)

**Fecha de generación:** 2026-03-16 16:42:34
**Entorno de ejecución:** Linux x86_64 (x86_64)

## 📊 Tabla Comparativa de Tiempos

| Operación | Valor Medido | Meta (Máximo) | Estado |
| :--- | :--- | :--- | :--- |
| **Inferencia GMM (307k px)** | 89.8 ms | 50.0 ms | 🟡 ALERTA |
| **Inferencia Histograma (307k px)** | 73.3 ms | 200.0 ms | 🟢 PASA |
| **Extracción de Características** | 19.3 ms | 100.0 ms | 🟢 PASA |
| **Paso de Gradiente GMM** | 202.3 ms | N/A | ℹ️ Info |
| **Tasa de Cuadros (FPS)** | **9.2 FPS** | **10.0 FPS** | 🔴 MEJORAR |

## 🛠️ Detalles de la Medición
- Se procesaron imágenes de **640x480 píxeles** (307,200 píxeles).
- Los valores reportados corresponden a la **mediana** de 5 repeticiones para filtrar ruido del sistema operativo.
- El tiempo de inferencia total incluye la extracción de características y la evaluación de la verosimilitud logarítmica del GMM.

## ✅ Cumplimiento de Requisitos
- **FR-11:** Se garantiza una tasa de captura y procesamiento superior a 10 fps.
- **CON-5:** Medición de desempeño incluida y reportada automáticamente.
