# 🚀 Reporte de Desempeño (CON-5)

**Fecha de generación:** 2026-03-17 22:07:07
**Entorno de ejecución:** Linux x86_64 (x86_64)

## 📊 Tabla Comparativa de Tiempos

| Operación | Valor Medido | Meta (Máximo) | Estado |
| :--- | :--- | :--- | :--- |
| **Inferencia GMM (307k px)** | 60.44 ms | 50.0 ms | 🟡 ALERTA |
| **Inferencia Histograma (307k px)** | 45.52 ms | 200.0 ms | 🟢 PASA |
| **Extracción de Características** | 14.54 ms | 100.0 ms | 🟢 PASA |
| **Paso de Gradiente GMM** | 124.20 ms | N/A | ℹ️ Info |
| **Tasa de Cuadros (FPS)** | **13.3 FPS** | **10.0 FPS** | 🟢 EXCELENTE |

## 🛠️ Detalles de la Medición
- Se procesaron imágenes de **640x480 píxeles** (307,200 píxeles).
- Mediciones generadas mediante **pytest-benchmark** con 5-10 rondas por test.
- El tiempo de inferencia total incluye la extracción de características y la evaluación probabilística.

## ✅ Cumplimiento de Requisitos
- **FR-11:** El sistema alcanza **13.3 FPS**, superando el mínimo de 10 FPS.
- **CON-5:** Medición de desempeño automatizada mediante herramientas estándar.
