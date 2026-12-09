# KORI · IA12: SHAP e incertidumbre para riesgo por PM2.5

Clasificación diaria de riesgo por PM2.5 (**Normal / Alerta**) con datos de Cuenca, Ecuador (2018), explicada con **SHAP** y con incertidumbre por **predicción conforme**. Incluye una aplicación Gradio para cargar datos, entrenar o cargar el modelo, explicar y predecir casos nuevos.

**Autoras:** Anaela Romero y Karol Rendón · Inteligencia Artificial (ICC604), Universidad del Azuay.

## Requisitos

- Windows 10/11
- Python 3.12 (64 bits)
- Git

## Instalación y ejecución

En PowerShell:

```powershell
git clone https://github.com/AnyRomero1402/KORI.git
cd KORI
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-exact.txt
.\.venv\Scripts\python.exe src\diagnostico.py
.\INICIAR_KORI.bat
```

Abrir <http://127.0.0.1:7860>. Si Windows bloquea el `.bat`:

```powershell
.\.venv\Scripts\python.exe src\app_kori_desktop.py
```

## Uso rápido

| Paso | Acción |
|---|---|
| 01 Datos | Cargar `data\contaminantes-meteorologia-1anio.xlsx` |
| 02 Entrenar | Elegir **Random Forest del artículo (V1)** → Entrenar y evaluar |
| 03 Explicar | **Calcular SHAP** |
| 04 Predecir | Cargar `data\ejemplos_para_demo.csv` → Predecir |

## Reproducir los resultados del artículo

```powershell
.\reproducir_windows.bat
```

Regenera los datos diarios, los modelos, las métricas, las matrices de confusión, SHAP con bootstrap, la predicción conforme y la tabla de SHAP en los errores (semilla 42). Los resultados quedan en `results/` y `results_v2/`.

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/` | Código de la aplicación, el experimento y SHAP |
| `data/` | Excel original del docente y CSV procesados |
| `models/` | Modelos entrenados y configuración |
| `results/`, `results_v2/` | Métricas, predicciones y figuras |
| `tests/` | Pruebas automáticas |
