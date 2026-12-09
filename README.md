# KORI-XER Studio

**Laboratorio interactivo de inteligencia artificial explicable para riesgo ambiental**

Universidad del Azuay · Ingeniería de Software · Inteligencia Artificial · Proyecto KORI / IA12  
Periodo agosto–diciembre 2026

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Gradio](https://img.shields.io/badge/Interfaz-Gradio-168477) ![ML](https://img.shields.io/badge/ML-scikit--learn%20%7C%20TabPFN-34536B) ![XAI](https://img.shields.io/badge/XAI-SHAP-168477)

> Prototipo académico de investigación. No constituye un servicio oficial de alerta ambiental, un diagnóstico de salud ni un sistema de pronóstico del día siguiente.


## Descripción y alcance

KORI-XER Studio permite estudiar el riesgo ambiental asociado a PM2.5 mediante clasificación supervisada, explicaciones SHAP, análisis de estabilidad e incertidumbre mediante predicción conforme. Su finalidad es facilitar la experimentación reproducible y la interpretación responsable de los modelos en el contexto de KORI.

La interfaz principal comienza con una sesión sin entrenar. Los datos, indicadores, modelos, métricas, explicaciones y reportes de esa sesión se generan a partir del archivo y la configuración seleccionados por el usuario. Los experimentos históricos V1 y V2 se conservan por separado como evidencia científica; no se utilizan como sustituto de un entrenamiento interactivo.

| Módulo | Capacidades |
|---|---|
| Datos | Importación de Excel/CSV KORI, calidad de datos, series temporales, correlaciones y distribuciones. |
| Entrenamiento | Selección de características, hiperparámetros, semilla y umbral; evaluación con matrices y curvas ROC/Precision-Recall. |
| Explicabilidad | SHAP global y local, Beeswarm, Waterfall y estabilidad por bootstrap. |
| Predicciones | Entrada manual o CSV diario, conjuntos conformes globales y Mondrian, motivos de revisión y exportación JSON/PDF. |
| Auditoría | Sensibilidad de escenarios, líneas base, intervalos bootstrap, control de correlación espuria y diccionario ambiental. |
| Trazabilidad | Registro de configuración, métricas, versiones, identificador de ejecución y huella SHA-256 de los datos diarios. |


## Instalación e inicio

### Requisitos

- Python 3.12 de 64 bits (entorno utilizado: 3.12.10).
- Git y navegador moderno.
- Equipo de referencia: Windows 11, AMD Ryzen 7 4700U, 8 GB de RAM, CPU sin CUDA. TabPFN y SHAP por permutación pueden requerir tiempo y memoria considerables.
- Internet para instalar dependencias y obtener los pesos oficiales de TabPFN cuando corresponda. Consultar sus condiciones de licencia y acceso.


### Primera instalación en Windows (PowerShell)

El repositorio privado requiere acceso autorizado:

```powershell
git clone https://github.com/AnyRomero1402/KORI-XER-Studio.git
cd KORI-XER-Studio
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-exact.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-tabpfn-optional.txt -c requirements-exact.txt
.\.venv\Scripts\python.exe -m pip check
```

`requirements-exact.txt` fija las versiones con las que se validó una instalación limpia (Python 3.12); `versions_ejecucion.txt` registra el entorno en el que se generó el experimento. Si ya existe el entorno funcional, no reinstalar paquetes innecesariamente.

### Iniciar la aplicación

En Windows, hacer doble clic en `INICIAR_KORI.bat` o ejecutar:

```powershell
.\.venv\Scripts\python.exe src/app_kori_desktop.py
```

Abrir [http://127.0.0.1:7860](http://127.0.0.1:7860). El servidor escucha localmente; no requiere exposición pública. Cerrar con `Ctrl+C` en la terminal.

En Linux/macOS puede utilizarse un entorno Python 3.12 equivalente y `python src/app_kori_desktop.py`; esta ruta no ha sido validada integralmente.

## Manual rápido

```mermaid
flowchart LR
    A[Importar datos] --> B[Explorar y validar]
    B --> C[Configurar modelo]
    C --> D[Entrenar y calibrar]
    D --> E[Evaluar]
    E --> F[Explicar y auditar]
    F --> G[Predecir y exportar]
```

1. **Datos:** cargar el Excel original, CSV crudo compatible o CSV diario KORI; pulsar **Cargar y analizar**. Se llenan solas las pestañas **Resumen** (serie de PM2.5, balance y faltantes), **Estadísticas** (perfil e histogramas por clase), **Visualizaciones** (dispersión, histograma, caja o serie; se redibuja al cambiar opciones), **Correlaciones** y **Datos**.
2. **Entrenamiento:** seleccionar variables y algoritmo. Configurar hiperparámetros, semilla, cobertura objetivo y umbral fijo predefinido o F2 temporal. Pulsar **Entrenar y evaluar**: aparecen la matriz absoluta y la normalizada, las curvas PR y ROC, la comparación con la línea base, la cobertura conforme y el PerformanceVector. **Random Forest del artículo (V1)** carga el modelo del artículo sin reentrenar.
3. **Explicabilidad:** calcular SHAP (TreeExplainer para árboles, como en el artículo; permutación para logística y TabPFN): importancia global, beeswarm y waterfall. Opcionalmente, bootstrap. Las contribuciones describen el comportamiento del modelo, no efectos causales.
4. **Predicciones:** seleccionar entrada manual o CSV diario con las características elegidas. Puede cargarse el primer caso de prueba como ejemplo; no es una validación externa. Ejecutar la predicción y consultar los motivos de revisión.
5. **Reportes:** seleccionar un caso, calcular su SHAP local y generar el PDF o JSON. El PDF incluye la explicación cuando se ha calculado para esa ejecución.
6. **Auditoría:** comparar escenarios, líneas base y control espurio. Guardar la ejecución desde el registro reproducible del entrenamiento.

Cambiar el dataset requiere entrenar de nuevo. No utilizar predicciones de una sesión anterior para justificar resultados nuevos. Los experimentos interactivos son exploratorios.

## Datos y metodología



### Diccionario de características

| Columna | Descripción |
|---|---|
| `o3_media` | Ozono; procesos fotoquímicos. |
| `co_media` | Monóxido de carbono; posible indicador de combustión. |
| `no2_media` | Dióxido de nitrógeno; emisiones y química atmosférica. |
| `so2_media` | Dióxido de azufre; precursor potencial de sulfatos. |
| `temperatura_media` | Condiciones térmicas. |
| `humedad_media` | Humedad atmosférica. |
| `rocio_medio` | Punto de rocío. |
| `presion_media` | Presión atmosférica. |
| `radiacion_media` | Radiación y procesos fotoquímicos. |
| `precipitacion_acumulada` | Precipitación; posible deposición húmeda. |
| `velocidad_viento_media` | Transporte y dispersión. |
| `direccion_viento_sin` | Componente seno de dirección, adimensional. |
| `direccion_viento_cos` | Componente coseno de dirección, adimensional. |

Estas interpretaciones generales no constituyen validación causal ni sustituyen literatura ambiental. Las unidades restantes están pendientes de confirmación. PM2.5 del día se excluye de los predictores. Se clasifica el riesgo contemporáneo con variables del mismo día, no se pronostica el futuro.


V1 emplea imputación por mediana ajustada en entrenamiento, CV estratificada de tres pliegues y selección de umbral F2 para los modelos tradicionales. V2 utiliza validación temporal dentro del entrenamiento y añade la línea base de persistencia, Mondrian e intervalos por bloques. El laboratorio interactivo utiliza imputación por media de entrenamiento y su propia configuración; sus resultados no son equivalentes automáticamente a V1/V2. Semilla de referencia: 42. TabPFN utiliza pesos preentrenados oficiales y se adapta al conjunto de entrenamiento; no se entrena desde cero.



## Arquitectura del repositorio

```text
KORI-XER-Studio/
├── INICIAR_KORI.bat              # Abre la app
├── reproducir_windows.bat        # Reproduce el experimento completo
├── requirements*.txt
├── data/                         # Datos del docente (Cuenca, 2018) y derivados
│   ├── contaminantes-meteorologia-1anio.xlsx
│   ├── mediciones_10min.csv
│   ├── datos_diarios.csv
│   └── ejemplos_para_demo.csv
├── src/
│   ├── app_kori_desktop.py        # Entrada gráfica principal
│   ├── kori_studio_lab.py         # Motor del laboratorio
│   ├── kori_pro_tools.py          # Auditoría y herramientas de análisis
│   ├── convert_xlsx.py
│   ├── prepare_data.py
│   ├── kori_shap.py               # SHAP en NumPy (no depende de las DLL de shap)
│   ├── run_experiment.py          # V1
│   ├── evaluacion_avanzada.py     # V2
│   ├── tabpfn_optional.py         # TabPFN y SHAP
│   └── verify_artifacts.py
├── models/                       # Modelos de referencia V1
├── results/                      # Evidencia V1
├── results_v2/                   # Evidencia V2
├── experiments/                  # Historial local generado bajo demanda
├── tests/test_pipeline.py
├── paper/                        # Fuentes LNCS y PDF de trabajo
└── demo/                         # Guion, subtítulos y lista de entrega
```

## Reproducción científica

Los datos están en `data/`: el Excel original entregado por el docente y los CSV derivados. Para reproducir el artículo, con el entorno de `requirements-exact.txt` activado y desde la raíz (o doble clic en `reproducir_windows.bat`):

```powershell
python src/convert_xlsx.py data/contaminantes-meteorologia-1anio.xlsx data/mediciones_10min.csv
python src/run_experiment.py        # V1: datos diarios, 4 métodos, matrices, SHAP bootstrap, conformal
python src/shap_errores.py          # SHAP de falsos positivos y negativos (Tabla 2 del artículo)
python src/crear_ejemplos_demo.py   # data/ejemplos_para_demo.csv: 12 días de prueba para 04 Predecir
python src/evaluacion_avanzada.py   # V2 exploratoria (añadir --tabpfn si TabPFN está instalado)
python src/tabpfn_optional.py --shap --bootstrap 5   # opcional: TabPFN (PyTorch, >1 GB)
python -m unittest discover -s tests -v
python src/verify_artifacts.py
```
