@echo off
chcp 65001 > NUL
cd /d "%~dp0"
if not exist .venv (py -3.12 -m venv .venv)
call .venv\Scripts\activate.bat
python -m pip install -r requirements-exact.txt
python src\convert_xlsx.py data\contaminantes-meteorologia-1anio.xlsx data\mediciones_10min.csv
python src\run_experiment.py
python src\shap_errores.py
python src\crear_ejemplos_demo.py
python src\evaluacion_avanzada.py
python -m unittest discover -s tests -v
python src\verify_artifacts.py
pause
