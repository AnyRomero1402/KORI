@echo off
setlocal
cd /d "%~dp0"
chcp 65001 > nul
title KORI-XER Studio - Universidad del Azuay
color 0B

echo ================================================
echo              KORI-XER STUDIO
echo      Inteligencia Artificial Explicable
echo ================================================
echo.
echo Universidad del Azuay
echo Anaela Romero - Karol Rendon
echo Proyecto KORI - IA12
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: No existe el entorno virtual.
    echo Consulte las instrucciones del README.
    pause
    exit /b 1
)

echo Iniciando laboratorio...
echo Abra http://127.0.0.1:7860 cuando el servidor este listo.
echo.

".venv\Scripts\python.exe" "src\app_kori_desktop.py"

if errorlevel 1 (
    echo.
    echo ERROR: La aplicacion finalizo inesperadamente.
)

pause
