@echo off
REM Deepfake Detector - Web Server Launcher (Windows)
REM This script starts the web server with the correct Python environment

setlocal enabledelayedexpansion

echo.
echo ================================================================
echo.
echo     🎬 TESTEUR DE DEEPFAKES - INTERFACE WEB
echo.
echo ================================================================
echo.

REM Check if venv exists
if not exist "venv\Scripts\python.exe" (
    echo ❌ Erreur: Virtual environment not found at venv\Scripts\python.exe
    echo.
    echo Actions recommandees:
    echo 1. Assurez-vous que le dossier venv/ existe
    echo 2. Creez-le avec: python -m venv venv
    echo 3. Installez les dependances: pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

REM Check if model exists
if not exist "checkpoints\model_best.pt" (
    echo ❌ Erreur: Model not found at checkpoints\model_best.pt
    echo.
    echo Vous devez d'abord entrainer le modele:
    echo   python train.py
    echo.
    pause
    exit /b 1
)

echo 📋 INFORMATIONS DE CONNEXION:
echo    URL: http://127.0.0.1:5000
echo.
echo 👤 IDENTIFIANTS DE TEST:
echo    Utilisateur: tester
echo    Mot de passe: password
echo.
echo    Utilisateur: admin
echo    Mot de passe: admin
echo.
echo ================================================================
echo.
echo 🚀 Demarrage du serveur...
echo    Appuyez sur Ctrl+C pour arreter
echo.
echo ================================================================
echo.

REM Run the web server
"venv\Scripts\python.exe" start_server.py

if errorlevel 1 (
    echo.
    echo ❌ Erreur au demarrage du serveur
    echo.
    pause
    exit /b 1
)

exit /b 0
