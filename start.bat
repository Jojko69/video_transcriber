@echo off
:: VideoTranscriber — launcher z GPU (Python 3.12 + CUDA)
:: Uruchamia aplikację w środowisku venv312 z obsługą RTX 3060 Ti

set "SCRIPT_DIR=%~dp0"
set "VENV=%SCRIPT_DIR%venv312"
set "PYTHON=%VENV%\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo [BLAD] Srodowisko venv312 nie zostalo znalezione.
    echo Uruchom setup.bat aby je utworzyc.
    pause
    exit /b 1
)

cd /d "%SCRIPT_DIR%"
"%PYTHON%" main.py
