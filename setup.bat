@echo off
:: VideoTranscriber — jednorazowa konfiguracja srodowiska z GPU
:: Uruchom ten plik raz przed pierwszym startem aplikacji.

set "SCRIPT_DIR=%~dp0"
set "VENV=%SCRIPT_DIR%venv312"
set "PIP=%VENV%\Scripts\pip.exe"

echo ============================================================
echo  VideoTranscriber - Konfiguracja srodowiska (Python 3.12)
echo ============================================================
echo.

:: Sprawdz czy Python 3.12 jest dostepny
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo [BLAD] Python 3.12 nie zostal znaleziony.
    echo Pobierz ze strony: https://www.python.org/downloads/
    pause
    exit /b 1
)

:: Stworz venv jesli nie istnieje
if not exist "%VENV%\Scripts\python.exe" (
    echo [1/4] Tworzenie srodowiska wirtualnego Python 3.12...
    py -3.12 -m venv "%VENV%"
    if errorlevel 1 ( echo [BLAD] Nie udalo sie stworzyc venv. & pause & exit /b 1 )
) else (
    echo [1/4] Srodowisko venv312 juz istnieje - pomijam tworzenie.
)

:: Zainstaluj PyTorch z CUDA
echo.
echo [2/4] Instalacja PyTorch z CUDA 12.1 (~2.5 GB - moze potrwac kilka minut)...
"%PIP%" install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
if errorlevel 1 (
    echo [BLAD] Nie udalo sie zainstalowac PyTorch+CUDA.
    echo Sprawdz polaczenie z internetem i sprobuj ponownie.
    pause
    exit /b 1
)

:: Zainstaluj pozostale zaleznosci
echo.
echo [3/5] Instalacja pozostalych zaleznosci...
"%PIP%" install PyQt6 pyqtdarktheme openai-whisper transformers sentencepiece sacremoses accelerate numpy -q
if errorlevel 1 ( echo [BLAD] Instalacja zaleznosci nie powiodla sie. & pause & exit /b 1 )

:: Zainstaluj llama-cpp-python z obsuga CUDA (dla modeli GGUF z folderu Models/)
echo.
echo [4/5] Instalacja llama-cpp-python (modele GGUF) z obsuga CUDA...
"%PIP%" install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121 -q
if errorlevel 1 (
    echo  Wersja CUDA nie powiodla sie - instaluje wersje CPU (wolniejsza)...
    "%PIP%" install llama-cpp-python -q
    if errorlevel 1 (
        echo [OSTRZEZENIE] llama-cpp-python nie zostalo zainstalowane.
        echo  Modele GGUF z folderu Models/ nie beda dostepne.
        echo  NLLB-200 dziala bez tej biblioteki.
    )
)

:: Weryfikacja CUDA
echo.
echo [5/5] Weryfikacja dostepnosci GPU...
"%VENV%\Scripts\python.exe" -c "import torch; gpu=torch.cuda.is_available(); name=torch.cuda.get_device_name(0) if gpu else 'N/A'; print(f'CUDA: {gpu}  |  GPU: {name}')"

echo.
echo ============================================================
echo  Konfiguracja zakonczona! Uruchom aplikacje przez start.bat
echo ============================================================
echo.
pause
