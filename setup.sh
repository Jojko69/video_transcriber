#!/bin/bash
# VideoTranscriber — jednorazowa konfiguracja środowiska (macOS / Linux)
# Uruchom ten skrypt raz przed pierwszym startem aplikacji.
#
# Użycie:
#   chmod +x setup.sh
#   ./setup.sh

set -e  # przerwij przy pierwszym błędzie

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/venv_mac"

echo "============================================================"
echo " VideoTranscriber — Konfiguracja środowiska (macOS / Linux)"
echo "============================================================"
echo ""

# ── Wykryj system ────────────────────────────────────────────────────────────
OS="$(uname -s)"
ARCH="$(uname -m)"

echo "System: $OS ($ARCH)"

# ── Sprawdź Python 3.10+ ─────────────────────────────────────────────────────
PYTHON_CMD=""
for cmd in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cmd" &>/dev/null; then
        VER="$($cmd --version 2>&1 | awk '{print $2}')"
        MAJOR=$(echo "$VER" | cut -d. -f1)
        MINOR=$(echo "$VER" | cut -d. -f2)
        if [ "$MAJOR" -ge 3 ] && [ "$MINOR" -ge 10 ]; then
            PYTHON_CMD="$cmd"
            echo "Python: $VER ($cmd)"
            break
        fi
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    echo ""
    echo "[BŁĄD] Nie znaleziono Pythona 3.10+."
    if [ "$OS" = "Darwin" ]; then
        echo "Zainstaluj przez Homebrew:  brew install python@3.13"
        echo "lub pobierz z:              https://www.python.org/downloads/"
    else
        echo "Zainstaluj: sudo apt install python3.13  (Ubuntu/Debian)"
        echo "            sudo dnf install python3.13  (Fedora)"
    fi
    exit 1
fi

# ── Sprawdź / zainstaluj ffmpeg ───────────────────────────────────────────────
echo ""
if command -v ffmpeg &>/dev/null; then
    echo "ffmpeg: $(ffmpeg -version 2>&1 | head -1 | awk '{print $3}')"
else
    echo "ffmpeg nie znaleziony — próbuję zainstalować..."
    if [ "$OS" = "Darwin" ]; then
        if command -v brew &>/dev/null; then
            brew install ffmpeg
        else
            echo "[BŁĄD] Homebrew nie jest zainstalowane."
            echo "Zainstaluj Homebrew: /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
            echo "Następnie: brew install ffmpeg"
            exit 1
        fi
    elif command -v apt-get &>/dev/null; then
        sudo apt-get update -q && sudo apt-get install -y ffmpeg
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y ffmpeg
    else
        echo "[BŁĄD] Nie można automatycznie zainstalować ffmpeg."
        echo "Zainstaluj ręcznie i uruchom setup.sh ponownie."
        exit 1
    fi
fi

# ── Stwórz venv ───────────────────────────────────────────────────────────────
echo ""
if [ -f "$VENV/bin/python" ]; then
    echo "[1/3] Środowisko venv_mac już istnieje — pomijam."
else
    echo "[1/3] Tworzenie środowiska wirtualnego..."
    "$PYTHON_CMD" -m venv "$VENV"
fi

PIP="$VENV/bin/pip"

# ── Zainstaluj PyTorch ────────────────────────────────────────────────────────
echo ""
echo "[2/3] Instalacja PyTorch..."

if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    # Apple Silicon (M1/M2/M3/M4) — PyTorch z PyPI zawiera MPS natywnie
    echo "      Wykryto Apple Silicon — PyTorch z obsługą MPS (Metal GPU)"
    "$PIP" install torch torchaudio -q
elif [ "$OS" = "Darwin" ]; then
    # Intel Mac — tylko CPU
    echo "      Intel Mac — PyTorch CPU-only"
    "$PIP" install torch torchaudio -q
else
    # Linux — zapytaj o CUDA
    echo "      Linux — sprawdzam dostępność CUDA..."
    if command -v nvidia-smi &>/dev/null; then
        echo "      Wykryto GPU NVIDIA — instaluję PyTorch z CUDA 12.1"
        "$PIP" install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
    else
        echo "      Brak GPU NVIDIA — instaluję PyTorch CPU-only"
        "$PIP" install torch torchaudio -q
    fi
fi

# ── Zainstaluj pozostałe zależności ──────────────────────────────────────────
echo ""
echo "[3/3] Instalacja pozostałych zależności..."
"$PIP" install PyQt6 pyqtdarktheme openai-whisper transformers \
               sentencepiece sacremoses accelerate numpy deepl -q

# ── Weryfikacja ───────────────────────────────────────────────────────────────
echo ""
echo "Weryfikacja..."
"$VENV/bin/python" -c "
import torch, sys, platform
print(f'Python:       {sys.version.split()[0]}')
print(f'PyTorch:      {torch.__version__}')
print(f'System:       {platform.system()} {platform.machine()}')

cuda = torch.cuda.is_available()
mps  = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

if cuda:
    gpu = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'GPU:          {gpu} ({vram:.1f} GB) — CUDA')
elif mps:
    print('GPU:          Apple Silicon (MPS) — gotowe')
else:
    print('GPU:          niedostępne — CPU only')
"

echo ""
echo "============================================================"
echo " Gotowe! Uruchom aplikację przez: ./start.sh"
echo "============================================================"
echo ""
