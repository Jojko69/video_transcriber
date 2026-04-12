#!/bin/bash
# VideoTranscriber — launcher dla macOS / Linux
# Uruchamia aplikację w środowisku venv_mac z obsługą Apple Silicon GPU (MPS)
# lub CPU na Intel Mac / Linux.
#
# Użycie: ./start.sh
# (Jeśli nie masz uprawnień: chmod +x start.sh)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/venv_mac"
PYTHON="$VENV/bin/python"

if [ ! -f "$PYTHON" ]; then
    echo "[BŁĄD] Środowisko venv_mac nie zostało znalezione."
    echo "Uruchom setup.sh aby je utworzyć:"
    echo "  chmod +x setup.sh && ./setup.sh"
    exit 1
fi

cd "$SCRIPT_DIR"
"$PYTHON" main.py
