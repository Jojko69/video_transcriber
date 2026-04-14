# video_transcriber – kontekst projektu dla Claude Code

## Co to jest
Desktopowa aplikacja do transkrypcji i tłumaczenia wideo.
Pipeline: ekstrakcja audio (ffmpeg) → transkrypcja (Whisper) → tłumaczenie → eksport SRT/TXT.
Stos: Python 3.12 + PyQt6 + PyTorch/CUDA.

## Architektura
- `main.py` – punkt wejścia; patchuje PATH dla ffmpeg (znane lokalizacje winget/choco)
- `core/audio_extractor.py` – ffmpeg → WAV mono 16 kHz
- `core/transcriber.py` – ładowanie modelu Whisper (tiny/base/small/medium/large)
- `core/translation_engine.py` – abstrakcja silników; wybór: Ollama / NLLB / LibreTranslate
- `core/engines/ollama_engine.py` – REST API do lokalnego Ollamy (domyślny model: qwen2.5:3b)
- `core/engines/nllb_engine.py` – transformers + sentencepiece (offline, ~3 GB modeli)
- `core/engines/libretranslate.py` – publiczne API online
- `core/worker.py` – QThread z sygnałami Qt (pipeline w tle)
- `core/exporter.py` – zapis SRT i TXT z timestampami
- `ui/main_window.py` – główne okno PyQt6
- `ui/vram_dialog.py` – menedżer VRAM (zamykanie innych procesów GPU)
- `utils/api_key_store.py` – zapis ustawień w `%APPDATA%`
- `utils/model_manager.py` – pobieranie modeli Whisper/NLLB

## Środowisko
- Wirtualne środowisko: `venv312/` (Python 3.12, obowiązkowe dla CUDA)
- Uruchomienie: `start.bat` (Windows) lub `start.sh` (Linux/macOS)
- Konfiguracja: `setup.bat` / `setup.sh` (jednorazowe, instaluje PyTorch z CUDA 12.1)

## Krytyczne pułapki
- **Python 3.12 obowiązkowy** — 3.13+ nie ma kół CUDA dla PyTorch
- **PyTorch nie instaluj z PyPI** — tylko z `https://download.pytorch.org/whl/cu121`
- **Model EN→PL**: `opus-mt-en-pl` **nie istnieje** — używać `opus-mt-en-sla` z prefiksem `>>pl<<`
- **ffmpeg PATH**: `main.py` patchuje PATH ręcznie; nie polegaj na systemowym PATH
- **Ollama**: musi działać jako serwis w tle; `ollama serve` jeśli nie startuje automatycznie

## Silniki tłumaczenia
| Silnik | Tryb | Jakość | Uwagi |
|--------|------|--------|-------|
| Ollama (qwen2.5:3b) | lokalny LLM | najlepsza | wymaga ~2 GB VRAM |
| NLLB-200 | offline | dobra | ~3 GB modeli do pobrania |
| LibreTranslate | online | przeciętna | bez klucza API |

## Stan
Gotowy, aktywnie rozwijany. Ostatnie zmiany: uproszczenie UI, domyślny silnik OPUS-MT.
