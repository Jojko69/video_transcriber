# VideoTranscriber

Aplikacja desktopowa do automatycznej transkrypcji i tłumaczenia plików wideo.
Działa lokalnie — po jednorazowym pobraniu modeli nie wymaga połączenia z internetem
(z wyjątkiem silników online takich jak LibreTranslate).

---

## Co robi

1. **Transkrypcja** — wyciąga audio z pliku wideo i zamienia mowę na tekst przy użyciu modelu [Whisper](https://github.com/openai/whisper) (OpenAI).
2. **Tłumaczenie** — tłumaczy transkrypcję na wybrany język.
3. **Eksport** — zapisuje wynik jako plik `.srt` (napisy) i/lub `.txt` (tekst z znacznikami czasu).

Każdy plik wejściowy daje dwa pliki wyjściowe: oryginał w języku źródłowym i tłumaczenie.

---

## Wymagania systemowe

| Składnik | Minimum | Zalecane |
|---|---|---|
| System operacyjny | Windows 10/11, Linux, macOS | Windows 11 |
| Python | 3.10 | **3.12** |
| RAM | 8 GB | 16 GB |
| VRAM (GPU) | 4 GB | **8 GB** (NVIDIA RTX) |
| Dysk | 15 GB wolnego miejsca | 20 GB |

> **GPU jest opcjonalne**, ale bez niego transkrypcja modelem `large` trwa bardzo długo.
> Na CPU zalecany model `small` lub `base`.

---

## Silniki tłumaczenia

Aplikacja obsługuje trzy silniki — wybierasz w interfejsie przed startem:

### 1. Ollama — lokalny LLM (zalecany)

Tłumaczenie przez lokalny model językowy (LLM). Lepsza jakość niż NLLB-200,
szczególnie dla złożonych zdań. Wymaga osobnej instalacji Ollamy.

**Zalecane modele i wymagania VRAM:**

| Model | VRAM | Uwagi |
|---|---|---|
| `qwen2.5:3b` | ~2 GB | **domyślny** — dobry balans jakości i prędkości |
| `qwen2.5:7b` | ~4.5 GB | lepsza jakość, wymaga więcej VRAM |
| `gemma3:2b` | ~1.5 GB | bardzo szybki, mniej dokładny |
| `qwen2.5:1.5b` | ~1 GB | ultra lekki, na słabe GPU |
| `mistral:7b` | ~4 GB | alternatywa dla qwen |

Aplikacja automatycznie pobierze model jeśli nie jest jeszcze ściągnięty.

### 2. NLLB-200 (offline, bez klucza)

Model Meta AI do tłumaczenia maszynowego. Działa w 100% offline po pobraniu modeli (~3 GB).
Niższa jakość niż LLM, ale szybszy na słabym sprzęcie.

### 3. LibreTranslate (online)

Tłumaczenie przez publiczne API LibreTranslate. Wymaga internetu, nie wymaga klucza API.
Opcjonalnie można podać własną instancję (self-hosted).

---

## Instalacja

### Krok 1 — Python 3.12

Pobierz i zainstaluj Python 3.12 ze strony [python.org](https://www.python.org/downloads/).
Podczas instalacji zaznacz opcję **"Add Python to PATH"**.

Sprawdź instalację:
```
py -3.12 --version
```

### Krok 2 — ffmpeg

ffmpeg jest wymagany do ekstrakcji audio z plików wideo.

**Windows:**
```
winget install ffmpeg
```
lub pobierz ręcznie z [ffmpeg.org](https://ffmpeg.org/download.html) i dodaj do PATH.

**Linux:**
```
sudo apt install ffmpeg
```

**macOS:**
```
brew install ffmpeg
```

### Krok 3 — środowisko Python (tylko Windows)

Uruchom jednorazowo skrypt konfiguracyjny, który tworzy wirtualne środowisko
z PyTorchem i CUDA:

```
setup.bat
```

Skrypt automatycznie:
- tworzy środowisko `venv312` z Pythonem 3.12
- instaluje PyTorch z obsługą CUDA 12.1
- instaluje wszystkie pozostałe zależności
- weryfikuje dostępność GPU

> Na **Linux/macOS** zamiast `setup.bat` użyj `setup.sh`.

### Krok 4 — Ollama (opcjonalnie, dla silnika LLM)

Jeśli chcesz używać tłumaczenia przez lokalny LLM (zalecane):

1. Pobierz i zainstaluj Ollama ze strony [ollama.com](https://ollama.com/download)

2. Pobierz model (aplikacja zrobi to też automatycznie, ale możesz zrobić ręcznie):
```
ollama pull qwen2.5:3b
```

3. Upewnij się że Ollama działa w tle — na Windows uruchamia się automatycznie po instalacji.
   Możesz sprawdzić:
```
ollama list
```

---

## Uruchamianie

### Windows

```
start.bat
```

### Linux / macOS

```
./start.sh
```

### Bezpośrednio (jeśli masz aktywne środowisko wirtualne)

```
python main.py
```

---

## Pierwsze użycie

1. Uruchom aplikację przez `start.bat`
2. Jeśli używasz **NLLB-200**: kliknij **"Pobierz modele"** — jednorazowe pobieranie ~7 GB
3. Jeśli używasz **Ollama**: modele pobierają się automatycznie przy pierwszym tłumaczeniu
4. Wybierz plik wideo klikając **"Wybierz plik"**
5. Ustaw język źródłowy (język w filmie) i język docelowy (język tłumaczenia)
6. Wybierz silnik tłumaczenia i model Whisper
7. Kliknij **"Rozpocznij"**

Pliki wynikowe pojawią się w tym samym folderze co plik wideo,
z sufiksem kodu języka (np. `film_en.srt`, `film_pl.srt`).

---

## Struktura projektu

```
video_transcriber/
├── main.py                    # punkt wejścia aplikacji
├── setup.bat / setup.sh       # jednorazowa konfiguracja środowiska
├── start.bat / start.sh       # uruchamianie aplikacji
├── requirements.txt           # zależności Python
├── core/
│   ├── audio_extractor.py     # ekstrakcja audio przez ffmpeg
│   ├── transcriber.py         # transkrypcja przez Whisper
│   ├── translator.py          # pomocnicze mapowanie języków
│   ├── translation_engine.py  # abstrakcja silników tłumaczenia
│   ├── worker.py              # wątek roboczy (pipeline)
│   ├── exporter.py            # zapis SRT / TXT
│   └── engines/
│       ├── ollama_engine.py   # silnik Ollama (lokalny LLM)
│       ├── nllb_engine.py     # silnik NLLB-200 (offline)
│       └── libretranslate.py  # silnik LibreTranslate (online)
├── ui/
│   ├── main_window.py         # główne okno aplikacji
│   └── vram_dialog.py         # menedżer pamięci GPU
└── utils/
    ├── api_key_store.py       # zapis ustawień w %APPDATA%
    └── model_manager.py       # pobieranie modeli Whisper/NLLB
```

---

## Rozwiązywanie problemów

**Aplikacja nie wykrywa GPU:**
- Upewnij się że masz zainstalowane sterowniki NVIDIA
- Sprawdź: `nvidia-smi` w terminalu — powinno pokazać kartę
- Uruchom przez `start.bat`, nie przez systemowy Python

**Ollama nie odpowiada:**
- Sprawdź czy Ollama jest uruchomiona: `ollama list`
- Jeśli nie: uruchom `ollama serve` w osobnym oknie terminala

**Za mało VRAM dla modelu Ollama:**
- Otwórz **"🧹 Zwolnij VRAM"** w sekcji Ollama — zamknij zbędne aplikacje (przeglądarkę itp.)
- Wybierz mniejszy model (np. `qwen2.5:1.5b` zamiast `qwen2.5:7b`)

**Tłumaczenie jest wolne:**
- Upewnij się że Ollama używa GPU: podczas tłumaczenia sprawdź `nvidia-smi`
- Jeśli widać `100% CPU` — zamknij inne aplikacje żeby zwolnić VRAM

---

## Obsługiwane formaty wideo

`.avi` `.mkv` `.mp4` `.mov` `.wmv` — i każdy inny format obsługiwany przez ffmpeg.

## Obsługiwane języki

Ponad 200 języków przez NLLB-200, najpopularniejsze przez Ollama i LibreTranslate.
W interfejsie dostępne: polski, angielski, niemiecki, francuski, hiszpański, ukraiński,
rosyjski, japoński, chiński, włoski, niderlandzki, czeski, węgierski, arabski, koreański,
szwedzki, portugalski, turecki i inne.

---

## Licencja

Projekt open-source. Modele AI używane przez aplikację podlegają własnym licencjom:
- Whisper: [MIT](https://github.com/openai/whisper/blob/main/LICENSE)
- NLLB-200: [CC-BY-NC 4.0](https://huggingface.co/facebook/nllb-200-distilled-600M)
- Qwen 2.5: [Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-3B)
- Ollama: [MIT](https://github.com/ollama/ollama/blob/main/LICENSE)
