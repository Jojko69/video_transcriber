"""
Główne okno aplikacji VideoTranscriber.

Układ:
  ┌─────────────────────────────────────────────────────┐
  │  Nagłówek                                            │
  │  [Wybierz plik wideo]  /ścieżka/do/pliku.mkv        │
  │  Język źródłowy ▼   Język docelowy ▼   Model ▼  Fmt │
  │  Folder docelowy                                      │
  │  [Pobierz modele]      [▶ Rozpocznij] [✕ Anuluj]   │
  │  ████████████░░░░  65%   Transkrypcja (12/24)        │
  │  ┌──────────── Dziennik operacji ──────────────────┐  │
  │  │ [12:01:05] Model załadowany...                  │  │
  │  └─────────────────────────────────────────────────┘  │
  └─────────────────────────────────────────────────────┘
"""
from datetime import datetime
from pathlib import Path

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QComboBox,
    QProgressBar, QTextEdit, QCheckBox, QGroupBox,
    QSizePolicy, QFrame, QSpacerItem, QLineEdit,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from core.worker import TranscriptionWorker
from core.translation_engine import EngineConfig
from core.subtitle_search_worker import SubtitleSearchWorker


# Języki źródłowe (język w pliku wideo) — None = automatyczne wykrywanie przez Whisper
# Wartości to kody ISO 639-1 rozpoznawane przez Whisper
SOURCE_LANGUAGES: dict[str, str | None] = {
    "🔍 Automatyczne wykrywanie": None,
    "Angielski":   "en",
    "Polski":      "pl",
    "Niemiecki":   "de",
    "Francuski":   "fr",
    "Hiszpański":  "es",
    "Ukraiński":   "uk",
    "Rosyjski":    "ru",
    "Japoński":    "ja",
    "Chiński":     "zh",
    "Włoski":      "it",
    "Niderlandzki":"nl",
    "Czeski":      "cs",
    "Węgierski":   "hu",
    "Arabski":     "ar",
    "Koreański":   "ko",
    "Szwedzki":    "sv",
    "Portugalski": "pt",
    "Turecki":     "tr",
}

# Języki docelowe (język tłumaczenia) — kody NLLB-200
TARGET_LANGUAGES: dict[str, str] = {
    "Polski":                "pol_Latn",
    "Angielski":             "eng_Latn",
    "Niemiecki":             "deu_Latn",
    "Francuski":             "fra_Latn",
    "Hiszpański":            "spa_Latn",
    "Ukraiński":             "ukr_Cyrl",
    "Rosyjski":              "rus_Cyrl",
    "Japoński":              "jpn_Jpan",
    "Chiński (uproszczony)": "zho_Hans",
    "Włoski":                "ita_Latn",
    "Niderlandzki":          "nld_Latn",
    "Czeski":                "ces_Latn",
    "Węgierski":             "hun_Latn",
    "Arabski":               "arb_Arab",
    "Koreański":             "kor_Hang",
    "Szwedzki":              "swe_Latn",
    "Portugalski":           "por_Latn",
    "Turecki":               "tur_Latn",
}

# Dostępne modele Whisper z wymaganiami VRAM
WHISPER_MODELS = ["large-v3", "large-v2", "medium", "small", "base", "tiny"]
WHISPER_VRAM_INFO = {
    "large-v3": "~6 GB VRAM",
    "large-v2": "~6 GB VRAM",
    "medium":   "~3 GB VRAM",
    "small":    "~1 GB VRAM",
    "base":     "~1 GB VRAM",
    "tiny":     "~1 GB VRAM",
}

# Modele Ollama — wyświetlane na liście rozwijanej (edytowalnej)
OLLAMA_MODELS: list[str] = [
    "qwen2.5:3b",    # zalecane: ~2 GB VRAM, świetne tłumaczenie
    "qwen2.5:7b",    # lepsza jakość: ~4.4 GB VRAM
    "mistral:7b",    # alternatywa: ~4.1 GB VRAM
    "llama3.2:3b",   # Meta: ~2 GB VRAM
    "gemma3:2b",     # Google: ~1.5 GB VRAM, bardzo szybki
    "phi3:mini",     # Microsoft: ~2.3 GB VRAM
    "qwen2.5:1.5b",  # ultra lekki: ~1 GB VRAM
]

# Silniki tłumaczenia: etykieta → identyfikator wewnętrzny
TRANSLATION_ENGINES: dict[str, str] = {
    "Ollama — lokalny LLM (qwen2.5:3b, Mistral i inne)":      "ollama",
    "OPUS-MT (offline, Helsinki-NLP, ~300 MB/parę)":           "opus",
    "NLLB-200 (offline, bez klucza)":                          "nllb",
    "LibreTranslate (online, bez klucza lub darmowy klucz)":   "libretranslate",
    "DeepL (online, darmowy klucz — 500K znaków/miesiąc)":    "deepl",
}

# Dostępne rozmiary modeli NLLB-200
NLLB_MODELS: dict[str, str] = {
    "600M — szybszy, ~1.2 GB":    "facebook/nllb-200-distilled-600M",
    "1.3B — lepsza jakość, ~3 GB": "facebook/nllb-200-distilled-1.3B",
}


class MainWindow(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VideoTranscriber — Transkrypcja i Tłumaczenie (offline)")
        self.setMinimumSize(860, 700)
        self.resize(1000, 760)

        self._video_path: str | None = None
        self._output_dir: str | None = None
        self._worker: TranscriptionWorker | None = None
        self._cuda_warning: str | None = None

        # Dane z modułu napisów — ustawiane przez dialog SubtitleDialog
        self._srt_to_translate: str | None = None   # Ścieżka do SRT do przetłumaczenia
        self._srt_source_lang:  str | None = None   # Język pobranego SRT (np. "en")
        self._subtitle_worker: SubtitleSearchWorker | None = None

        self._build_ui()
        self._load_engine_settings()

        # Pokaż ostrzeżenie o GPU po zbudowaniu UI (log jest już dostępny)
        if self._cuda_warning:
            for line in self._cuda_warning.strip().splitlines():
                self._log(f'<span style="color:#ffb347">{line}</span>')

        # Zwolnij modele Ollamy z VRAM po poprzedniej sesji (po 300ms — UI już gotowe)
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(300, self._cleanup_ollama_vram)

    # ─────────────────────────── budowanie UI ────────────────────────────────

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setSpacing(10)
        layout.setContentsMargins(18, 18, 18, 18)

        layout.addWidget(self._make_header())
        layout.addWidget(self._make_separator())
        layout.addWidget(self._make_file_section())
        layout.addWidget(self._make_subtitle_section())
        layout.addLayout(self._make_settings_row())
        layout.addWidget(self._make_engine_section())
        layout.addWidget(self._make_output_section())
        layout.addWidget(self._make_separator())
        layout.addLayout(self._make_buttons_row())
        layout.addWidget(self._make_progress_section())
        layout.addWidget(self._make_log_section(), stretch=1)

    def _make_header(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)

        title = QLabel("🎬  VideoTranscriber")
        title.setFont(QFont("Segoe UI", 17, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)

        sub = QLabel(
            "Whisper (transkrypcja)  +  NLLB-200 (tłumaczenie)  —  w pełni offline po pobraniu modeli"
        )
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("color: #888; font-size: 10px;")
        v.addWidget(sub)

        return w

    def _make_separator(self) -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _make_file_section(self) -> QGroupBox:
        grp = QGroupBox("Plik wideo źródłowy")
        row = QHBoxLayout(grp)

        self._lbl_file = QLabel("Nie wybrano pliku")
        self._lbl_file.setStyleSheet("color: #888; font-style: italic;")
        self._lbl_file.setWordWrap(True)
        self._lbl_file.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        row.addWidget(self._lbl_file)

        btn = QPushButton("📂  Wybierz plik")
        btn.setFixedWidth(150)
        btn.clicked.connect(self._on_browse_file)
        row.addWidget(btn)

        return grp

    def _make_subtitle_section(self) -> QGroupBox:
        """
        Sekcja napisów zewnętrznych — klucz API OpenSubtitles + status wyszukiwania.

        Wyszukiwanie uruchamia się automatycznie po wybraniu pliku wideo.
        Klucz API jest zapisywany do settings.json (tak jak inne klucze).
        """
        grp = QGroupBox("Napisy zewnętrzne (OpenSubtitles)")
        lay = QVBoxLayout(grp)
        lay.setSpacing(6)

        # ── Wiersz 1: Klucz API ───────────────────────────────────────────
        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("Klucz API:"))

        self._txt_osub_key = QLineEdit()
        self._txt_osub_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._txt_osub_key.setPlaceholderText(
            "Darmowy klucz na opensubtitles.com/en/consumers"
        )
        self._txt_osub_key.setToolTip(
            "Klucz API OpenSubtitles — bezpłatny po rejestracji na opensubtitles.com.\n"
            "Limit: 5 pobrań / dzień (bezpłatne konto).\n"
            "Wyszukiwanie jest nieograniczone."
        )
        # Wczytaj zapisany klucz
        from utils.api_key_store import get_api_key
        self._txt_osub_key.setText(get_api_key("opensubtitles"))
        key_row.addWidget(self._txt_osub_key, stretch=1)

        btn_save_key = QPushButton("Zapisz")
        btn_save_key.setFixedWidth(65)
        btn_save_key.setToolTip("Zapisz klucz API do ustawień aplikacji")
        btn_save_key.clicked.connect(self._on_save_osub_key)
        key_row.addWidget(btn_save_key)
        lay.addLayout(key_row)

        # ── Wiersz 2: Status + przyciski ─────────────────────────────────
        status_row = QHBoxLayout()

        self._lbl_subtitle_status = QLabel("Wybierz plik wideo, aby automatycznie wyszukać napisy.")
        self._lbl_subtitle_status.setStyleSheet("color: #888; font-size: 10px;")
        self._lbl_subtitle_status.setWordWrap(True)
        status_row.addWidget(self._lbl_subtitle_status, stretch=1)

        self._btn_show_subtitles = QPushButton("📋  Pokaż wyniki")
        self._btn_show_subtitles.setFixedWidth(130)
        self._btn_show_subtitles.setEnabled(False)
        self._btn_show_subtitles.setToolTip("Otwórz okno z wynikami wyszukiwania napisów")
        self._btn_show_subtitles.clicked.connect(self._on_show_subtitle_dialog)
        status_row.addWidget(self._btn_show_subtitles)

        self._btn_search_subtitles = QPushButton("🔍  Szukaj ponownie")
        self._btn_search_subtitles.setFixedWidth(140)
        self._btn_search_subtitles.setEnabled(False)
        self._btn_search_subtitles.setToolTip("Wyszukaj napisy ponownie dla wybranego pliku")
        self._btn_search_subtitles.clicked.connect(self._on_search_subtitles_manual)
        status_row.addWidget(self._btn_search_subtitles)

        lay.addLayout(status_row)

        # Przechowaj ostatnie wyniki wyszukiwania żeby można je było pokazać ponownie
        self._last_subtitle_results: list = []

        return grp

    def _make_settings_row(self) -> QHBoxLayout:
        row = QHBoxLayout()

        # ── Język źródłowy (w pliku wideo) ────────────────────────────────
        src_grp = QGroupBox("Język źródłowy (wideo)")
        src_lay = QVBoxLayout(src_grp)
        self._combo_src_lang = QComboBox()
        for name in SOURCE_LANGUAGES:
            self._combo_src_lang.addItem(name)
        # Domyślnie: angielski (najczęstszy przypadek użycia)
        self._combo_src_lang.setCurrentText("Angielski")
        self._combo_src_lang.setToolTip(
            "Język mówiony w pliku wideo.\n"
            "'Automatyczne wykrywanie' — Whisper sam rozpozna język\n"
            "(wolniejsze o kilka sekund przy starcie transkrypcji)."
        )
        src_lay.addWidget(self._combo_src_lang)
        row.addWidget(src_grp)

        # ── Język docelowy (tłumaczenie) ────────────────────────────────
        tgt_grp = QGroupBox("Język docelowy (tłumaczenie)")
        tgt_lay = QVBoxLayout(tgt_grp)
        self._combo_tgt_lang = QComboBox()
        for name in TARGET_LANGUAGES:
            self._combo_tgt_lang.addItem(name)
        tgt_lay.addWidget(self._combo_tgt_lang)
        row.addWidget(tgt_grp)

        # ── Model Whisper ────────────────────────────────────────────────
        model_grp = QGroupBox("Model Whisper (transkrypcja)")
        model_lay = QVBoxLayout(model_grp)
        self._combo_model = QComboBox()
        for m in WHISPER_MODELS:
            self._combo_model.addItem(f"{m}  ({WHISPER_VRAM_INFO[m]})")
        self._combo_model.setCurrentIndex(1)  # large-v2 jako domyślny
        self._combo_model.setToolTip(
            "Model Whisper do transkrypcji mowy na tekst.\n"
            "Większy model = lepsza jakość, ale więcej VRAM i czas ładowania."
        )
        model_lay.addWidget(self._combo_model)
        row.addWidget(model_grp)

        # ── Format wyjściowy ─────────────────────────────────────────────
        fmt_grp = QGroupBox("Format wyjściowy")
        fmt_lay = QHBoxLayout(fmt_grp)
        self._chk_srt = QCheckBox(".SRT")
        self._chk_txt = QCheckBox(".TXT")
        self._chk_srt.setChecked(True)
        self._chk_txt.setChecked(False)
        self._chk_srt.setToolTip("Napisy kompatybilne z VLC, mpv, MPC-HC, Kodi")
        self._chk_txt.setToolTip("Plik tekstowy ze znacznikami [HH:MM:SS --> HH:MM:SS]")
        fmt_lay.addWidget(self._chk_srt)
        fmt_lay.addWidget(self._chk_txt)
        fmt_lay.addStretch()
        row.addWidget(fmt_grp)

        # ── Urządzenie obliczeniowe ──────────────────────────────────────
        dev_grp = QGroupBox("Urządzenie")
        dev_lay = QVBoxLayout(dev_grp)
        self._combo_device = QComboBox()
        self._combo_device.setToolTip(
            "Auto — GPU jeśli dostępne, w przeciwnym razie CPU\n"
            "GPU (CUDA) — wymaga karty NVIDIA z zainstalowanym CUDA\n"
            "CPU — wolniejsze, ale zawsze dostępne"
        )
        dev_lay.addWidget(self._combo_device)
        row.addWidget(dev_grp)

        # Wypełnij listę urządzeń — sprawdź GPU przy starcie
        self._populate_device_combo()

        return row

    def _populate_device_combo(self) -> None:
        """
        Wypełnia listę urządzeń na podstawie faktycznej dostępności GPU.
        Wykrywa też przyczynę niedostępności CUDA (brak torch-cuda, brak sterownika).
        """
        self._combo_device.clear()

        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            mps_ok  = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

            if cuda_ok or mps_ok:
                self._combo_device.addItem("🔄 Auto (GPU → CPU)")

                # NVIDIA CUDA
                if cuda_ok:
                    for i in range(torch.cuda.device_count()):
                        props   = torch.cuda.get_device_properties(i)
                        vram_gb = props.total_memory / (1024 ** 3)
                        self._combo_device.addItem(
                            f"⚡ GPU {i}: {props.name} ({vram_gb:.0f} GB)"
                        )

                # Apple Silicon MPS
                if mps_ok:
                    self._combo_device.addItem("🍎 Apple Silicon GPU (MPS)")

                self._combo_device.addItem("🖥️ CPU")
                self._combo_device.setCurrentIndex(0)

            else:
                # Brak GPU — ustal przyczynę
                reason = self._gpu_unavailable_reason(torch)
                self._combo_device.addItem("🖥️ CPU (jedyne dostępne)")
                self._combo_device.setCurrentIndex(0)
                self._cuda_warning = reason

        except ImportError:
            self._combo_device.addItem("🖥️ CPU (brak torch)")
            self._combo_device.setCurrentIndex(0)
            self._cuda_warning = "Biblioteka 'torch' nie jest zainstalowana."

    @staticmethod
    def _gpu_unavailable_reason(torch) -> str:
        """Zwraca czytelny komunikat o przyczynie braku GPU."""
        import sys, platform
        py_ver = sys.version_info

        # macOS bez Apple Silicon
        if platform.system() == "Darwin":
            return (
                "Brak GPU — CUDA nie działa na macOS.\n"
                "Na Apple Silicon (M1/M2/M3/M4) MPS powinno być dostępne.\n"
                "Sprawdź czy masz PyTorch ≥ 1.12: pip install --upgrade torch"
            )

        # Windows/Linux — PyTorch CPU-only build
        if "+cpu" in torch.__version__:
            return (
                "Zainstalowana jest wersja CPU-only PyTorch.\n"
                "Aby użyć GPU NVIDIA, uruchom aplikację przez start.bat\n"
                "(używa środowiska venv312 z CUDA)."
            )

        # Python 3.14 + torch < 2.12
        if py_ver >= (3, 14) and tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 12):
            return (
                f"PyTorch {torch.__version__} nie obsługuje CUDA dla Pythona "
                f"{py_ver.major}.{py_ver.minor}.\n"
                "Uruchom aplikację przez start.bat (środowisko Python 3.12 + CUDA)."
            )

        return "GPU niedostępne — sprawdź sterowniki NVIDIA lub zainstaluj PyTorch z CUDA."

    def _make_engine_section(self) -> QGroupBox:
        """Sekcja wyboru silnika tłumaczenia z opcjami dla każdego silnika."""
        grp = QGroupBox("Silnik tłumaczenia")
        lay = QVBoxLayout(grp)
        lay.setSpacing(6)

        # ── Wiersz 1: wybór silnika + checkbox szybki tryb ────────────────
        row1 = QHBoxLayout()

        self._combo_engine = QComboBox()
        for label in TRANSLATION_ENGINES:
            self._combo_engine.addItem(label)
        self._combo_engine.setToolTip(
            "Ollama: lokalny LLM — dobra jakość, wymaga pobranego modelu.\n"
            "OPUS-MT: specjalistyczny model offline dla konkretnej pary językowej (~300 MB).\n"
            "NLLB-200: wielojęzyczny offline, 200+ języków (~1.2–3 GB).\n"
            "LibreTranslate: wymaga internetu, bez rejestracji (opcjonalny klucz)."
        )
        self._combo_engine.currentIndexChanged.connect(self._on_engine_changed)
        row1.addWidget(self._combo_engine, stretch=3)

        self._chk_fast_mode = QCheckBox("Szybki tryb (NLLB — mniej dokładny, ~4× szybciej)")
        self._chk_fast_mode.setToolTip(
            "Używa num_beams=1 zamiast 4 — znacznie szybszy na CPU,\n"
            "kosztem nieco gorszej jakości tłumaczenia."
        )
        row1.addWidget(self._chk_fast_mode, stretch=2)
        lay.addLayout(row1)

        # ── Wiersz 1b: rozmiar modelu NLLB (widoczny gdy wybrano NLLB) ───
        self._nllb_row = QWidget()
        nllb_lay = QHBoxLayout(self._nllb_row)
        nllb_lay.setContentsMargins(0, 0, 0, 0)
        nllb_lay.addWidget(QLabel("Rozmiar modelu NLLB:"))
        self._combo_nllb_model = QComboBox()
        for label in NLLB_MODELS:
            self._combo_nllb_model.addItem(label)
        self._combo_nllb_model.setToolTip(
            "600M: szybszy, zajmuje ~1.2 GB — dobry dla CPU i słabszych GPU.\n"
            "1.3B: lepsza jakość tłumaczenia, zajmuje ~3 GB — wymaga mocniejszego GPU."
        )
        nllb_lay.addWidget(self._combo_nllb_model)
        nllb_lay.addStretch()
        self._nllb_row.setVisible(False)
        lay.addWidget(self._nllb_row)

        # ── Wiersz 2: URL LibreTranslate (widoczny gdy wybrano LT) ───────
        self._lt_row = QWidget()
        lt_lay = QHBoxLayout(self._lt_row)
        lt_lay.setContentsMargins(0, 0, 0, 0)
        lt_lay.addWidget(QLabel("URL instancji:"))
        self._txt_lt_url = QLineEdit("https://libretranslate.com")
        self._txt_lt_url.setPlaceholderText("https://libretranslate.com")
        self._txt_lt_url.setToolTip(
            "Adres instancji LibreTranslate. Możesz użyć publicznej\n"
            "lub własnej (self-hosted). Pole klucza poniżej jest opcjonalne."
        )
        lt_lay.addWidget(self._txt_lt_url, stretch=3)
        lt_lay.addWidget(QLabel("Klucz (opcjonalny):"))
        self._txt_lt_key = QLineEdit()
        self._txt_lt_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._txt_lt_key.setPlaceholderText("zostaw puste jeśli nie masz klucza")
        self._txt_lt_key.setFixedWidth(220)
        lt_lay.addWidget(self._txt_lt_key)
        btn_save_lt = QPushButton("Zapisz")
        btn_save_lt.setFixedWidth(70)
        btn_save_lt.clicked.connect(self._on_save_lt_settings)
        lt_lay.addWidget(btn_save_lt)
        self._lt_row.setVisible(False)
        lay.addWidget(self._lt_row)

        # ── Wiersz 2b: klucz DeepL (widoczny gdy wybrano DeepL) ──────────
        self._deepl_row = QWidget()
        deepl_lay = QHBoxLayout(self._deepl_row)
        deepl_lay.setContentsMargins(0, 0, 0, 0)
        deepl_lay.addWidget(QLabel("Klucz API DeepL:"))
        self._txt_deepl_key = QLineEdit()
        self._txt_deepl_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._txt_deepl_key.setPlaceholderText("xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx:fx")
        self._txt_deepl_key.setToolTip(
            "Klucz API DeepL Free — uzyskasz go bezplatnie na deepl.com/pro.\n"
            "Darmowy plan: 500 000 znakow/miesiac.\n"
            "Klucze Free koncza sie na ':fx' (np. abc123...:fx)."
        )
        deepl_lay.addWidget(self._txt_deepl_key, stretch=3)
        btn_save_deepl = QPushButton("Zapisz")
        btn_save_deepl.setFixedWidth(70)
        btn_save_deepl.clicked.connect(self._on_save_deepl_key)
        deepl_lay.addWidget(btn_save_deepl)
        self._deepl_row.setVisible(False)
        lay.addWidget(self._deepl_row)

        # ── Wiersz 3: ustawienia Ollama (widoczny gdy wybrano Ollama) ─────
        self._ollama_row = QWidget()
        ollama_lay = QHBoxLayout(self._ollama_row)
        ollama_lay.setContentsMargins(0, 0, 0, 0)
        ollama_lay.addWidget(QLabel("URL Ollamy:"))
        self._txt_ollama_url = QLineEdit("http://localhost:11434")
        self._txt_ollama_url.setPlaceholderText("http://localhost:11434")
        self._txt_ollama_url.setToolTip(
            "Adres serwera Ollama. Domyślnie działa lokalnie na porcie 11434.\n"
            "Zmień tylko jeśli uruchamiasz Ollama na innej maszynie lub porcie."
        )
        self._txt_ollama_url.setFixedWidth(200)
        ollama_lay.addWidget(self._txt_ollama_url)
        ollama_lay.addWidget(QLabel("Model:"))
        # Lista popularnych modeli — edytowalna, żeby można wpisać własny
        self._combo_ollama_model = QComboBox()
        self._combo_ollama_model.setEditable(True)
        self._combo_ollama_model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for m in OLLAMA_MODELS:
            self._combo_ollama_model.addItem(m)
        self._combo_ollama_model.setCurrentText("qwen2.5:3b")
        self._combo_ollama_model.setToolTip(
            "Wybierz model Ollama lub wpisz własny.\n"
            "Model musi być wcześniej pobrany: ollama pull <nazwa>\n"
            "Zalecane dla 8 GB VRAM: qwen2.5:3b lub qwen2.5:7b"
        )
        self._combo_ollama_model.setFixedWidth(180)
        ollama_lay.addWidget(self._combo_ollama_model)
        btn_save_ollama = QPushButton("Zapisz")
        btn_save_ollama.setFixedWidth(65)
        btn_save_ollama.clicked.connect(self._on_save_ollama_settings)
        ollama_lay.addWidget(btn_save_ollama)
        self._btn_free_vram = QPushButton("🧹 Zwolnij VRAM")
        self._btn_free_vram.setFixedWidth(120)
        self._btn_free_vram.setToolTip(
            "Zamyka Microsoft Edge i zwalnia zajmowaną przez niego pamięć GPU.\n"
            "Przydatne gdy brakuje VRAM dla modelu Ollama."
        )
        self._btn_free_vram.clicked.connect(self._on_free_vram)
        ollama_lay.addWidget(self._btn_free_vram)
        ollama_lay.addStretch()
        self._ollama_row.setVisible(False)
        lay.addWidget(self._ollama_row)

        return grp

    def _on_engine_changed(self, idx: int) -> None:
        """Pokazuje/ukrywa pola konfiguracji w zależności od wybranego silnika."""
        engine_id = list(TRANSLATION_ENGINES.values())[idx]
        self._ollama_row.setVisible(engine_id == "ollama")
        self._lt_row.setVisible(engine_id == "libretranslate")
        self._deepl_row.setVisible(engine_id == "deepl")
        self._chk_fast_mode.setVisible(engine_id == "nllb")
        self._nllb_row.setVisible(engine_id == "nllb")

    def _load_engine_settings(self) -> None:
        """Wczytuje zapisane ustawienia silnika przy starcie aplikacji."""
        from utils.api_key_store import get_api_key, get_engine_preference
        prefs = get_engine_preference()
        engine_id = prefs.get("engine", "ollama")
        for i, eid in enumerate(TRANSLATION_ENGINES.values()):
            if eid == engine_id:
                self._combo_engine.setCurrentIndex(i)
                break
        self._chk_fast_mode.setChecked(prefs.get("nllb_fast", False))
        # Rozmiar modelu NLLB — szukaj po wartości (ID modelu)
        saved_nllb_model = prefs.get("nllb_model", "facebook/nllb-200-distilled-600M")
        for i, model_id in enumerate(NLLB_MODELS.values()):
            if model_id == saved_nllb_model:
                self._combo_nllb_model.setCurrentIndex(i)
                break
        saved_url = prefs.get("libretranslate_url", "https://libretranslate.com")
        if saved_url:
            self._txt_lt_url.setText(saved_url)
        self._txt_lt_key.setText(get_api_key("libretranslate"))
        self._txt_deepl_key.setText(get_api_key("deepl"))
        ollama_url = prefs.get("ollama_url", "http://localhost:11434")
        ollama_model = prefs.get("ollama_model", "qwen2.5:3b")
        self._txt_ollama_url.setText(ollama_url)
        self._combo_ollama_model.setCurrentText(ollama_model)
        # Wywołaj raz ręcznie żeby pokazać/ukryć odpowiednie wiersze
        self._on_engine_changed(self._combo_engine.currentIndex())

    def _on_save_ollama_settings(self) -> None:
        """Zapisuje URL i nazwę modelu Ollama."""
        from utils.api_key_store import save_engine_preference, get_engine_preference
        prefs = get_engine_preference()
        prefs["ollama_url"]   = self._txt_ollama_url.text().strip() or "http://localhost:11434"
        prefs["ollama_model"] = self._combo_ollama_model.currentText().strip() or "qwen2.5:3b"
        save_engine_preference(prefs)
        self._log(f"✓ Ustawienia Ollama zapisane (model: {prefs['ollama_model']})")

    def _on_save_lt_settings(self) -> None:
        """Zapisuje URL i opcjonalny klucz LibreTranslate."""
        from utils.api_key_store import set_api_key, save_engine_preference, get_engine_preference
        prefs = get_engine_preference()
        prefs["libretranslate_url"] = self._txt_lt_url.text().strip()
        save_engine_preference(prefs)
        set_api_key("libretranslate", self._txt_lt_key.text().strip())
        self._log("✓ Ustawienia LibreTranslate zapisane")

    def _on_save_deepl_key(self) -> None:
        """Zapisuje klucz API DeepL i weryfikuje czy jest poprawny."""
        from utils.api_key_store import set_api_key
        key = self._txt_deepl_key.text().strip()
        set_api_key("deepl", key)
        if not key:
            self._log("✓ Klucz DeepL wyczyszczony")
            return
        # Szybka weryfikacja klucza przez API (get_usage — nie zużywa limitu)
        try:
            import deepl
            usage = deepl.Translator(key).get_usage()
            char_count  = usage.character.count  if usage.character else 0
            char_limit  = usage.character.limit  if usage.character else 0
            used_pct    = round(char_count / char_limit * 100, 1) if char_limit else 0
            self._log(
                f"✓ Klucz DeepL zapisany i zweryfikowany. "
                f"Wykorzystanie: {char_count:,} / {char_limit:,} zn. ({used_pct}%)"
            )
        except ImportError:
            set_api_key("deepl", key)
            self._log("✓ Klucz DeepL zapisany (brak biblioteki deepl — weryfikacja pominięta)")
        except Exception as exc:
            self._log(
                f"⚠ Klucz DeepL zapisany, ale weryfikacja nie powiodła się: {exc}\n"
                "  Sprawdź czy klucz jest poprawny i czy masz połączenie z internetem."
            )

    def _cleanup_ollama_vram(self) -> None:
        """
        Zwalnia załadowane modele Ollamy z VRAM przy starcie aplikacji.

        Ollama trzyma model w VRAM przez 5 minut po ostatnim użyciu.
        Przy kolejnym uruchomieniu aplikacji model z poprzedniej sesji
        może nadal zajmować kilka GB — ta metoda go zwalnia przez API.
        """
        import urllib.request, json

        ollama_url = self._txt_ollama_url.text().strip() or "http://localhost:11434"

        # Sprawdź jakie modele są aktualnie załadowane w VRAM
        try:
            resp = urllib.request.urlopen(f"{ollama_url}/api/ps", timeout=3)
            data = json.loads(resp.read().decode())
            loaded = [m["name"] for m in data.get("models", [])]
        except Exception:
            return  # Ollama nie działa lub błąd sieci — pomijamy

        if not loaded:
            return  # Nic załadowanego — VRAM jest już wolne

        for model_name in loaded:
            try:
                payload = json.dumps({
                    "model":      model_name,
                    "keep_alive": 0,
                    "prompt":     "",
                }).encode("utf-8")
                req = urllib.request.Request(
                    url     = f"{ollama_url}/api/generate",
                    data    = payload,
                    headers = {"Content-Type": "application/json"},
                    method  = "POST",
                )
                urllib.request.urlopen(req, timeout=10)
                self._log(
                    f'<span style="color:#aaffaa">'
                    f"↩ VRAM oczyszczone: model '{model_name}' zwolniony z poprzedniej sesji"
                    f"</span>"
                )
            except Exception:
                pass  # Nie przerywamy startu aplikacji przy błędzie

    def _on_free_vram(self) -> None:
        """Otwiera okno menedżera pamięci GPU."""
        from ui.vram_dialog import VramDialog
        dlg = VramDialog(self)
        dlg.exec()

    def _make_output_section(self) -> QGroupBox:
        grp = QGroupBox("Folder zapisu pliku wyjściowego")
        row = QHBoxLayout(grp)

        self._lbl_output = QLabel("(Taki sam folder jak plik źródłowy)")
        self._lbl_output.setStyleSheet("color: #888; font-style: italic;")
        self._lbl_output.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        row.addWidget(self._lbl_output)

        btn = QPushButton("📁  Zmień")
        btn.setFixedWidth(100)
        btn.clicked.connect(self._on_browse_output)
        row.addWidget(btn)

        return grp

    def _make_buttons_row(self) -> QHBoxLayout:
        row = QHBoxLayout()

        self._btn_download = QPushButton("⬇  Pobierz modele")
        self._btn_download.setFixedHeight(38)
        self._btn_download.setToolTip(
            "Pobierz modele Whisper i NLLB-200 przed pierwszym uruchomieniem.\n"
            "Wymagane połączenie z internetem — jednorazowo (~7 GB łącznie)."
        )
        self._btn_download.clicked.connect(self._on_download_models)
        row.addWidget(self._btn_download)

        row.addItem(QSpacerItem(20, 0, QSizePolicy.Policy.Expanding))

        self._btn_start = QPushButton("▶  Rozpocznij")
        self._btn_start.setFixedHeight(38)
        self._btn_start.setEnabled(False)
        self._btn_start.setStyleSheet(
            "QPushButton { background-color: #1e6b1e; font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #27902a; }"
            "QPushButton:disabled { background-color: #333; color: #555; }"
        )
        self._btn_start.clicked.connect(self._on_start)
        row.addWidget(self._btn_start)

        self._btn_cancel = QPushButton("✕  Anuluj")
        self._btn_cancel.setFixedHeight(38)
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.setStyleSheet(
            "QPushButton { background-color: #6b1e1e; font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #902727; }"
            "QPushButton:disabled { background-color: #333; color: #555; }"
        )
        self._btn_cancel.clicked.connect(self._on_cancel)
        row.addWidget(self._btn_cancel)

        return row

    def _make_progress_section(self) -> QGroupBox:
        grp = QGroupBox("Postęp przetwarzania")
        lay = QVBoxLayout(grp)
        lay.setSpacing(4)

        self._lbl_status = QLabel("Gotowy do pracy")
        self._lbl_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_status.setStyleSheet("font-size: 11px;")
        lay.addWidget(self._lbl_status)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFixedHeight(20)
        self._progress.setTextVisible(True)
        self._progress.setStyleSheet(
            "QProgressBar { border-radius: 4px; text-align: center; }"
            "QProgressBar::chunk { background-color: #3a86ff; border-radius: 4px; }"
        )
        lay.addWidget(self._progress)

        return grp

    def _make_log_section(self) -> QGroupBox:
        grp = QGroupBox("Dziennik operacji")
        lay = QVBoxLayout(grp)

        self._log_area = QTextEdit()
        self._log_area.setReadOnly(True)
        self._log_area.setFont(QFont("Consolas", 9))
        self._log_area.setStyleSheet(
            "QTextEdit { background-color: #141414; color: #c8c8c8; "
            "border: 1px solid #3a3a3a; border-radius: 4px; }"
        )
        lay.addWidget(self._log_area)

        return grp

    # ─────────────────────────── obsługa zdarzeń ─────────────────────────────

    def _on_browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Wybierz plik wideo",
            self._video_path or "",
            "Pliki wideo (*.avi *.mkv *.mp4 *.mov *.wmv);;Wszystkie pliki (*)"
        )
        if not path:
            return
        self._video_path = path
        display = path if len(path) < 80 else "…" + path[-77:]
        self._lbl_file.setText(display)
        self._lbl_file.setStyleSheet("color: #ddd;")
        self._lbl_file.setToolTip(path)
        self._btn_start.setEnabled(True)
        self._log(f"Wybrano plik: <b>{Path(path).name}</b>")
        self._log(f"Ścieżka: {path}")

        # Wyczyść poprzedni wynik SRT przy zmianie pliku
        self._srt_to_translate = None
        self._srt_source_lang  = None
        self._last_subtitle_results = []
        self._btn_show_subtitles.setEnabled(False)
        self._btn_search_subtitles.setEnabled(True)

        # Automatycznie wyszukaj napisy jeśli klucz API jest skonfigurowany
        self._start_subtitle_search()

    def _start_subtitle_search(self) -> None:
        """Uruchamia wyszukiwanie napisów w tle (jeśli klucz API jest ustawiony)."""
        api_key = self._txt_osub_key.text().strip()
        if not api_key:
            self._lbl_subtitle_status.setText(
                "Brak klucza API — wpisz klucz OpenSubtitles powyżej, aby wyszukiwać napisy."
            )
            return
        if not self._video_path:
            return

        # Zatrzymaj poprzednie wyszukiwanie jeśli trwa
        if self._subtitle_worker and self._subtitle_worker.isRunning():
            self._subtitle_worker.terminate()
            self._subtitle_worker.wait()

        filename = Path(self._video_path).stem
        self._lbl_subtitle_status.setText(f"🔍 Szukam napisów dla: {filename}…")
        self._btn_show_subtitles.setEnabled(False)

        self._subtitle_worker = SubtitleSearchWorker(
            video_path = self._video_path,
            api_key    = api_key,
            languages  = ["pl", "en"],
            parent     = self,
        )
        self._subtitle_worker.results_signal.connect(self._on_subtitles_found)
        self._subtitle_worker.error_signal.connect(self._on_subtitle_search_error)
        self._subtitle_worker.hash_computed.connect(
            lambda h: self._log(
                f'<span style="color:#555">🔑 Hash pliku: {h}</span>'
            )
        )
        self._subtitle_worker.start()

    def _on_subtitles_found(self, results: list) -> None:
        """Wywoływana gdy wyszukiwanie zakończy się wynikami."""
        self._last_subtitle_results = results

        if not results:
            self._lbl_subtitle_status.setText(
                "Nie znaleziono napisów dla tego pliku. Zostanie użyta transkrypcja Whisper."
            )
            self._lbl_subtitle_status.setStyleSheet("color: #888; font-size: 10px;")
            self._btn_show_subtitles.setEnabled(False)
            return

        # Podsumowanie znalezionych napisów
        pl_count = sum(1 for r in results if r.language == "pl")
        en_count = sum(1 for r in results if r.language == "en")
        parts = []
        if pl_count:
            parts.append(f"🇵🇱 {pl_count} polsk{'i' if pl_count == 1 else 'ich'}")
        if en_count:
            parts.append(f"🇬🇧 {en_count} angielski{'ch' if en_count != 1 else ''}")
        other = len(results) - pl_count - en_count
        if other:
            parts.append(f"+ {other} inne")

        summary = "  |  ".join(parts)
        color = "#7ddd7d" if pl_count else "#7db3ff"

        # Gdy są polskie napisy — wyraźna informacja w statusie
        if pl_count:
            status_text = f"✅ Znaleziono napisy polskie! ({summary}) — kliknij '📋 Pokaż wyniki'"
        else:
            status_text = f"Znaleziono: {summary}   — kliknij '📋 Pokaż wyniki'"

        self._lbl_subtitle_status.setText(status_text)
        self._lbl_subtitle_status.setStyleSheet(f"color: {color}; font-size: 10px;")
        self._btn_show_subtitles.setEnabled(True)
        self._log(
            f'<span style="color:{color}">🔍 Napisy: znaleziono {len(results)} wyników '
            f'({summary}) — kliknij Pokaz wyniki</span>'
        )

    def _on_subtitle_search_error(self, msg: str) -> None:
        """Wywoływana gdy wyszukiwanie zakończy się błędem."""
        self._lbl_subtitle_status.setText(f"Błąd wyszukiwania: {msg[:120]}")
        self._lbl_subtitle_status.setStyleSheet("color: #ff9966; font-size: 10px;")
        self._log(f'<span style="color:#ff9966">⚠ Wyszukiwanie napisów: {msg}</span>')

    def _on_show_subtitle_dialog(self) -> None:
        """Otwiera dialog z wynikami wyszukiwania napisów."""
        if not self._last_subtitle_results:
            return
        from ui.subtitle_dialog import SubtitleDialog

        out_dir = self._output_dir or str(Path(self._video_path).parent)
        dlg = SubtitleDialog(
            parent      = self,
            results     = self._last_subtitle_results,
            video_stem  = Path(self._video_path).stem,
            output_dir  = out_dir,
            api_key     = self._txt_osub_key.text().strip(),
        )
        dlg.exec()

        # Sprawdź czy użytkownik wybrał tłumaczenie pobranego SRT
        if dlg.translation_path:
            self._srt_to_translate = dlg.translation_path
            self._srt_source_lang  = dlg.translation_lang
            self._lbl_subtitle_status.setText(
                f"📥 Tryb: tłumaczenie pobranego SRT "
                f"({Path(dlg.translation_path).name})"
            )
            self._lbl_subtitle_status.setStyleSheet("color: #7db3ff; font-size: 10px;")
            self._log(
                f'<span style="color:#7db3ff">📥 Będzie tłumaczony pobrany SRT: '
                f'<b>{Path(dlg.translation_path).name}</b>'
                f' (pomiń Whisper)</span>'
            )
        else:
            # Użytkownik pominął lub pobrał PL — resetuj tryb SRT jeśli był ustawiony
            if self._srt_to_translate:
                self._srt_to_translate = None
                self._srt_source_lang  = None
                self._log("ℹ Powrót do trybu transkrypcji Whisper")

    def _on_search_subtitles_manual(self) -> None:
        """Ręczne ponowne wyszukiwanie napisów."""
        self._start_subtitle_search()

    def _on_save_osub_key(self) -> None:
        """Zapisuje klucz API OpenSubtitles do ustawień."""
        from utils.api_key_store import set_api_key
        key = self._txt_osub_key.text().strip()
        set_api_key("opensubtitles", key)
        self._log("✓ Klucz API OpenSubtitles zapisany")

    def _on_browse_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Wybierz folder docelowy", self._output_dir or ""
        )
        if not folder:
            return
        self._output_dir = folder
        self._lbl_output.setText(folder)
        self._lbl_output.setStyleSheet("color: #ddd;")
        self._lbl_output.setToolTip(folder)

    def _on_download_models(self) -> None:
        from utils.model_manager import ModelDownloadWorker

        whisper_model = WHISPER_MODELS[self._combo_model.currentIndex()]

        self._btn_download.setEnabled(False)
        self._btn_download.setText("Pobieranie…")
        self._log("─" * 50)
        self._log(f"Pobieranie modeli: Whisper <b>{whisper_model}</b> + NLLB-200-distilled-600M")
        self._log("Wymagane połączenie z internetem. Łączny rozmiar: ~7–8 GB.")

        self._dl_worker = ModelDownloadWorker(whisper_model)
        self._dl_worker.log_signal.connect(self._log)
        self._dl_worker.finished_signal.connect(self._on_download_done)
        self._dl_worker.start()

    def _on_download_done(self, success: bool) -> None:
        self._btn_download.setEnabled(True)
        self._btn_download.setText("⬇  Pobierz modele")
        if success:
            self._log("✓ Wszystkie modele pobrane — aplikacja może teraz pracować offline")
        else:
            self._log(
                '✗ Pobieranie zakończone z błędami.<br>'
                'Jeśli brakuje bibliotek, uruchom w terminalu:<br>'
                '<code style="color:#aaa">pip install transformers sentencepiece '
                'sacremoses accelerate openai-whisper torch</code>'
            )

    def _on_start(self) -> None:
        if not self._video_path:
            self._log("✗ Nie wybrano pliku wideo!")
            return
        if not self._chk_srt.isChecked() and not self._chk_txt.isChecked():
            self._log("✗ Zaznacz co najmniej jeden format wyjściowy (.SRT lub .TXT)!")
            return

        src_lang_name = self._combo_src_lang.currentText()
        src_lang_code = SOURCE_LANGUAGES[src_lang_name]   # None = auto-detect

        tgt_lang_name = self._combo_tgt_lang.currentText()
        tgt_lang_code = TARGET_LANGUAGES[tgt_lang_name]

        model_name  = WHISPER_MODELS[self._combo_model.currentIndex()]
        out_dir     = self._output_dir or str(Path(self._video_path).parent)
        formats    = []
        if self._chk_srt.isChecked():
            formats.append("srt")
        if self._chk_txt.isChecked():
            formats.append("txt")

        # Ustal wybrane urządzenie: "auto", "cuda:0", "cuda:1", "cpu"
        device = self._selected_device()

        # ── Buduj konfigurację silnika tłumaczenia ───────────────────────
        engine_idx = self._combo_engine.currentIndex()
        engine_id  = list(TRANSLATION_ENGINES.values())[engine_idx]
        nllb_model_id = list(NLLB_MODELS.values())[self._combo_nllb_model.currentIndex()]
        # Klucz API: DeepL lub LibreTranslate (zależnie od wybranego silnika)
        api_key = (
            self._txt_deepl_key.text().strip()
            if engine_id == "deepl"
            else self._txt_lt_key.text().strip()
        )
        engine_cfg = EngineConfig(
            engine_name        = engine_id,
            api_key            = api_key,
            libretranslate_url = self._txt_lt_url.text().strip(),
            nllb_fast_mode     = self._chk_fast_mode.isChecked(),
            nllb_model         = nllb_model_id,
            device             = device,
            ollama_url         = self._txt_ollama_url.text().strip() or "http://localhost:11434",
            ollama_model       = self._combo_ollama_model.currentText().strip() or "qwen2.5:3b",
        )
        # Zapisz ostatnio użyte preferencje silnika
        from utils.api_key_store import save_engine_preference
        save_engine_preference({
            "engine":              engine_id,
            "nllb_fast":           engine_cfg.nllb_fast_mode,
            "nllb_model":          engine_cfg.nllb_model,
            "libretranslate_url":  engine_cfg.libretranslate_url,
            "ollama_url":          engine_cfg.ollama_url,
            "ollama_model":        engine_cfg.ollama_model,
        })

        src_display  = src_lang_name if src_lang_code else "Auto-detect"
        engine_label = list(TRANSLATION_ENGINES.keys())[engine_idx]
        self._log("─" * 50)

        self._lock_ui()

        # ── Tryb: tłumaczenie pobranego SRT (bez Whispera) ───────────────
        if self._srt_to_translate:
            from core.srt_translation_worker import SrtTranslationWorker
            srt_name = Path(self._srt_to_translate).name
            self._log(f"Start (tryb SRT): <b>{srt_name}</b> → {tgt_lang_name}")
            self._log(
                f"Silnik: {engine_label} | "
                f"Cel: {tgt_lang_name} | "
                f"Urządzenie: {device.upper()} | "
                f"Formaty: {', '.join(f.upper() for f in formats)}"
            )
            self._worker = SrtTranslationWorker(
                srt_path      = self._srt_to_translate,
                source_lang   = self._srt_source_lang or "en",
                target_lang   = tgt_lang_code,
                engine_config = engine_cfg,
                device        = device,
                output_dir    = out_dir,
                formats       = formats,
            )
        # ── Tryb normalny: transkrypcja Whisper ──────────────────────────
        else:
            self._log(f"Start: <b>{Path(self._video_path).name}</b>")
            self._log(
                f"Whisper: {model_name} | "
                f"Źródło: {src_display} | "
                f"Cel: {tgt_lang_name} | "
                f"Urządzenie: {device.upper()} | "
                f"Formaty: {', '.join(f.upper() for f in formats)}"
            )
            self._log(f"Silnik tłumaczenia: {engine_label}")
            self._worker = TranscriptionWorker(
                video_path    = self._video_path,
                source_lang   = src_lang_code,
                target_lang   = tgt_lang_code,
                whisper_model = model_name,
                device        = device,
                output_dir    = out_dir,
                formats       = formats,
                engine_config = engine_cfg,
            )

        self._worker.progress_signal.connect(self._progress.setValue)
        self._worker.status_signal.connect(self._lbl_status.setText)
        self._worker.log_signal.connect(self._log)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.error_signal.connect(self._on_error)
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._log("⏹ Wysłano sygnał anulowania — zatrzymanie po bieżącym fragmencie…")
            self._btn_cancel.setEnabled(False)
            self._lbl_status.setText("Anulowanie…")

    def _on_finished(self, output_files: list) -> None:
        self._unlock_ui()
        self._progress.setValue(100)
        self._lbl_status.setText("✓ Zakończono pomyślnie")
        self._log("─" * 50)
        self._log("✓ Przetwarzanie zakończone. Pliki wyjściowe:")
        for f in output_files:
            self._log(f"  → {f}")

    def _on_error(self, msg: str) -> None:
        self._unlock_ui()
        self._lbl_status.setText("✗ Błąd przetwarzania")
        self._log("─" * 50)
        self._log(f'<span style="color:#ff6b6b">✗ BŁĄD: {msg}</span>')

    # ─────────────────────────── pomocnicze ──────────────────────────────────

    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_area.append(f'<span style="color:#555">[{ts}]</span> {msg}')
        sb = self._log_area.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _selected_device(self) -> str:
        """Zwraca identyfikator urządzenia na podstawie wyboru w combo."""
        text = self._combo_device.currentText()
        if "Auto" in text:
            return "auto"
        if "CPU" in text:
            return "cpu"
        if "Apple Silicon" in text or "MPS" in text:
            return "mps"
        # "⚡ GPU 0: RTX 3060 Ti (8 GB)" → "cuda:0"
        try:
            gpu_idx = int(text.split("GPU")[1].split(":")[0].strip())
            return f"cuda:{gpu_idx}"
        except Exception:
            return "auto"

    def _lock_ui(self) -> None:
        self._btn_start.setEnabled(False)
        self._btn_cancel.setEnabled(True)
        self._btn_download.setEnabled(False)
        self._combo_src_lang.setEnabled(False)
        self._combo_tgt_lang.setEnabled(False)
        self._combo_model.setEnabled(False)
        self._combo_device.setEnabled(False)
        self._combo_engine.setEnabled(False)
        self._chk_fast_mode.setEnabled(False)
        self._progress.setValue(0)

    def _unlock_ui(self) -> None:
        self._btn_start.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self._btn_download.setEnabled(True)
        self._combo_src_lang.setEnabled(True)
        self._combo_tgt_lang.setEnabled(True)
        self._combo_model.setEnabled(True)
        self._combo_device.setEnabled(True)
        self._combo_engine.setEnabled(True)
        self._chk_fast_mode.setEnabled(True)
