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
    QSizePolicy, QFrame, QSpacerItem,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from core.worker import TranscriptionWorker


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

# Dostępne modele NLLB-200 (tłumaczenie) z wymaganiami VRAM i rozmiarami
NLLB_MODELS: dict[str, str] = {
    "distilled-600M": "facebook/nllb-200-distilled-600M",
    "distilled-1.3B": "facebook/nllb-200-distilled-1.3B",
    "1.3B":           "facebook/nllb-200-1.3B",
    "3.3B":           "facebook/nllb-200-3.3B",
}
NLLB_VRAM_INFO: dict[str, str] = {
    "distilled-600M": "~1.2 GB",
    "distilled-1.3B": "~2.6 GB",
    "1.3B":           "~2.6 GB",
    "3.3B":           "~6.6 GB",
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

        self._build_ui()

        # Pokaż ostrzeżenie o GPU po zbudowaniu UI (log jest już dostępny)
        if self._cuda_warning:
            for line in self._cuda_warning.strip().splitlines():
                self._log(f'<span style="color:#ffb347">{line}</span>')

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
        layout.addLayout(self._make_settings_row())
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

        # ── Model NLLB (tłumaczenie) ─────────────────────────────────────
        nllb_grp = QGroupBox("Model NLLB (tłumaczenie)")
        nllb_lay = QVBoxLayout(nllb_grp)
        self._combo_nllb = QComboBox()
        for name, vram in NLLB_VRAM_INFO.items():
            self._combo_nllb.addItem(f"{name}  ({vram})")
        self._combo_nllb.setCurrentIndex(0)  # distilled-600M jako domyślny
        self._combo_nllb.setToolTip(
            "Model NLLB-200 do tłumaczenia transkrypcji.\n"
            "distilled-600M — szybki, mniejszy (~1.2 GB)\n"
            "distilled-1.3B — lepszy balans jakości i szybkości (~2.6 GB)\n"
            "1.3B / 3.3B — najwyższa jakość, wymaga dużo VRAM"
        )
        nllb_lay.addWidget(self._combo_nllb)
        row.addWidget(nllb_grp)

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
        nllb_key      = list(NLLB_MODELS.keys())[self._combo_nllb.currentIndex()]
        nllb_model    = NLLB_MODELS[nllb_key]

        self._btn_download.setEnabled(False)
        self._btn_download.setText("Pobieranie…")
        self._log("─" * 50)
        self._log(
            f"Pobieranie modeli: Whisper <b>{whisper_model}</b> + NLLB <b>{nllb_key}</b>"
        )
        self._log("Wymagane połączenie z internetem. Łączny rozmiar może wynosić ~2–8 GB.")

        self._dl_worker = ModelDownloadWorker(whisper_model, nllb_model)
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
        nllb_key    = list(NLLB_MODELS.keys())[self._combo_nllb.currentIndex()]
        nllb_model  = NLLB_MODELS[nllb_key]
        out_dir     = self._output_dir or str(Path(self._video_path).parent)
        formats    = []
        if self._chk_srt.isChecked():
            formats.append("srt")
        if self._chk_txt.isChecked():
            formats.append("txt")

        # Ustal wybrane urządzenie: "auto", "cuda:0", "cuda:1", "cpu"
        device = self._selected_device()

        src_display = src_lang_name if src_lang_code else "Auto-detect"
        self._log("─" * 50)
        self._log(f"Start: <b>{Path(self._video_path).name}</b>")
        self._log(
            f"Whisper: {model_name} | "
            f"NLLB: {nllb_key} | "
            f"Źródło: {src_display} | "
            f"Cel: {tgt_lang_name} | "
            f"Urządzenie: {device.upper()} | "
            f"Formaty: {', '.join(f.upper() for f in formats)}"
        )

        self._lock_ui()

        self._worker = TranscriptionWorker(
            video_path    = self._video_path,
            source_lang   = src_lang_code,
            target_lang   = tgt_lang_code,
            whisper_model = model_name,
            nllb_model    = nllb_model,
            device        = device,
            output_dir    = out_dir,
            formats       = formats,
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
        self._combo_nllb.setEnabled(False)
        self._combo_device.setEnabled(False)
        self._progress.setValue(0)

    def _unlock_ui(self) -> None:
        self._btn_start.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self._btn_download.setEnabled(True)
        self._combo_src_lang.setEnabled(True)
        self._combo_tgt_lang.setEnabled(True)
        self._combo_model.setEnabled(True)
        self._combo_nllb.setEnabled(True)
        self._combo_device.setEnabled(True)
