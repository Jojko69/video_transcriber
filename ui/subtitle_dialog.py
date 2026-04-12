"""
Dialog wyszukiwania i pobierania napisów zewnętrznych.

Wyświetla wyniki z OpenSubtitles API w formie tabeli.
Wyniki z dokładnym dopasowaniem po hashu pliku są oznaczone 🎯 i trafiają na górę.

WAŻNE: Pobieranie SRT odbywa się w osobnym wątku Qt (_DownloadWorker) —
nigdy nie blokujemy głównego wątku UI, co zapobiega zamrożeniu / zamknięciu aplikacji.

Atrybuty publiczne po zamknięciu dialogu:
  translation_path (str | None): Ścieżka do SRT jeśli wybrano "przetłumacz SRT".
  translation_lang (str | None): Kod ISO 639-1 języka pobranego SRT (np. "en").
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTableWidget, QTableWidgetItem,
    QHeaderView, QFrame, QMessageBox,
    QRadioButton, QButtonGroup, QGroupBox,
)

from core.subtitle_finder import OpenSubtitlesFinder, SubtitleResult


# ── Wątek pobierający plik SRT ────────────────────────────────────────────────

class _DownloadWorker(QThread):
    """
    Pobiera plik SRT w osobnym wątku — GUI nie zamarza.

    Sygnały:
        success(str, str, object): (srt_content, file_name, remaining_downloads)
        failed(str):               komunikat błędu
    """
    success = pyqtSignal(str, str, object)  # content, file_name, remaining (int|None)
    failed  = pyqtSignal(str)

    def __init__(self, api_key: str, file_id: int, parent=None) -> None:
        super().__init__(parent)
        self._api_key = api_key
        self._file_id = file_id

    def run(self) -> None:
        try:
            finder = OpenSubtitlesFinder(api_key=self._api_key)
            content, file_name, remaining = finder.download_srt(self._file_id)
            self.success.emit(content, file_name, remaining)
        except Exception as exc:
            self.failed.emit(str(exc))


# ── Główny dialog ─────────────────────────────────────────────────────────────

class SubtitleDialog(QDialog):
    """
    Dialog prezentujący wyniki wyszukiwania napisów na OpenSubtitles.

    Parametry:
        results:    Lista SubtitleResult z wyszukiwania.
        video_stem: Nazwa pliku wideo bez rozszerzenia (do nazewnictwa zapisu).
        output_dir: Folder docelowy dla pobranych plików SRT.
        api_key:    Klucz API OpenSubtitles.
    """

    def __init__(
        self,
        parent,
        results:    list[SubtitleResult],
        video_stem: str,
        output_dir: str,
        api_key:    str,
    ) -> None:
        super().__init__(parent)
        self._results    = results
        self._video_stem = video_stem
        self._output_dir = output_dir
        self._api_key    = api_key
        self._dl_worker: _DownloadWorker | None = None  # trzymamy referencję

        # Publiczny wynik — ustawiany w _handle_en_download
        self.translation_path: str | None = None
        self.translation_lang: str | None = None

        self.setWindowTitle("Napisy zewnętrzne — OpenSubtitles")
        self.setMinimumSize(820, 480)
        self.resize(900, 540)
        self.setModal(True)

        self._lbl_remaining: QLabel | None = None  # licznik pobrań (aktualizowany)

        self._build_ui()

    # ─────────────────────────── budowanie UI ────────────────────────────────

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        lay.setContentsMargins(16, 16, 16, 16)

        # Nagłówek — tytuł + licznik pobrań w jednym wierszu
        hdr_row = QHBoxLayout()

        lbl = QLabel(f"Wyniki wyszukiwania dla: <b>{_shorten(self._video_stem)}</b>")
        lbl.setFont(QFont("Segoe UI", 10))
        hdr_row.addWidget(lbl, stretch=1)

        self._lbl_remaining = QLabel("Limit pobrań: nieznany")
        self._lbl_remaining.setStyleSheet("color: #888; font-size: 9px;")
        self._lbl_remaining.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._lbl_remaining.setToolTip(
            "Darmowe konto OpenSubtitles: 5 pobrań / dzień.\n"
            "Wyszukiwanie jest nieograniczone — tylko pobieranie plików jest limitowane."
        )
        hdr_row.addWidget(self._lbl_remaining)

        lay.addLayout(hdr_row)

        # Informacja o oznaczeniu 🎯
        has_hash = any(r.hash_match for r in self._results)
        has_pl   = any(r.language == "pl" for r in self._results)

        if has_hash:
            lay.addWidget(self._make_info_banner(
                "🎯  Wyniki z 'dopasowanie' to napisy precyzyjnie dopasowane do "
                "Twojego pliku wideo (wg hash). Są najbardziej wiarygodne.",
                color="#1a2a3a", border="#3d6a9d", txt_color="#7db3ff",
            ))
        if has_pl:
            lay.addWidget(self._make_info_banner(
                "✅  Znaleziono napisy polskie — możliwe, że tłumaczenie nie jest "
                "potrzebne. Możesz je pobrać i od razu używać.",
                color="#1a3a1a", border="#3d7a3d", txt_color="#7ddd7d",
            ))

        lay.addWidget(self._make_table(), stretch=1)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        lay.addWidget(sep)

        lay.addLayout(self._make_bottom_buttons())

    def _make_info_banner(self, text: str, color: str, border: str, txt_color: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(
            f"QLabel {{ background-color: {color}; color: {txt_color}; "
            f"border: 1px solid {border}; border-radius: 4px; "
            f"padding: 7px 12px; font-size: 10px; }}"
        )
        return lbl

    def _make_table(self) -> QTableWidget:
        self._table = QTableWidget(len(self._results), 5)
        self._table.setHorizontalHeaderLabels(
            ["Dopasowanie", "Język", "Tytuł", "Pobrań", "Akcja"]
        )
        self._table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.verticalHeader().setVisible(False)
        self._table.setStyleSheet(
            "QTableWidget { background-color: #1a1a1a; alternate-background-color: #222; "
            "border: 1px solid #3a3a3a; }"
            "QHeaderView::section { background-color: #2a2a2a; padding: 4px 8px; "
            "border: none; font-weight: bold; }"
        )

        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)

        self._download_buttons: list[QPushButton] = []

        for row, result in enumerate(self._results):
            self._table.setRowHeight(row, 32)

            # Kolumna 0: wskaźnik dopasowania hasha
            match_item = QTableWidgetItem("🎯 hash" if result.hash_match else "—")
            match_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if result.hash_match:
                match_item.setForeground(QColor("#7db3ff"))
                match_item.setToolTip(
                    "Dokładne dopasowanie — ten plik SRT pochodzi z identycznej "
                    "wersji wideo co Twój plik."
                )
            else:
                match_item.setForeground(QColor("#555"))
                match_item.setToolTip("Dopasowanie po nazwie — może pasować do innych wydań")
            self._table.setItem(row, 0, match_item)

            # Kolumna 1: język
            lang_item = QTableWidgetItem(result.lang_display)
            lang_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if result.language == "pl":
                lang_item.setForeground(QColor("#7ddd7d"))
            elif result.language == "en":
                lang_item.setForeground(QColor("#7db3ff"))
            self._table.setItem(row, 1, lang_item)

            # Kolumna 2: tytuł + rok
            title_text = result.title
            if result.year:
                title_text += f" ({result.year})"
            title_item = QTableWidgetItem(title_text)
            title_item.setToolTip(result.file_name)  # pełna nazwa pliku w tooltip
            self._table.setItem(row, 2, title_item)

            # Kolumna 3: liczba pobrań
            dl_item = QTableWidgetItem(f"{result.download_count:,}".replace(",", "\u202f"))
            dl_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            dl_item.setForeground(QColor("#aaaaaa"))
            self._table.setItem(row, 3, dl_item)

            # Kolumna 4: przycisk pobierania
            btn = QPushButton("↓ Pobierz")
            btn.setFixedSize(90, 26)
            btn.setProperty("row", row)
            btn.clicked.connect(self._on_download_clicked)
            self._table.setCellWidget(row, 4, btn)
            self._download_buttons.append(btn)

        return self._table

    def _make_bottom_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()

        info = QLabel(
            "Możesz pobrać napisy lub pominąć ten krok i kontynuować transkrypcją Whisper."
        )
        info.setStyleSheet("color: #888; font-size: 9px;")
        row.addWidget(info, stretch=1)

        btn_skip = QPushButton("Pomiń — kontynuuj bez napisów")
        btn_skip.setFixedWidth(230)
        btn_skip.clicked.connect(self.reject)
        row.addWidget(btn_skip)

        return row

    # ─────────────────────────── obsługa pobierania ──────────────────────────

    def _on_download_clicked(self) -> None:
        """Uruchamia pobieranie w osobnym wątku — GUI nie zamarza."""
        btn: QPushButton = self.sender()
        row = btn.property("row")
        result = self._results[row]

        # Zablokuj wszystkie przyciski na czas pobierania
        self._set_buttons_enabled(False)
        btn.setText("Pobieranie…")

        # Uruchom pobieranie w tle
        self._dl_worker = _DownloadWorker(
            api_key = self._api_key,
            file_id = result.file_id,
            parent  = self,
        )
        # Przekazujemy dane wynikowego wiersza przez lambdy
        self._dl_worker.success.connect(
            lambda content, fname, rem, r=result, b=btn:
                self._on_download_success(content, fname, rem, r, b)
        )
        self._dl_worker.failed.connect(
            lambda msg, b=btn: self._on_download_failed(msg, b)
        )
        self._dl_worker.start()

    def _on_download_success(
        self,
        content:   str,
        file_name: str,
        remaining: object,
        result:    SubtitleResult,
        btn:       QPushButton,
    ) -> None:
        """Wywoływane z wątku UI gdy pobieranie się powiedzie."""
        save_path = self._save_srt(content, result.language)

        btn.setText("✓ Pobrano")
        btn.setEnabled(False)
        btn.setStyleSheet("QPushButton { color: #7ddd7d; }")

        # Zaktualizuj licznik pobrań w nagłówku
        self._update_remaining_label(remaining)

        # Odblokuj pozostałe przyciski (ten pozostaje wyłączony)
        if remaining is not None and int(remaining) <= 0:
            # Limit wyczerpany — zablokuj wszystkie pozostałe przyciski
            self._set_buttons_enabled(False)
        else:
            self._set_buttons_enabled(True)
        btn.setEnabled(False)

        remaining_info = (
            f"Pozostało dziś: {remaining} pobrań" if remaining is not None else ""
        )

        if result.language == "pl":
            self._handle_pl_download(save_path, remaining_info)
        else:
            self._handle_en_download(save_path, result.language, remaining_info)

    def _on_download_failed(self, msg: str, btn: QPushButton) -> None:
        """Wywoływane z wątku UI gdy pobieranie się nie powiedzie."""
        self._set_buttons_enabled(True)
        btn.setText("↓ Pobierz")

        # Wykryj błąd limitu — specjalny tytuł i zablokuj przyciski
        if "limit pobrań" in msg.lower() or "download limit" in msg.lower():
            self._update_remaining_label(0)
            self._set_buttons_enabled(False)
            QMessageBox.warning(self, "Dzienny limit pobrań wyczerpany", msg)
        else:
            QMessageBox.critical(self, "Błąd pobierania", msg)

    def _handle_pl_download(self, save_path: str, remaining_info: str) -> None:
        """Po pobraniu polskich napisów — informuj, nie wymuszaj dalszego pipeline'u."""
        msg = f"Napisy polskie zostały zapisane:\n{save_path}"
        if remaining_info:
            msg += f"\n\n{remaining_info}"
        msg += (
            "\n\nMożesz zamknąć to okno — plik jest gotowy do użycia.\n"
            "Kliknij '▶ Rozpocznij', jeśli chcesz mimo to uruchomić transkrypcję."
        )
        QMessageBox.information(self, "Pobrano napisy polskie", msg)

    def _handle_en_download(self, save_path: str, lang: str, remaining_info: str) -> None:
        """Po pobraniu napisów w innym języku — zapytaj o tryb."""
        dlg = _ModeChoiceDialog(self, save_path, lang, remaining_info)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            if dlg.chosen_mode == "translate_srt":
                self.translation_path = save_path
                self.translation_lang = lang
                self.accept()  # Zamknij cały dialog z wynikiem

    # ─────────────────────────── pomocnicze ──────────────────────────────────

    def _save_srt(self, content: str, lang: str) -> str:
        """Zapisuje pobrany SRT do folderu docelowego i zwraca ścieżkę."""
        out_dir = Path(self._output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self._video_stem}_{lang}_downloaded.srt"
        path.write_text(content, encoding="utf-8-sig")
        return str(path)

    def _update_remaining_label(self, remaining: object) -> None:
        """Odświeża etykietę z liczbą pozostałych pobrań w nagłówku dialogu."""
        if self._lbl_remaining is None:
            return
        try:
            n = int(remaining)
        except (TypeError, ValueError):
            return

        if n <= 0:
            self._lbl_remaining.setText("⚠ Limit dzienny wyczerpany (0/5)")
            self._lbl_remaining.setStyleSheet(
                "color: #ff9966; font-size: 9px; font-weight: bold;"
            )
        elif n == 1:
            self._lbl_remaining.setText(f"⚠ Pozostało pobrań: {n}/5")
            self._lbl_remaining.setStyleSheet("color: #ffcc66; font-size: 9px;")
        else:
            self._lbl_remaining.setText(f"Pozostało pobrań: {n}/5")
            self._lbl_remaining.setStyleSheet("color: #7ddd7d; font-size: 9px;")

    def _set_buttons_enabled(self, enabled: bool) -> None:
        """Włącza/wyłącza wszystkie przyciski pobierania (z wyjątkiem już pobranych)."""
        for btn in self._download_buttons:
            if btn.text() != "✓ Pobrano":
                btn.setEnabled(enabled)

    def closeEvent(self, event) -> None:
        """Zatrzymuje pobieranie jeśli dialog zostanie zamknięty w trakcie."""
        if self._dl_worker and self._dl_worker.isRunning():
            self._dl_worker.terminate()
            self._dl_worker.wait(2000)
        super().closeEvent(event)


def _shorten(text: str, max_len: int = 70) -> str:
    return text if len(text) <= max_len else text[:max_len - 1] + "…"


# ── Dialog wyboru trybu po pobraniu napisów EN ────────────────────────────────

class _ModeChoiceDialog(QDialog):
    """
    Mały dialog pojawiający się po pobraniu napisów w języku innym niż PL.
    Użytkownik decyduje: tłumaczyć pobrany SRT czy transkrybować od nowa.
    """

    def __init__(self, parent, srt_path: str, lang: str, remaining_info: str) -> None:
        super().__init__(parent)
        self.chosen_mode: str | None = None   # "translate_srt" | "transcribe"

        self.setWindowTitle("Co zrobić z pobranymi napisami?")
        self.setFixedWidth(520)
        self.setModal(True)

        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        lay.setContentsMargins(20, 20, 20, 20)

        # Informacja o pobranym pliku
        file_name = Path(srt_path).name
        info_text = f"Pobrano napisy: <b>{file_name}</b>"
        if remaining_info:
            info_text += f"<br><span style='color:#aaa; font-size:9px'>{remaining_info}</span>"
        info = QLabel(info_text)
        info.setWordWrap(True)
        lay.addWidget(info)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        lay.addWidget(sep)

        # Wybór trybu
        grp = QGroupBox("Co chcesz teraz zrobić?")
        grp_lay = QVBoxLayout(grp)
        grp_lay.setSpacing(8)

        self._radio_translate = QRadioButton(
            f"Przetłumacz pobrany SRT ({lang.upper()} → język docelowy)\n"
            f"Szybciej — pomija transkrypcję Whisper"
        )
        self._radio_transcribe = QRadioButton(
            "Wykonaj transkrypcję od nowa przez Whisper\n"
            "Wolniej, ale własna transkrypcja (zignoruj pobrany plik)"
        )
        self._radio_translate.setChecked(True)

        btn_group = QButtonGroup(self)
        btn_group.addButton(self._radio_translate, 0)
        btn_group.addButton(self._radio_transcribe, 1)

        grp_lay.addWidget(self._radio_translate)
        grp_lay.addWidget(self._radio_transcribe)
        lay.addWidget(grp)

        # Przyciski OK / Anuluj
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        btn_cancel = QPushButton("Anuluj")
        btn_cancel.setFixedWidth(80)
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        btn_ok = QPushButton("OK")
        btn_ok.setFixedWidth(80)
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self._on_ok)
        btn_row.addWidget(btn_ok)

        lay.addLayout(btn_row)

    def _on_ok(self) -> None:
        self.chosen_mode = (
            "translate_srt" if self._radio_translate.isChecked() else "transcribe"
        )
        self.accept()
