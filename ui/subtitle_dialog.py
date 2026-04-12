"""
Dialog wyszukiwania i pobierania napisów zewnętrznych.

Wyświetla wyniki z OpenSubtitles API w formie tabeli.
Użytkownik może pobrać dowolny zestaw napisów lub pominąć ten krok.

Po pobraniu angielskich napisów dialog pyta o tryb dalszego działania:
  ● Przetłumacz pobrany SRT (pomiń Whispera)
  ● Transkrypcja od nowa przez Whisper

Atrybuty publiczne po zamknięciu:
  translation_path (str | None): Ścieżka do SRT jeśli wybrano tłumaczenie pliku.
  translation_lang (str | None): Kod ISO 639-1 języka pobranego SRT (np. "en").
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QColor
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTableWidget, QTableWidgetItem,
    QHeaderView, QFrame, QApplication, QMessageBox,
    QRadioButton, QButtonGroup, QGroupBox,
)

from core.subtitle_finder import OpenSubtitlesFinder, SubtitleResult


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

        # Publiczny wynik — ustawiany przez _on_download
        self.translation_path: str | None = None
        self.translation_lang: str | None = None

        self.setWindowTitle("Napisy zewnętrzne — OpenSubtitles")
        self.setMinimumSize(780, 480)
        self.resize(860, 520)
        self.setModal(True)

        self._build_ui()

    # ─────────────────────────── budowanie UI ────────────────────────────────

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        lay.setContentsMargins(16, 16, 16, 16)

        # Nagłówek z zapytaniem
        cleaned = _make_query_label(self._video_stem)
        lbl = QLabel(f"Wyniki wyszukiwania dla: <b>{cleaned}</b>")
        lbl.setFont(QFont("Segoe UI", 10))
        lay.addWidget(lbl)

        # Banner — polskie napisy znalezione
        has_pl = any(r.language == "pl" for r in self._results)
        if has_pl:
            lay.addWidget(self._make_pl_banner())

        # Tabela wyników
        lay.addWidget(self._make_table(), stretch=1)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        lay.addWidget(sep)

        # Przyciski dolne
        lay.addLayout(self._make_bottom_buttons())

    def _make_pl_banner(self) -> QLabel:
        banner = QLabel(
            "✅  Znaleziono napisy polskie — możliwe, że tłumaczenie nie jest potrzebne. "
            "Możesz je pobrać i od razu używać."
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "QLabel { background-color: #1a3a1a; color: #7ddd7d; "
            "border: 1px solid #3d7a3d; border-radius: 4px; "
            "padding: 8px 12px; font-size: 10px; }"
        )
        return banner

    def _make_table(self) -> QTableWidget:
        self._table = QTableWidget(len(self._results), 4)
        self._table.setHorizontalHeaderLabels(["Język", "Tytuł", "Pobrań", "Akcja"])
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
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        self._download_buttons: list[QPushButton] = []

        for row, result in enumerate(self._results):
            self._table.setRowHeight(row, 32)

            # Język
            lang_item = QTableWidgetItem(result.lang_display)
            lang_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if result.language == "pl":
                lang_item.setForeground(QColor("#7ddd7d"))
            elif result.language == "en":
                lang_item.setForeground(QColor("#7db3ff"))
            self._table.setItem(row, 0, lang_item)

            # Tytuł (skrócony jeśli długi)
            title_text = result.title
            if result.year:
                title_text += f" ({result.year})"
            title_item = QTableWidgetItem(title_text)
            title_item.setToolTip(result.file_name)
            self._table.setItem(row, 1, title_item)

            # Liczba pobrań
            dl_item = QTableWidgetItem(f"{result.download_count:,}".replace(",", "\u202f"))
            dl_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            dl_item.setForeground(QColor("#aaaaaa"))
            self._table.setItem(row, 2, dl_item)

            # Przycisk pobierania
            btn = QPushButton("↓ Pobierz")
            btn.setFixedSize(90, 26)
            btn.setProperty("row", row)
            btn.clicked.connect(self._on_download_clicked)
            self._table.setCellWidget(row, 3, btn)
            self._download_buttons.append(btn)

        return self._table

    def _make_bottom_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()

        info = QLabel("Możesz pobrać napisy lub pominąć ten krok i kontynuować normalnie.")
        info.setStyleSheet("color: #888; font-size: 9px;")
        row.addWidget(info, stretch=1)

        btn_skip = QPushButton("Pomiń — kontynuuj bez napisów")
        btn_skip.setFixedWidth(220)
        btn_skip.clicked.connect(self.reject)
        row.addWidget(btn_skip)

        return row

    # ─────────────────────────── obsługa zdarzeń ─────────────────────────────

    def _on_download_clicked(self) -> None:
        btn: QPushButton = self.sender()
        row = btn.property("row")
        result = self._results[row]

        # Zablokuj wszystkie przyciski podczas pobierania
        self._set_buttons_enabled(False)
        btn.setText("Pobieranie…")
        QApplication.processEvents()

        try:
            finder = OpenSubtitlesFinder(api_key=self._api_key)
            srt_content, file_name, remaining = finder.download_srt(result.file_id)
        except Exception as exc:
            QMessageBox.critical(self, "Błąd pobierania", str(exc))
            self._set_buttons_enabled(True)
            btn.setText("↓ Pobierz")
            return

        # Zapisz plik SRT do folderu docelowego
        save_path = self._save_srt(srt_content, result.language)
        btn.setText("✓ Pobrano")
        btn.setEnabled(False)
        btn.setStyleSheet("QPushButton { color: #7ddd7d; }")

        # Pokaż info o pozostałych pobraniach
        remaining_info = f" (pozostało dziś: {remaining} pobrań)" if remaining is not None else ""
        self._set_buttons_enabled(True)
        btn.setEnabled(False)  # ten przycisk pozostaje wyłączony

        if result.language == "pl":
            self._handle_pl_download(save_path, remaining_info)
        else:
            self._handle_en_download(save_path, result.language, remaining_info)

    def _handle_pl_download(self, save_path: str, remaining_info: str) -> None:
        """Po pobraniu polskich napisów — informuj, nie wymuszaj żadnego trybu."""
        QMessageBox.information(
            self,
            "Pobrano napisy polskie",
            f"Napisy polskie zostały zapisane:\n{save_path}"
            f"\n\n{remaining_info.strip()}"
            f"\n\nMożesz zamknąć to okno i kliknąć '▶ Rozpocznij' jeśli chcesz"
            f"\nmimo to uruchomić transkrypcję i tłumaczenie.",
        )

    def _handle_en_download(self, save_path: str, lang: str, remaining_info: str) -> None:
        """Po pobraniu angielskich napisów — zapytaj o tryb."""
        dlg = _ModeChoiceDialog(self, save_path, lang, remaining_info)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            if dlg.chosen_mode == "translate_srt":
                self.translation_path = save_path
                self.translation_lang = lang
                self.accept()  # Zamknij dialog z wynikiem

    # ─────────────────────────── pomocnicze ──────────────────────────────────

    def _save_srt(self, content: str, lang: str) -> str:
        """Zapisuje pobrany SRT i zwraca ścieżkę do pliku."""
        out_dir = Path(self._output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self._video_stem}_{lang}_downloaded.srt"
        path.write_text(content, encoding="utf-8-sig")
        return str(path)

    def _set_buttons_enabled(self, enabled: bool) -> None:
        for btn in self._download_buttons:
            if btn.text() != "✓ Pobrano":
                btn.setEnabled(enabled)


def _make_query_label(filename: str) -> str:
    """Skraca bardzo długą nazwę pliku do wyświetlenia w nagłówku."""
    if len(filename) > 70:
        return filename[:67] + "…"
    return filename


# ── Dialog wyboru trybu po pobraniu napisów EN ────────────────────────────────

class _ModeChoiceDialog(QDialog):
    """
    Mały dialog pojawiający się po pobraniu angielskich napisów.
    Użytkownik decyduje: tłumaczyć SRT czy transkrybować od nowa.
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
        info = QLabel(
            f"Pobrano napisy: <b>{file_name}</b>"
            + (f"<br><span style='color:#aaa; font-size:9px'>{remaining_info.strip()}</span>" if remaining_info else "")
        )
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

        self._radio_translate.setChecked(True)  # Domyślnie: tłumacz SRT
        grp_lay.addWidget(self._radio_translate)
        grp_lay.addWidget(self._radio_transcribe)

        btn_group = QButtonGroup(self)
        btn_group.addButton(self._radio_translate, 0)
        btn_group.addButton(self._radio_transcribe, 1)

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
