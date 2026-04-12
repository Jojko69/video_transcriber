"""
Wątek wyszukujący napisy w tle — GUI pozostaje responsywny.

Uruchamiany automatycznie po wybraniu pliku wideo w MainWindow.
Emituje wyniki przez sygnał Qt, nie blokuje wątku głównego.
"""
from PyQt6.QtCore import QThread, pyqtSignal

from core.subtitle_finder import OpenSubtitlesFinder, SubtitleResult


class SubtitleSearchWorker(QThread):
    """
    Wątek Qt przeszukujący OpenSubtitles API.

    Sygnały:
        results_signal(list[SubtitleResult]): wyniki wyszukiwania (może być [])
        error_signal(str):                    komunikat błędu (brak sieci, zły klucz…)
    """

    results_signal = pyqtSignal(list)   # list[SubtitleResult]
    error_signal   = pyqtSignal(str)

    def __init__(
        self,
        filename:  str,
        api_key:   str,
        languages: list[str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._filename  = filename
        self._api_key   = api_key
        # Szukamy PL i EN — to najczęstszy przypadek użycia
        self._languages = languages or ["pl", "en"]

    def run(self) -> None:
        try:
            finder  = OpenSubtitlesFinder(api_key=self._api_key)
            results = finder.search(
                filename  = self._filename,
                languages = self._languages,
            )
            self.results_signal.emit(results)
        except Exception as exc:
            self.error_signal.emit(str(exc))
