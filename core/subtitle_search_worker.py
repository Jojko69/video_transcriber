"""
Wątek wyszukujący napisy w tle — GUI pozostaje responsywny.

Uruchamiany automatycznie po wybraniu pliku wideo w MainWindow.
Oblicza hash pliku wideo (algorytm OpenSubtitles) w wątku roboczym,
a następnie wyszukuje precyzyjnie po hashu + uzupełnia po nazwie pliku.
"""
from PyQt6.QtCore import QThread, pyqtSignal

from core.subtitle_finder import OpenSubtitlesFinder, SubtitleResult, compute_movie_hash


class SubtitleSearchWorker(QThread):
    """
    Wątek Qt przeszukujący OpenSubtitles API.

    Przyjmuje pełną ścieżkę do pliku wideo — oblicza hash w wątku roboczym
    (operacja I/O na dużym pliku może chwilę trwać), żeby nie blokować GUI.

    Sygnały:
        results_signal(list[SubtitleResult]): wyniki wyszukiwania (może być [])
        error_signal(str):                    komunikat błędu
        hash_computed(str):                   hash pliku (do wyświetlenia w logach)
    """

    results_signal = pyqtSignal(list)   # list[SubtitleResult]
    error_signal   = pyqtSignal(str)
    hash_computed  = pyqtSignal(str)    # informacyjny sygnał z obliczonym hashem

    def __init__(
        self,
        video_path: str,
        api_key:    str,
        languages:  list[str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._api_key    = api_key
        self._languages  = languages or ["pl", "en"]

    def run(self) -> None:
        try:
            finder = OpenSubtitlesFinder(api_key=self._api_key)

            # Oblicz hash pliku (czyta 128 KB z dysku — w wątku, nie blokuje GUI)
            movie_hash = compute_movie_hash(self._video_path)
            if movie_hash:
                self.hash_computed.emit(movie_hash)

            from pathlib import Path
            filename = Path(self._video_path).stem

            results = finder.search(
                filename   = filename,
                languages  = self._languages,
                movie_hash = movie_hash,
            )
            self.results_signal.emit(results)

        except Exception as exc:
            self.error_signal.emit(str(exc))
