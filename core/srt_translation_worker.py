"""
Wątek tłumaczący istniejący plik SRT — pomija ekstrakcję audio i transkrypcję.

Używany gdy użytkownik pobrał napisy (np. angielski SRT) i chce je przetłumaczyć
zamiast uruchamiać pełny pipeline Whisper → NLLB.

Pipeline:
  Krok 1 (  0–10%): Parsowanie pliku SRT
  Krok 2 ( 10–15%): Inicjalizacja silnika tłumaczenia
  Krok 3 ( 15–90%): Tłumaczenie segmentów (partiami)
  Krok 4 ( 90–100%): Zapis plików wyjściowych
"""
import threading
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from core.srt_parser import parse_srt
from core.translation_engine import EngineConfig, create_engine
from core.exporter import export_srt, export_txt
from core.worker import NLLB_TO_SHORT, TRANSLATION_BATCH


class SrtTranslationWorker(QThread):
    """
    Wątek tłumaczący gotowy plik SRT.

    Parametry:
        srt_path:    Ścieżka do pliku SRT do przetłumaczenia.
        source_lang: Kod ISO 639-1 języka napisów (np. "en").
                     Używany tylko do nazwania pliku wyjściowego.
        target_lang: Kod NLLB-200 języka docelowego (np. "pol_Latn").
    """

    progress_signal = pyqtSignal(int)
    status_signal   = pyqtSignal(str)
    log_signal      = pyqtSignal(str)
    finished_signal = pyqtSignal(list)
    error_signal    = pyqtSignal(str)

    def __init__(
        self,
        srt_path:      str,
        source_lang:   str,            # ISO 639-1, np. "en"
        target_lang:   str,            # NLLB-200, np. "pol_Latn"
        engine_config: EngineConfig | None,
        device:        str,
        output_dir:    str,
        formats:       list[str],
    ) -> None:
        super().__init__()
        self._srt_path     = srt_path
        self._source_lang  = source_lang
        self._target_lang  = target_lang
        self._engine_cfg   = engine_config
        self._device       = device
        self._output_dir   = output_dir
        self._formats      = formats
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    # ─────────────────────────── główna pętla ────────────────────────────────

    def run(self) -> None:
        engine = None
        try:
            # ── KROK 1: Parsowanie SRT ────────────────────────────────────
            self._emit(2, "Parsowanie pliku SRT…")
            segments = parse_srt(self._srt_path)
            self._log(f"Wczytano {len(segments)} segmentów z pliku SRT")

            if self._cancelled():
                return

            # Oryginalny (angielski) tekst zachowujemy do eksportu
            original_segments = [dict(s) for s in segments]

            # ── KROK 2: Inicjalizacja silnika ─────────────────────────────
            engine_name = self._engine_cfg.engine_name if self._engine_cfg else "nllb"
            self._emit(10, f"Inicjalizacja silnika '{engine_name}'…")

            # Mapowanie ISO 639-1 → NLLB (potrzebne tylko dla silnika NLLB)
            from core.translator import whisper_lang_to_nllb
            nllb_source = whisper_lang_to_nllb(self._source_lang)
            self._log(f"Język źródłowy: {self._source_lang} ({nllb_source}) → {self._target_lang}")

            engine = create_engine(
                config      = self._engine_cfg,
                source_lang = nllb_source,
                target_lang = self._target_lang,
                device      = self._device,
                log_callback= self._log,
            )

            # ── KROK 3: Tłumaczenie ───────────────────────────────────────
            translated_segments = self._translate(segments, engine)
            engine.unload()
            engine = None

            if self._cancelled():
                return

            # ── KROK 4: Eksport ───────────────────────────────────────────
            self._emit(90, "Zapis plików wyjściowych…")
            output_files = self._export(original_segments, translated_segments)
            self.finished_signal.emit(output_files)

        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            self._log(f"<pre style='color:#ff9966'>{tb}</pre>")
            self.error_signal.emit(str(exc))

        finally:
            if engine is not None:
                try:
                    engine.unload()
                except Exception:
                    pass

    # ─────────────────────────── prywatne ────────────────────────────────────

    def _translate(self, segments: list[dict], engine) -> list[dict]:
        total  = len(segments)
        result: list[dict] = []

        for batch_start in range(0, total, TRANSLATION_BATCH):
            if self._cancelled():
                break
            batch = segments[batch_start : batch_start + TRANSLATION_BATCH]
            translated_texts = engine.translate_batch([s["text"] for s in batch])
            for seg, new_text in zip(batch, translated_texts):
                result.append({"start": seg["start"], "end": seg["end"], "text": new_text})

            done = min(batch_start + TRANSLATION_BATCH, total)
            pct  = 15 + int(done / total * 75)
            self._emit(pct, f"Tłumaczenie SRT… ({done}/{total} segmentów)")

        return result

    def _export(
        self,
        original_segments:   list[dict],
        translated_segments: list[dict],
    ) -> list[str]:
        # Nazwa bazowa pochodzi od pliku SRT (bez sufiksu "_downloaded")
        stem = Path(self._srt_path).stem
        stem = stem.replace("_downloaded", "")  # usuń sufiks jeśli istnieje

        out_dir   = Path(self._output_dir)
        tgt_short = NLLB_TO_SHORT.get(self._target_lang, self._target_lang.split("_")[0])
        files: list[str] = []

        for fmt, export_fn in [("srt", export_srt), ("txt", export_txt)]:
            if fmt not in self._formats:
                continue

            # Oryginalny (źródłowy) plik
            p_orig = str(out_dir / f"{stem}_{self._source_lang}.{fmt}")
            export_fn(original_segments, p_orig)
            self._log(f"Zapisano oryginał: {p_orig}")
            files.append(p_orig)

            # Przetłumaczony plik
            p_tran = str(out_dir / f"{stem}_{tgt_short}.{fmt}")
            export_fn(translated_segments, p_tran)
            self._log(f"Zapisano tłumaczenie: {p_tran}")
            files.append(p_tran)

        return files

    def _emit(self, pct: int, status: str) -> None:
        self.progress_signal.emit(pct)
        self.status_signal.emit(status)

    def _log(self, msg: str) -> None:
        self.log_signal.emit(msg)

    def _cancelled(self) -> bool:
        if self._cancel_event.is_set():
            self._emit(0, "Anulowano przez użytkownika")
            self._log("⏹ Przetwarzanie anulowane")
            return True
        return False
