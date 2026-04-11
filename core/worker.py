"""
Wątek roboczy — orkiestruje pełny pipeline:

  Krok 1 (  0–10%): Ekstrakcja audio przez ffmpeg
  Krok 2 ( 10–65%): Transkrypcja przez Whisper (z auto-wykryciem języka jeśli trzeba)
  Krok 3 ( 65–95%): Tłumaczenie przez NLLB-200
  Krok 4 ( 95–100%): Zapis SRT / TXT

Przetwarzanie w osobnym wątku Qt (QThread) — GUI pozostaje responsywny.
Anulowanie działa między fragmentami audio i partiami tłumaczenia.
"""
import threading
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from core.audio_extractor import extract_audio
from core.transcriber import transcribe
from core.translator import Translator, whisper_lang_to_nllb
from core.gguf_translator import GGUFTranslator
from core.exporter import export_srt, export_txt

TRANSLATION_BATCH = 24

# Skrócone kody języków do użycia w nazwach plików (NLLB → ISO 639-1)
NLLB_TO_SHORT: dict[str, str] = {
    "eng_Latn": "en",
    "pol_Latn": "pl",
    "deu_Latn": "de",
    "fra_Latn": "fr",
    "spa_Latn": "es",
    "ukr_Cyrl": "uk",
    "rus_Cyrl": "ru",
    "jpn_Jpan": "ja",
    "zho_Hans": "zh",
    "ita_Latn": "it",
    "nld_Latn": "nl",
    "ces_Latn": "cs",
    "hun_Latn": "hu",
    "arb_Arab": "ar",
    "kor_Hang": "ko",
    "swe_Latn": "sv",
    "por_Latn": "pt",
    "tur_Latn": "tr",
    "ron_Latn": "ro",
    "fin_Latn": "fi",
    "dan_Latn": "da",
    "nob_Latn": "no",
    "slk_Latn": "sk",
    "bul_Cyrl": "bg",
    "hrv_Latn": "hr",
    "srp_Cyrl": "sr",
    "heb_Hebr": "he",
    "hin_Deva": "hi",
    "tha_Thai": "th",
    "vie_Latn": "vi",
    "ind_Latn": "id",
}


class TranscriptionWorker(QThread):
    """
    Wątek wykonujący pipeline transkrypcji i tłumaczenia.

    Parametry:
        source_lang:  Kod ISO 639-1 języka w pliku wideo (np. "en")
                      lub None = automatyczne wykrywanie przez Whisper.
        target_lang:  Kod NLLB-200 języka docelowego (np. "pol_Latn").
    """

    progress_signal = pyqtSignal(int)
    status_signal   = pyqtSignal(str)
    log_signal      = pyqtSignal(str)
    finished_signal = pyqtSignal(list)
    error_signal    = pyqtSignal(str)

    def __init__(
        self,
        video_path:         str,
        source_lang:        str | None,   # None = auto-detect
        target_lang:        str,
        whisper_model:      str,
        device:             str,          # "auto" | "cpu" | "cuda:0" | "cuda:1" …
        output_dir:         str,
        formats:            list[str],
        translation_model:  str = "nllb", # "nllb" lub nazwa pliku .gguf
    ) -> None:
        super().__init__()
        self._video_path        = video_path
        self._source_lang       = source_lang
        self._target_lang       = target_lang
        self._whisper_model     = whisper_model
        self._device            = device
        self._output_dir        = output_dir
        self._formats           = formats
        self._translation_model = translation_model
        self._cancel_event      = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    # ─────────────────────────── główna pętla ────────────────────────────────

    def run(self) -> None:
        tmp_audio: str | None  = None
        translator: Translator | None = None

        try:
            # ── KROK 1: Ekstrakcja audio ──────────────────────────────────
            self._emit(5, "Ekstrakcja audio z pliku wideo…")
            tmp_audio = extract_audio(self._video_path, self._log)
            if self._cancelled():
                return
            self._emit(10, "Audio wyekstrahowane — ładowanie modelu Whisper…")

            # ── KROK 2: Transkrypcja ──────────────────────────────────────
            segments, detected_lang = transcribe(
                audio_path        = tmp_audio,
                model_name        = self._whisper_model,
                cancel_event      = self._cancel_event,
                source_lang       = self._source_lang,
                device            = self._device,
                progress_callback = self._on_transcription_progress,
                log_callback      = self._log,
            )
            if self._cancelled():
                return

            self._emit(65, f"Transkrypcja gotowa ({len(segments)} seg.) — ładowanie NLLB-200…")

            # Zachowaj oryginalne segmenty przed tłumaczeniem
            original_segments = [dict(s) for s in segments]

            # ── KROK 3: Tłumaczenie ───────────────────────────────────────
            if self._translation_model == "nllb":
                # NLLB-200 — wymaga kodów NLLB (eng_Latn, pol_Latn …)
                nllb_source = whisper_lang_to_nllb(detected_lang)
                self._log(f"Język źródłowy (NLLB): {nllb_source} → {self._target_lang}")
                translator = Translator(
                    source_lang  = nllb_source,
                    target_lang  = self._target_lang,
                    device       = self._device,
                    log_callback = self._log,
                )
            else:
                # Model GGUF — przyjmuje kody ISO lub NLLB (rozpoznaje oba)
                self._log(
                    f"Model tłumaczenia: {self._translation_model} | "
                    f"{detected_lang} → {self._target_lang}"
                )
                translator = GGUFTranslator(
                    model_filename = self._translation_model,
                    source_lang    = detected_lang,      # ISO 639-1 z Whispera
                    target_lang    = self._target_lang,  # kod NLLB lub ISO
                    device         = self._device,
                    log_callback   = self._log,
                )
            translated_segments = self._translate_with_progress(segments, translator)
            translator.unload()
            translator = None

            if self._cancelled():
                return

            # ── KROK 4: Eksport ───────────────────────────────────────────
            self._emit(95, "Zapis plików wyjściowych…")
            output_files = self._export(
                original_segments, original_lang=detected_lang,
                translated_segments=translated_segments, target_lang=self._target_lang,
            )
            self.finished_signal.emit(output_files)

        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            self._log(f"<pre style='color:#ff9966'>{tb}</pre>")
            self.error_signal.emit(str(exc))

        finally:
            if tmp_audio:
                Path(tmp_audio).unlink(missing_ok=True)
            if translator is not None:
                try:
                    translator.unload()
                except Exception:
                    pass

    # ─────────────────────────── prywatne ────────────────────────────────────

    def _translate_with_progress(
        self, segments: list[dict], translator: Translator
    ) -> list[dict]:
        total = len(segments)
        result: list[dict] = []

        for batch_start in range(0, total, TRANSLATION_BATCH):
            if self._cancelled():
                break
            batch = segments[batch_start : batch_start + TRANSLATION_BATCH]
            translated_texts = translator.translate_batch([s["text"] for s in batch])
            for seg, new_text in zip(batch, translated_texts):
                result.append({"start": seg["start"], "end": seg["end"], "text": new_text})

            done = min(batch_start + TRANSLATION_BATCH, total)
            pct  = 65 + int(done / total * 30)
            self._emit(pct, f"Tłumaczenie… ({done}/{total} segmentów)")

        return result

    def _export(
        self,
        original_segments:   list[dict],
        original_lang:       str,          # ISO 639-1, np. "en"
        translated_segments: list[dict],
        target_lang:         str,          # NLLB kod, np. "pol_Latn"
    ) -> list[str]:
        stem     = Path(self._video_path).stem
        out_dir  = Path(self._output_dir)
        tgt_short = NLLB_TO_SHORT.get(target_lang, target_lang.split("_")[0])
        files: list[str] = []

        for fmt, export_fn in [("srt", export_srt), ("txt", export_txt)]:
            if fmt not in self._formats:
                continue

            # Plik oryginalny z sufiksem języka źródłowego
            p_orig = str(out_dir / f"{stem}_{original_lang}.{fmt}")
            export_fn(original_segments, p_orig)
            self._log(f"Zapisano oryginał: {p_orig}")
            files.append(p_orig)

            # Plik przetłumaczony z sufiksem języka docelowego
            p_tran = str(out_dir / f"{stem}_{tgt_short}.{fmt}")
            export_fn(translated_segments, p_tran)
            self._log(f"Zapisano tłumaczenie: {p_tran}")
            files.append(p_tran)

        return files

    def _on_transcription_progress(self, current: int, total: int) -> None:
        pct = 10 + int(current / total * 55)
        self._emit(pct, f"Transkrypcja… (fragment {current}/{total})")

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
