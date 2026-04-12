"""
Pobieranie modeli AI przed pierwszym użyciem (wymaga internetu — jednorazowo).

Modele są buforowane lokalnie:
  Whisper:      ~/.cache/whisper/
  Transformers: ~/.cache/huggingface/hub/

Po pobraniu aplikacja działa w pełni offline.
"""
import os
from PyQt6.QtCore import QThread, pyqtSignal

DEFAULT_NLLB_MODEL = "facebook/nllb-200-distilled-600M"


def _suppress_hf_warnings() -> None:
    """
    Wycisza komunikat 'unauthenticated requests to HF Hub'.
    To tylko informacja o limicie pobierań — nie wpływa na działanie.
    """
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    # Wyłącz ostrzeżenie o braku tokenu — nie jest potrzebny do publicznych modeli
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from huggingface_hub import constants
        # Wycisz ostrzeżenie o nieuwierzytelnionym dostępie
        import warnings
        warnings.filterwarnings("ignore", message=".*unauthenticated.*")
        warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
    except Exception:
        pass


class ModelDownloadWorker(QThread):
    """
    Wątek pobierający modele w tle.
    Przed każdym pobieraniem sprawdza obecność wymaganych bibliotek
    i wyświetla czytelny komunikat jeśli czegoś brakuje.
    """

    log_signal      = pyqtSignal(str)
    finished_signal = pyqtSignal(bool)

    def __init__(self, whisper_model: str, nllb_model: str = DEFAULT_NLLB_MODEL) -> None:
        super().__init__()
        self._whisper_model = whisper_model
        self._nllb_model    = nllb_model

    def run(self) -> None:
        _suppress_hf_warnings()
        success = True

        # ── Sprawdź zależności ────────────────────────────────────────────────
        missing_libs = self._check_dependencies()
        if missing_libs:
            self.log_signal.emit(
                f'✗ Brakuje bibliotek: <b>{", ".join(missing_libs)}</b><br>'
                f'Zainstaluj: <code>pip install {" ".join(missing_libs)}</code>'
            )
            self.finished_signal.emit(False)
            return

        # Sprawdź wersję torch (wymagana ≥ 2.6 ze względu na CVE-2025-32434)
        torch_ok, torch_msg = self._check_torch_version()
        if not torch_ok:
            self.log_signal.emit(f'⚠ {torch_msg}')
            # Nie przerywamy — safetensors omija ten problem

        self.log_signal.emit("✓ Biblioteki gotowe")

        # ── Pobierz model Whisper ─────────────────────────────────────────────
        self.log_signal.emit(f"Pobieranie modelu Whisper <b>{self._whisper_model}</b>…")
        try:
            import whisper, gc
            model = whisper.load_model(self._whisper_model)
            del model
            gc.collect()
            self.log_signal.emit(f"✓ Whisper <b>{self._whisper_model}</b> pobrany")
        except Exception as exc:
            self.log_signal.emit(f"✗ Błąd pobierania Whisper: {exc}")
            success = False

        # ── Pobierz tokenizer NLLB ────────────────────────────────────────────
        nllb_short = self._nllb_model.split("/")[-1]
        self.log_signal.emit(f"Pobieranie tokenizera NLLB ({nllb_short})…")
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self._nllb_model)
            del tokenizer
            self.log_signal.emit(f"✓ Tokenizer NLLB ({nllb_short}) pobrany")
        except Exception as exc:
            self.log_signal.emit(f"✗ Błąd pobierania tokenizera: {exc}")
            success = False

        # ── Pobierz wagi modelu NLLB (safetensors — omija problem CVE) ────────
        self.log_signal.emit(f"Pobieranie wag modelu NLLB ({nllb_short})…")
        try:
            from transformers import AutoModelForSeq2SeqLM
            import gc

            model = AutoModelForSeq2SeqLM.from_pretrained(
                self._nllb_model,
                low_cpu_mem_usage=True,
                use_safetensors=True,   # ładuje .safetensors zamiast pytorch_model.bin
                                        # — bezpieczne, nie wymaga torch ≥ 2.6
            )
            del model
            gc.collect()
            self.log_signal.emit(f"✓ Wagi modelu NLLB ({nllb_short}) pobrane (safetensors)")
        except Exception as exc:
            # Fallback: bez wymuszenia safetensors (starsze wersje transformers)
            self.log_signal.emit(f"⚠ safetensors niedostępne, próbuję fallback…")
            try:
                from transformers import AutoModelForSeq2SeqLM
                import gc
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    self._nllb_model, low_cpu_mem_usage=True
                )
                del model
                gc.collect()
                self.log_signal.emit(f"✓ Wagi modelu NLLB ({nllb_short}) pobrane")
            except Exception as exc2:
                self.log_signal.emit(f"✗ Błąd pobierania modelu NLLB: {exc2}")
                success = False

        self.finished_signal.emit(success)

    # ── Pomocnicze ────────────────────────────────────────────────────────────

    def _check_dependencies(self) -> list[str]:
        missing = []
        for module, pip_name in [
            ("whisper",       "openai-whisper"),
            ("torch",         "torch"),
            ("transformers",  "transformers"),
            ("sentencepiece", "sentencepiece"),
        ]:
            try:
                __import__(module)
            except ImportError:
                missing.append(pip_name)
        return missing

    def _check_torch_version(self) -> tuple[bool, str]:
        """Sprawdza czy torch ≥ 2.6 (wymagane przez CVE-2025-32434)."""
        try:
            import torch
            parts = torch.__version__.split("+")[0].split(".")
            major, minor = int(parts[0]), int(parts[1])
            if (major, minor) < (2, 6):
                return False, (
                    f"torch {torch.__version__} — zalecana wersja ≥ 2.6. "
                    "Używam safetensors jako obejście."
                )
            return True, f"torch {torch.__version__} OK"
        except Exception:
            return False, "Nie można sprawdzić wersji torch"
