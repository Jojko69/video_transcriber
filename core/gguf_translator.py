"""
Tłumaczenie tekstu za pomocą lokalnych modeli GGUF (llama-cpp-python).

Obsługuje wszystkie instrukcyjne modele GGUF z katalogu Models/:
  - Gemma 2 / 4 (Google)
  - Meta Llama 3 8B
  - Mistral 7B
  - Phi-3 mini (Microsoft)
  - oraz inne modele w formacie GGUF

Modele działają lokalnie z odciążeniem GPU (CUDA lub Metal MPS).
Tłumaczenie odbywa się przez chat-completion z promptem instrukcyjnym.
"""
from pathlib import Path
from typing import Callable

# Katalog z plikami GGUF (jeden poziom wyżej niż ten plik)
MODELS_DIR = Path(__file__).parent.parent / "Models"

# Mapowanie kodów języka (ISO 639-1 i NLLB) → angielska nazwa do promptu LLM
LANG_NAMES: dict[str, str] = {
    # ISO 639-1
    "en": "English",    "pl": "Polish",     "de": "German",
    "fr": "French",     "es": "Spanish",    "uk": "Ukrainian",
    "ru": "Russian",    "ja": "Japanese",   "zh": "Chinese",
    "it": "Italian",    "nl": "Dutch",      "cs": "Czech",
    "hu": "Hungarian",  "ar": "Arabic",     "ko": "Korean",
    "sv": "Swedish",    "pt": "Portuguese", "tr": "Turkish",
    "ro": "Romanian",   "fi": "Finnish",    "da": "Danish",
    "no": "Norwegian",  "sk": "Slovak",     "bg": "Bulgarian",
    "hr": "Croatian",   "sr": "Serbian",    "he": "Hebrew",
    "hi": "Hindi",      "th": "Thai",       "vi": "Vietnamese",
    "id": "Indonesian",
    # NLLB kody (używane jako target_lang z worker.py)
    "eng_Latn": "English",   "pol_Latn": "Polish",    "deu_Latn": "German",
    "fra_Latn": "French",    "spa_Latn": "Spanish",   "ukr_Cyrl": "Ukrainian",
    "rus_Cyrl": "Russian",   "jpn_Jpan": "Japanese",  "zho_Hans": "Chinese",
    "ita_Latn": "Italian",   "nld_Latn": "Dutch",     "ces_Latn": "Czech",
    "hun_Latn": "Hungarian", "arb_Arab": "Arabic",    "kor_Hang": "Korean",
    "swe_Latn": "Swedish",   "por_Latn": "Portuguese","tur_Latn": "Turkish",
    "ron_Latn": "Romanian",  "fin_Latn": "Finnish",   "dan_Latn": "Danish",
    "nob_Latn": "Norwegian", "slk_Latn": "Slovak",    "bul_Cyrl": "Bulgarian",
    "hrv_Latn": "Croatian",  "srp_Cyrl": "Serbian",   "heb_Hebr": "Hebrew",
    "hin_Deva": "Hindi",     "tha_Thai": "Thai",      "vie_Latn": "Vietnamese",
    "ind_Latn": "Indonesian",
}


def list_gguf_models() -> list[str]:
    """Zwraca posortowaną listę nazw plików .gguf z katalogu Models/."""
    if not MODELS_DIR.exists():
        return []
    return sorted(f.name for f in MODELS_DIR.glob("*.gguf"))


class GGUFTranslator:
    """
    Tłumacz oparty na lokalnym modelu GGUF uruchamianym przez llama-cpp-python.

    Args:
        model_filename: Nazwa pliku .gguf (np. "gemma-2-2b-it-Q4_K_M.gguf").
        source_lang:    Kod języka źródłowego (ISO 639-1 lub NLLB).
        target_lang:    Kod języka docelowego (ISO 639-1 lub NLLB).
        device:         "auto" | "cpu" | "cuda:N" | "mps"
        log_callback:   Opcjonalna funkcja logowania.
    """

    def __init__(
        self,
        model_filename: str,
        source_lang: str,
        target_lang: str,
        device: str = "auto",
        log_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._model_path  = MODELS_DIR / model_filename
        self._source_lang = source_lang
        self._target_lang = target_lang
        self._device      = device
        self._log         = log_callback or (lambda msg: None)
        self._llm         = None
        self._src_name    = LANG_NAMES.get(source_lang, source_lang)
        self._tgt_name    = LANG_NAMES.get(target_lang, target_lang)
        self._load()

    # ─────────────────────────── ładowanie ───────────────────────────────────

    def _load(self) -> None:
        try:
            from llama_cpp import Llama  # noqa: F401 — sprawdź dostępność
        except ImportError:
            raise RuntimeError(
                "Brak biblioteki 'llama-cpp-python'.\n"
                "Zainstaluj (CPU): pip install llama-cpp-python\n"
                "Zainstaluj (CUDA): pip install llama-cpp-python "
                "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121\n"
                "Lub uruchom ponownie setup.bat / setup.sh (krok llama-cpp)."
            )

        if not self._model_path.exists():
            raise RuntimeError(
                f"Nie znaleziono modelu: {self._model_path}\n"
                "Sprawdź czy plik .gguf istnieje w katalogu Models/"
            )

        n_gpu_layers = self._resolve_gpu_layers()
        gpu_info = f"{n_gpu_layers} warstw na GPU" if n_gpu_layers != 0 else "CPU"

        self._log(
            f"Ładowanie modelu GGUF: <b>{self._model_path.name}</b> ({gpu_info})…"
        )

        from llama_cpp import Llama
        self._llm = Llama(
            model_path   = str(self._model_path),
            n_gpu_layers = n_gpu_layers,  # -1 = wszystkie warstwy na GPU
            n_ctx        = 2048,          # kontekst — wystarczy dla tłumaczenia
            n_threads    = 4,             # wątki CPU (dla warstw na CPU)
            verbose      = False,
        )
        self._log(f"Model GGUF gotowy: {self._src_name} → {self._tgt_name}")

    def _resolve_gpu_layers(self) -> int:
        """
        Zwraca liczbę warstw do odciążenia na GPU.
        -1 = wszystkie warstwy na GPU (zalecane dla CUDA/MPS).
         0 = tylko CPU.
        """
        if self._device == "cpu":
            return 0

        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            mps_ok  = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

            if self._device == "auto":
                return -1 if (cuda_ok or mps_ok) else 0

            if self._device.startswith("cuda") and cuda_ok:
                return -1

            if self._device == "mps" and mps_ok:
                return -1

        except ImportError:
            pass

        return 0

    # ─────────────────────────── tłumaczenie ─────────────────────────────────

    def translate_batch(self, texts: list[str]) -> list[str]:
        """
        Tłumaczy listę tekstów jeden po jednym.
        Puste fragmenty i błędy zwracane są bez zmian (oryginał jako fallback).
        """
        results = []
        for text in texts:
            if not text or len(text.strip()) < 2:
                results.append(text)
                continue
            try:
                results.append(self._translate_one(text))
            except Exception as exc:
                self._log(
                    f"⚠ Błąd tłumaczenia GGUF: {exc}\n"
                    f"   Fragment: {text[:80]!r}"
                )
                results.append(text)  # fallback: oryginał
        return results

    def _translate_one(self, text: str) -> str:
        """Tłumaczy pojedynczy fragment przez chat-completion modelu GGUF."""
        response = self._llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a professional subtitle translator. "
                        f"Translate the {self._src_name} text to {self._tgt_name}. "
                        f"Output ONLY the translation. "
                        f"Do not add explanations, notes, or quotation marks."
                    ),
                },
                {"role": "user", "content": text},
            ],
            max_tokens = 512,
            temperature = 0.1,   # niska temperatura = bardziej deterministyczne tłumaczenie
            top_p       = 0.95,
        )
        return response["choices"][0]["message"]["content"].strip()

    # ─────────────────────────── zwalnianie ──────────────────────────────────

    def unload(self) -> None:
        """Zwalnia model z pamięci GPU/RAM."""
        try:
            if self._llm is not None:
                del self._llm
                self._llm = None
        except Exception:
            pass
