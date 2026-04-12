"""
Tłumaczenie tekstu za pomocą modelu Meta NLLB-200 (No Language Left Behind).

Model: facebook/nllb-200-distilled-600M (~1.2 GB na dysku, ~2 GB VRAM)

Obsługuje dowolną parę języków spośród 200+ dostępnych w modelu.
Język źródłowy jest wykrywany automatycznie przez Whisper i przekazywany
do tego modułu jako kod NLLB (np. "eng_Latn", "pol_Latn").
"""
import gc
from typing import Callable

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
MAX_TOKENS    = 512
BATCH_SIZE    = 16

# Mapowanie kodów ISO 639-1 (Whisper) → kody NLLB-200
# Używane gdy Whisper auto-wykryje język i trzeba dopasować go do NLLB
WHISPER_TO_NLLB: dict[str, str] = {
    "en": "eng_Latn",
    "pl": "pol_Latn",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "uk": "ukr_Cyrl",
    "ru": "rus_Cyrl",
    "ja": "jpn_Jpan",
    "zh": "zho_Hans",
    "it": "ita_Latn",
    "nl": "nld_Latn",
    "cs": "ces_Latn",
    "hu": "hun_Latn",
    "ar": "arb_Arab",
    "ko": "kor_Hang",
    "sv": "swe_Latn",
    "pt": "por_Latn",
    "tr": "tur_Latn",
    "ro": "ron_Latn",
    "fi": "fin_Latn",
    "da": "dan_Latn",
    "no": "nob_Latn",
    "sk": "slk_Latn",
    "bg": "bul_Cyrl",
    "hr": "hrv_Latn",
    "sr": "srp_Cyrl",
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "th": "tha_Thai",
    "vi": "vie_Latn",
    "id": "ind_Latn",
}


def whisper_lang_to_nllb(whisper_code: str) -> str:
    """
    Konwertuje kod języka Whisper (ISO 639-1) na kod NLLB-200.
    Jeśli kod nie jest znany, zwraca angielski jako fallback z ostrzeżeniem.
    """
    nllb = WHISPER_TO_NLLB.get(whisper_code)
    if nllb is None:
        # Nieznany język — Whisper może zwrócić kody których nie ma w tabeli
        print(f"Ostrzeżenie: nieznany kod języka Whisper '{whisper_code}', "
              f"używam 'eng_Latn' jako fallback")
        return "eng_Latn"
    return nllb


class Translator:
    """
    Tłumacz tekstu oparty na modelu NLLB-200.

    Args:
        source_lang:  Kod NLLB języka źródłowego (np. "eng_Latn").
        target_lang:  Kod NLLB języka docelowego (np. "pol_Latn").
        log_callback: Opcjonalna funkcja logowania.
    """

    def __init__(
        self,
        source_lang:  str,
        target_lang:  str,
        model_name:   str = DEFAULT_MODEL,
        device:       str = "auto",
        log_callback: Callable[[str], None] | None = None,
        fast_mode: bool = False,
    ) -> None:
        self._source_lang    = source_lang
        self._target_lang    = target_lang
        self._model_name     = model_name
        self._requested_dev  = device
        self._log = log_callback or (lambda msg: None)
        self._fast_mode      = fast_mode   # True = num_beams=1, ~4x szybciej
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._load()

    # ─────────────────────────── ładowanie ───────────────────────────────────

    def _load(self) -> None:
        # Sprawdź dostępność wymaganych bibliotek przed próbą załadowania
        missing = []
        try:
            import transformers  # noqa: F401
        except ImportError:
            missing.append("transformers")
        try:
            import sentencepiece  # noqa: F401
        except ImportError:
            missing.append("sentencepiece")

        if missing:
            raise RuntimeError(
                f"Brak wymaganych bibliotek: {', '.join(missing)}\n"
                f"Zainstaluj: pip install {' '.join(missing)}"
            )

        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(f"Błąd importu: {exc}") from exc

        model_short = self._model_name.split("/")[-1]
        self._log(f"Ładowanie tokenizera NLLB ({model_short})…")
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        except OSError as e:
            raise RuntimeError(
                f"Nie można załadować modelu {model_short} — model nie jest pobrany.\n"
                f"Kliknij 'Pobierz modele' przy aktywnym internecie.\n"
                f"Szczegóły: {e}"
            ) from e

        # Ustaw język źródłowy w tokenizatorze
        self._tokenizer.src_lang = self._source_lang
        self._log(f"Tłumaczenie: {self._source_lang} → {self._target_lang}")

        # ── Ustal urządzenie ──────────────────────────────────────────────
        use_cuda = False
        use_mps  = False
        cuda_device = "cuda"

        cuda_ok = torch.cuda.is_available()
        mps_ok  = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

        if self._requested_dev == "cpu":
            self._log("Ładowanie NLLB-200 na CPU (wybrane ręcznie)…")

        elif self._requested_dev == "mps" or (self._requested_dev == "auto" and mps_ok and not cuda_ok):
            if mps_ok:
                use_mps = True
                self._log("Ładowanie NLLB-200 na Apple Silicon GPU (MPS)…")
            else:
                self._log("MPS niedostępne — ładuję NLLB-200 na CPU…")

        elif cuda_ok and (self._requested_dev in ("auto", "cuda") or self._requested_dev.startswith("cuda")):
            use_cuda = True
            if self._requested_dev.startswith("cuda"):
                cuda_device = self._requested_dev
            props = torch.cuda.get_device_properties(
                int(cuda_device.split(":")[-1]) if ":" in cuda_device else 0
            )
            vram_gb = props.total_memory / (1024 ** 3)
            self._log(f"Ładowanie NLLB-200 na GPU: {props.name} ({vram_gb:.1f} GB, FP16)…")

        else:
            self._log("GPU niedostępne — ładuję NLLB-200 na CPU…")

        # ── Załaduj model ─────────────────────────────────────────────────
        # use_safetensors=True — ładuje .safetensors zamiast pytorch_model.bin,
        # co omija wymóg torch ≥ 2.6 z CVE-2025-32434
        load_kwargs = {"use_safetensors": True, "low_cpu_mem_usage": True}

        if use_cuda:
            try:
                try:
                    # device_map="auto" (wymaga accelerate) — najwygodniejsze
                    self._model = AutoModelForSeq2SeqLM.from_pretrained(
                        self._model_name,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        **load_kwargs,
                    )
                except (ImportError, ValueError):
                    # Fallback: ręczne przeniesienie na GPU
                    self._model = AutoModelForSeq2SeqLM.from_pretrained(
                        self._model_name,
                        torch_dtype=torch.float16,
                        **load_kwargs,
                    ).to(cuda_device)
                self._device = cuda_device
                idx = int(cuda_device.split(":")[-1]) if ":" in cuda_device else 0
                vram_used = torch.cuda.memory_allocated(idx) / (1024 ** 3)
                self._log(f"NLLB gotowy na GPU (VRAM zajęte: {vram_used:.1f} GB)")
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    self._log("⚠ VRAM niewystarczający — przełączam NLLB na CPU…")
                    gc.collect()
                    torch.cuda.empty_cache()
                    self._model = AutoModelForSeq2SeqLM.from_pretrained(
                        self._model_name, **load_kwargs
                    )
                    self._device = "cpu"
                else:
                    raise
        elif use_mps:
            # Apple Silicon — MPS nie obsługuje device_map="auto",
            # ładujemy na CPU a przenosimy na MPS ręcznie
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self._model_name, **load_kwargs
            ).to("mps")
            self._device = "mps"
            self._log(f"NLLB gotowy na Apple Silicon GPU (MPS)")

        else:
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self._model_name, **load_kwargs
            )
            self._device = "cpu"

        self._log(f"Model NLLB gotowy ({self._device.upper()})")

    # ─────────────────────────── tłumaczenie ─────────────────────────────────

    def translate_batch(self, texts: list[str]) -> list[str]:
        """
        Tłumaczy listę tekstów partiami po BATCH_SIZE elementów.
        Puste fragmenty są zwracane bez zmian.
        """
        import torch

        results = list(texts)  # kopia — domyślnie oryginały (fallback)

        for batch_start in range(0, len(texts), BATCH_SIZE):
            batch_raw = texts[batch_start : batch_start + BATCH_SIZE]

            # Wyfiltruj niepuste (indeks lokalny w partii, tekst)
            to_translate = [
                (i, t) for i, t in enumerate(batch_raw)
                if t and len(t.strip()) >= 2
            ]
            if not to_translate:
                continue

            local_indices, raw_texts = zip(*to_translate)

            try:
                translated = self._run_model(list(raw_texts))
                for li, tr in zip(local_indices, translated):
                    results[batch_start + li] = tr

            except Exception as exc:
                # Fallback partii: tłumacz tekst po tekście
                self._log(f"⚠ Błąd partii tłumaczenia ({exc}), próbuję pojedynczo…")
                for li, raw in zip(local_indices, raw_texts):
                    try:
                        single = self._run_model([raw])
                        results[batch_start + li] = single[0]
                    except Exception as single_exc:
                        self._log(f"⚠ Nie udało się przetłumaczyć fragmentu: {single_exc}\n"
                                  f"   Tekst źródłowy: {raw[:80]!r}")
                        # zostaw oryginał

        return results

    def _run_model(self, texts: list[str]) -> list[str]:
        """Niskopoziomowe wywołanie modelu dla niepustej listy tekstów."""
        import torch

        # Upewnij się, że tokenizer używa właściwego języka źródłowego
        self._tokenizer.src_lang = self._source_lang

        inputs = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
        )

        if self._device not in ("cpu",):
            # Przenieś tensory na właściwe urządzenie (cuda / mps)
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

        target_id = self._get_target_token_id()

        num_beams = 1 if self._fast_mode else 4
        with torch.no_grad():
            output_tokens = self._model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_length=MAX_TOKENS,
                num_beams=num_beams,
                early_stopping=(num_beams > 1),
            )

        return self._tokenizer.batch_decode(output_tokens, skip_special_tokens=True)

    def _get_target_token_id(self) -> int:
        """Pobiera ID tokenu BOS dla języka docelowego (kompatybilne z obiema wersjami API)."""
        # transformers >= 4.30
        if hasattr(self._tokenizer, "lang_code_to_id"):
            if self._target_lang in self._tokenizer.lang_code_to_id:
                return self._tokenizer.lang_code_to_id[self._target_lang]

        # Fallback — działa zawsze
        token_id = self._tokenizer.convert_tokens_to_ids(self._target_lang)
        if token_id == self._tokenizer.unk_token_id:
            raise ValueError(
                f"Nieznany kod języka NLLB: '{self._target_lang}'.\n"
                "Sprawdź listę: https://github.com/facebookresearch/flores"
            )
        return token_id

    # ─────────────────────────── zwalnianie ──────────────────────────────────

    def unload(self) -> None:
        """Zwalnia model z VRAM/RAM po zakończeniu tłumaczenia."""
        try:
            import torch
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass
