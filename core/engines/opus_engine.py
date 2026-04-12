"""
Silnik tłumaczenia OPUS-MT (Helsinki-NLP).

Specjalistyczne modele seq2seq dla konkretnych par językowych (~300 MB każdy).
Dla typowych par jak EN→PL daje lepsze wyniki niż NLLB-200-600M.

Modele HuggingFace: Helsinki-NLP/opus-mt-{src}-{tgt}
Fallback OPUS:      Helsinki-NLP/opus-mt-tc-big-{src}-{tgt}
Fallback silnik:    NLLB-200-600M (gdy żaden model OPUS nie jest dostępny)
"""
from __future__ import annotations

import gc
from typing import Callable

from core.translation_engine import nllb_to_iso

MAX_TOKENS = 512
BATCH_SIZE = 16


class OpusEngine:
    """
    Silnik OPUS-MT działający w pełni offline.

    Jeśli żaden model OPUS-MT nie jest dostępny dla danej pary językowej
    (brak pliku lokalnie + brak sieci / model nie istnieje), silnik
    automatycznie przełącza się na NLLB-200-600M bez przerywania pracy.
    """

    name = "OPUS-MT (offline)"
    requires_api_key = False

    def __init__(
        self,
        source_lang: str,   # kod NLLB, np. "eng_Latn"
        target_lang: str,   # kod NLLB, np. "pol_Latn"
        device: str,
        log_callback: Callable[[str], None],
    ) -> None:
        # Kody ISO potrzebne do budowania nazwy modelu OPUS
        self._source_iso   = nllb_to_iso(source_lang)
        self._target_iso   = nllb_to_iso(target_lang)
        # Oryginalne kody NLLB przechowujemy na wypadek fallbacku do NLLB-200
        self._source_nllb  = source_lang
        self._target_nllb  = target_lang
        self._device       = device
        self._log          = log_callback
        self._model        = None
        self._tokenizer    = None
        self._actual_dev   = "cpu"
        self._model_name: str | None = None
        # Fallback do NLLB — ustawiany gdy żaden model OPUS nie jest dostępny
        self._fallback     = None

    # ─────────────────────────── ładowanie ───────────────────────────────────

    def _candidate_names(self) -> list[str]:
        """Zwraca listę nazw modeli OPUS do wypróbowania (od preferowanej)."""
        src, tgt = self._source_iso, self._target_iso
        return [
            f"Helsinki-NLP/opus-mt-{src}-{tgt}",
            f"Helsinki-NLP/opus-mt-tc-big-{src}-{tgt}",
        ]

    def _load(self) -> None:
        """
        Ładuje model OPUS-MT przy pierwszym wywołaniu translate_batch.
        Gdy żaden model nie jest dostępny, inicjuje fallback do NLLB-200.
        """
        try:
            from transformers import MarianMTModel, MarianTokenizer
        except ImportError as e:
            raise RuntimeError(
                f"Brak biblioteki transformers: {e}\n"
                "Zainstaluj: pip install transformers sentencepiece"
            ) from e

        import torch

        candidates = self._candidate_names()
        self._log(
            f"Szukam modelu OPUS-MT dla pary "
            f"{self._source_iso}→{self._target_iso}…"
        )

        # Próbuj każdy wariant po kolei — najpierw lokalny cache, potem sieć.
        # Łapiemy Exception zamiast OSError, bo HuggingFace w różnych wersjach
        # może rzucać EnvironmentError, EntryNotFoundError, RepositoryNotFoundError
        # itp. — wszystkie w ostatecznym rozrachunku są podklasami Exception.
        errors: list[tuple[str, str]] = []
        for model_name in candidates:
            try:
                self._tokenizer = MarianTokenizer.from_pretrained(model_name)
                self._model_name = model_name
                break
            except Exception as e:
                errors.append((model_name, str(e)))
                continue
        else:
            # Żaden model OPUS nie jest dostępny — uruchamiamy fallback do NLLB
            details = "\n".join(
                f"  • {name}:\n    {err}" for name, err in errors
            )
            self._log(
                f"⚠ OPUS-MT niedostępny dla pary {self._source_iso}→{self._target_iso}:\n"
                f"{details}\n"
                "  Możliwe przyczyny: brak internetu, firewall blokuje huggingface.co,\n"
                "  lub para językowa nie ma dedykowanego modelu OPUS-MT.\n"
                "  Automatycznie przełączam na NLLB-200-600M…"
            )
            self._init_nllb_fallback()
            return

        # Model znaleziony — ładuj właściwy model
        short = self._model_name.split("/")[-1]
        self._log(f"Ładowanie {short}…")

        # ── Ustal urządzenie ─────────────────────────────────────────────────
        self._actual_dev = "cpu"
        cuda_ok = torch.cuda.is_available()

        if self._device != "cpu" and cuda_ok and (
            self._device in ("auto", "cuda") or self._device.startswith("cuda")
        ):
            self._actual_dev = (
                self._device if self._device.startswith("cuda") else "cuda"
            )

        # ── Załaduj model ─────────────────────────────────────────────────────
        load_kwargs: dict = {"low_cpu_mem_usage": True}

        if self._actual_dev != "cpu":
            try:
                self._model = MarianMTModel.from_pretrained(
                    self._model_name,
                    torch_dtype=torch.float16,
                    **load_kwargs,
                ).to(self._actual_dev)
                self._log(f"OPUS-MT gotowy na GPU ({self._actual_dev.upper()})")
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    self._log("⚠ Za mało VRAM — ładuję OPUS-MT na CPU…")
                    gc.collect()
                    torch.cuda.empty_cache()
                    self._model = MarianMTModel.from_pretrained(
                        self._model_name, **load_kwargs
                    )
                    self._actual_dev = "cpu"
                    self._log("OPUS-MT gotowy na CPU")
                else:
                    raise
        else:
            self._model = MarianMTModel.from_pretrained(
                self._model_name, **load_kwargs
            )
            self._log("OPUS-MT gotowy na CPU")

    def _init_nllb_fallback(self) -> None:
        """Inicjuje silnik NLLB-200-600M jako fallback."""
        from core.engines.nllb_engine import NLLBEngine
        self._fallback = NLLBEngine(
            source_lang  = self._source_nllb,
            target_lang  = self._target_nllb,
            device       = self._device,
            fast_mode    = False,
            log_callback = self._log,
            # Zawsze 600M w trybie fallback — szybszy start
            model_name   = "facebook/nllb-200-distilled-600M",
        )

    # ─────────────────────────── tłumaczenie ─────────────────────────────────

    def translate_batch(self, texts: list[str]) -> list[str]:
        """Tłumaczy listę tekstów partiami po BATCH_SIZE elementów."""
        # Załaduj przy pierwszym wywołaniu (może ustawić self._fallback)
        if self._model is None and self._fallback is None:
            self._load()

        # Jeśli OPUS nie był dostępny, używaj NLLB
        if self._fallback is not None:
            return self._fallback.translate_batch(texts)

        results = list(texts)

        for batch_start in range(0, len(texts), BATCH_SIZE):
            batch = texts[batch_start : batch_start + BATCH_SIZE]
            to_translate = [
                (i, t) for i, t in enumerate(batch)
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
                self._log(f"⚠ Błąd partii OPUS-MT ({exc}), próbuję pojedynczo…")
                for li, raw in zip(local_indices, raw_texts):
                    try:
                        results[batch_start + li] = self._run_model([raw])[0]
                    except Exception as single_exc:
                        self._log(
                            f"⚠ Nie udało się przetłumaczyć fragmentu: {single_exc}\n"
                            f"   Tekst źródłowy: {raw[:80]!r}"
                        )
                        # zostaw oryginał

        return results

    def _run_model(self, texts: list[str]) -> list[str]:
        """Niskopoziomowe wywołanie modelu dla niepustej listy tekstów."""
        import torch

        inputs = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
        )

        if self._actual_dev != "cpu":
            inputs = {k: v.to(self._actual_dev) for k, v in inputs.items()}

        with torch.no_grad():
            output_tokens = self._model.generate(
                **inputs,
                num_beams=4,
                early_stopping=True,
                max_length=MAX_TOKENS,
            )

        return self._tokenizer.batch_decode(output_tokens, skip_special_tokens=True)

    # ─────────────────────────── zwalnianie ──────────────────────────────────

    def is_available(self) -> bool:
        return True

    def unload(self) -> None:
        """Zwalnia model z VRAM/RAM (i ewentualny fallback NLLB)."""
        try:
            import torch
            del self._model
            del self._tokenizer
            self._model     = None
            self._tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if self._fallback is not None:
            self._fallback.unload()
            self._fallback = None
