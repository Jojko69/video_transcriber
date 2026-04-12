"""
Silnik tłumaczenia OPUS-MT (Helsinki-NLP).

Specjalistyczne modele seq2seq dla konkretnych par językowych (~300 MB każdy).
Dla typowych par jak EN→PL daje lepsze wyniki niż NLLB-200-600M.

Modele HuggingFace: Helsinki-NLP/opus-mt-{src}-{tgt}
Fallback:           Helsinki-NLP/opus-mt-tc-big-{src}-{tgt}
"""
from __future__ import annotations

import gc
from typing import Callable

from core.translation_engine import nllb_to_iso

MAX_TOKENS = 512
BATCH_SIZE = 16


class OpusEngine:
    """Silnik OPUS-MT działający w pełni offline."""

    name = "OPUS-MT (offline)"
    requires_api_key = False

    def __init__(
        self,
        source_lang: str,   # kod NLLB, np. "eng_Latn"
        target_lang: str,   # kod NLLB, np. "pol_Latn"
        device: str,
        log_callback: Callable[[str], None],
    ) -> None:
        self._source_iso = nllb_to_iso(source_lang)
        self._target_iso = nllb_to_iso(target_lang)
        self._device     = device
        self._log        = log_callback
        self._model      = None
        self._tokenizer  = None
        self._actual_dev = "cpu"
        self._model_name: str | None = None

    # ─────────────────────────── ładowanie ───────────────────────────────────

    def _candidate_names(self) -> list[str]:
        """Zwraca listę nazw modeli do wypróbowania (od preferowanej)."""
        src, tgt = self._source_iso, self._target_iso
        return [
            f"Helsinki-NLP/opus-mt-{src}-{tgt}",
            f"Helsinki-NLP/opus-mt-tc-big-{src}-{tgt}",
        ]

    def _load(self) -> None:
        """Ładuje model i tokenizer przy pierwszym wywołaniu translate_batch."""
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

        # Próbuj każdy wariant po kolei — najpierw lokalny cache, potem sieć
        last_error: Exception | None = None
        for model_name in candidates:
            try:
                self._tokenizer = MarianTokenizer.from_pretrained(model_name)
                self._model_name = model_name
                break
            except OSError as e:
                last_error = e
                continue
        else:
            raise RuntimeError(
                f"Nie znaleziono modelu OPUS-MT dla pary "
                f"{self._source_iso}→{self._target_iso}.\n"
                f"Sprawdzone: {', '.join(candidates)}\n"
                "Użyj NLLB-200 (obsługuje 200+ języków) lub Ollamy.\n"
                f"Szczegóły: {last_error}"
            )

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
            self._log(f"OPUS-MT gotowy na CPU")

    # ─────────────────────────── tłumaczenie ─────────────────────────────────

    def translate_batch(self, texts: list[str]) -> list[str]:
        """Tłumaczy listę tekstów partiami po BATCH_SIZE elementów."""
        if self._model is None:
            self._load()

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
        return True  # OPUS-MT zawsze dostępny (modele pobierane przy pierwszym użyciu)

    def unload(self) -> None:
        """Zwalnia model z VRAM/RAM."""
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
