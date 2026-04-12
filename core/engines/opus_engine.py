"""
Silnik tłumaczenia OPUS-MT (Helsinki-NLP).

Specjalistyczne modele seq2seq dla konkretnych par językowych (~300–600 MB).
Dla par jak EN→PL używa wielojęzycznego modelu en-sla z prefixem języka.

Modele bezpośrednie (brak prefixu): en-de, en-fr, en-es, en-it, en-nl, en-pt, ...
Modele grupowe (prefix >>lang<<):   en-sla (słowiańskie), en-gem (germańskie), ...

Jeśli żaden model OPUS nie jest dostępny, silnik automatycznie
przełącza się na NLLB-200-600M bez przerywania pracy.
"""
from __future__ import annotations

import gc
from typing import Callable

from core.translation_engine import nllb_to_iso

MAX_TOKENS = 512
BATCH_SIZE = 16

# ── Mapa modeli grupowych ─────────────────────────────────────────────────────
# Format: (src_iso, tgt_iso) → (model_id, target_prefix | None)
#   target_prefix = None  → model bezpośredni (jeden język docelowy, bez tagu)
#   target_prefix = ">>X<<" → model wielojęzyczny, prefix doklejany do tekstu

OPUS_PAIR_MAP: dict[tuple[str, str], tuple[str, str | None]] = {
    # ── Angielski → języki słowiańskie (model en-sla, prefix >>lang<<) ─────
    ("en", "pl"): ("Helsinki-NLP/opus-mt-en-sla", ">>pol<<"),
    ("en", "ru"): ("Helsinki-NLP/opus-mt-en-sla", ">>rus<<"),
    ("en", "uk"): ("Helsinki-NLP/opus-mt-en-sla", ">>ukr<<"),
    ("en", "cs"): ("Helsinki-NLP/opus-mt-en-sla", ">>ces<<"),
    ("en", "sk"): ("Helsinki-NLP/opus-mt-en-sla", ">>slk<<"),
    ("en", "bg"): ("Helsinki-NLP/opus-mt-en-sla", ">>bul<<"),
    ("en", "hr"): ("Helsinki-NLP/opus-mt-en-sla", ">>hrv<<"),
    ("en", "sr"): ("Helsinki-NLP/opus-mt-en-sla", ">>srp_Cyrl<<"),
    ("en", "sl"): ("Helsinki-NLP/opus-mt-en-sla", ">>slv<<"),
    ("en", "mk"): ("Helsinki-NLP/opus-mt-en-sla", ">>mkd<<"),
    ("en", "be"): ("Helsinki-NLP/opus-mt-en-sla", ">>bel<<"),
    # ── Języki słowiańskie → angielski (model sla-en) ────────────────────────
    ("pl", "en"): ("Helsinki-NLP/opus-mt-sla-en", None),
    ("ru", "en"): ("Helsinki-NLP/opus-mt-sla-en", None),
    ("uk", "en"): ("Helsinki-NLP/opus-mt-sla-en", None),
    ("cs", "en"): ("Helsinki-NLP/opus-mt-sla-en", None),
    ("sk", "en"): ("Helsinki-NLP/opus-mt-sla-en", None),
    ("bg", "en"): ("Helsinki-NLP/opus-mt-sla-en", None),
    ("hr", "en"): ("Helsinki-NLP/opus-mt-sla-en", None),
}

# Języki, dla których istnieje bezpośredni model Helsinki-NLP (próbowane automatycznie)
# Format: nie ma tu prefixu — to pary z bezpośrednim modelem opus-mt-{src}-{tgt}
OPUS_DIRECT_PAIRS: set[tuple[str, str]] = {
    ("en", "de"), ("de", "en"),
    ("en", "fr"), ("fr", "en"),
    ("en", "es"), ("es", "en"),
    ("en", "it"), ("it", "en"),
    ("en", "nl"), ("nl", "en"),
    ("en", "pt"), ("pt", "en"),
    ("en", "sv"), ("sv", "en"),
    ("en", "fi"), ("fi", "en"),
    ("en", "da"), ("da", "en"),
    ("en", "no"), ("no", "en"),
    ("en", "tr"), ("tr", "en"),
    ("en", "ar"), ("ar", "en"),
    ("en", "zh"), ("zh", "en"),
    ("en", "ja"), ("ja", "en"),
    ("en", "ko"), ("ko", "en"),
    ("en", "hu"), ("hu", "en"),
    ("en", "ro"), ("ro", "en"),
    ("en", "id"), ("id", "en"),
    ("en", "he"), ("he", "en"),
    ("en", "hi"), ("hi", "en"),
    ("en", "vi"), ("vi", "en"),
    ("en", "th"), ("th", "en"),
}


class OpusEngine:
    """
    Silnik OPUS-MT działający w pełni offline.

    Gdy model nie jest dostępny lokalnie, pobiera go automatycznie z HuggingFace
    przy pierwszym użyciu (~300–600 MB). Jeśli pobieranie nie jest możliwe
    (brak sieci, brak modelu dla pary), przełącza się na NLLB-200-600M.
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
        self._source_iso  = nllb_to_iso(source_lang)
        self._target_iso  = nllb_to_iso(target_lang)
        # Oryginalne kody NLLB — potrzebne do inicjalizacji fallbacku NLLB-200
        self._source_nllb = source_lang
        self._target_nllb = target_lang
        self._device      = device
        self._log         = log_callback
        self._model       = None
        self._tokenizer   = None
        self._actual_dev  = "cpu"
        self._model_name: str | None = None
        self._target_prefix: str | None = None  # np. ">>pol<<" dla en-sla
        # Fallback do NLLB gdy żaden model OPUS nie jest dostępny
        self._fallback    = None

    # ─────────────────────────── dobór modelu ────────────────────────────────

    def _resolve_candidates(self) -> list[tuple[str, str | None]]:
        """
        Zwraca listę kandydatów: [(model_id, prefix), ...].
        Najpierw mapa par, potem auto-discovery bezpośrednich modeli.
        """
        src, tgt = self._source_iso, self._target_iso
        candidates: list[tuple[str, str | None]] = []

        # 1. Znany model z mapy (może być grupowy z prefixem)
        if (src, tgt) in OPUS_PAIR_MAP:
            candidates.append(OPUS_PAIR_MAP[(src, tgt)])

        # 2. Bezpośredni model (brak prefixu) — próbuj zawsze jako fallback
        direct = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
        if (direct, None) not in candidates:
            candidates.append((direct, None))

        # 3. Wariant tc-big (lepszy jakościowo, większy)
        big = f"Helsinki-NLP/opus-mt-tc-big-{src}-{tgt}"
        if (big, None) not in candidates:
            candidates.append((big, None))

        return candidates

    # ─────────────────────────── ładowanie ───────────────────────────────────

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

        candidates = self._resolve_candidates()
        self._log(
            f"Szukam modelu OPUS-MT dla pary "
            f"{self._source_iso}->{self._target_iso}..."
        )

        # Próbuj każdy kandydat — najpierw lokalny cache, potem sieć
        errors: list[tuple[str, str]] = []
        for model_id, prefix in candidates:
            try:
                self._tokenizer = MarianTokenizer.from_pretrained(model_id)
                self._model_name   = model_id
                self._target_prefix = prefix
                if prefix:
                    self._log(
                        f"Znaleziono model grupowy: {model_id.split('/')[-1]} "
                        f"(prefix: {prefix})"
                    )
                break
            except Exception as e:
                errors.append((model_id, str(e)))
                continue
        else:
            # Żaden model OPUS nie jest dostępny — uruchamiamy fallback do NLLB
            details = "\n".join(
                f"  • {name}:\n    {err}" for name, err in errors
            )
            self._log(
                f"⚠ OPUS-MT niedostępny dla pary "
                f"{self._source_iso}→{self._target_iso}:\n"
                f"{details}\n"
                "  Możliwe przyczyny: brak internetu lub firewall blokuje "
                "huggingface.co\n"
                "  Automatycznie przełączam na NLLB-200-600M…"
            )
            self._init_nllb_fallback()
            return

        # Model znaleziony — ładuj wagi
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

        # use_safetensors=True — pomija torch.load, ładuje bezpośrednio przez safetensors
        load_kwargs: dict = {"low_cpu_mem_usage": True, "use_safetensors": True}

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
            model_name   = "facebook/nllb-200-distilled-600M",
        )

    # ─────────────────────────── tłumaczenie ─────────────────────────────────

    def translate_batch(self, texts: list[str]) -> list[str]:
        """Tłumaczy listę tekstów partiami po BATCH_SIZE elementów."""
        if self._model is None and self._fallback is None:
            self._load()

        # Jeśli OPUS nie był dostępny, deleguj do NLLB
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
                            f"⚠ Nie udało się przetłumaczyć fragmentu: "
                            f"{single_exc}\n"
                            f"   Tekst źródłowy: {raw[:80]!r}"
                        )

        return results

    def _run_model(self, texts: list[str]) -> list[str]:
        """Niskopoziomowe wywołanie modelu dla niepustej listy tekstów."""
        import torch

        # Dla modeli wielojęzycznych doklejamy prefix języka docelowego
        if self._target_prefix:
            texts = [f"{self._target_prefix} {t}" for t in texts]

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
