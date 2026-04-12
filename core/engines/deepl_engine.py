"""
Silnik tłumaczenia DeepL (online, darmowy klucz API — 500K znaków/miesiąc).

Jak uzyskać darmowy klucz DeepL:
  1. Wejdź na https://www.deepl.com/en/pro/change-plan#developer
  2. Wybierz plan "DeepL API Free"
  3. Zarejestruj się — klucz pojawi się w panelu konta
  4. Klucze darmowe kończą się na ":fx" (np. "abc123-...:fx")

DeepL to jeden z najlepszych translatorów — jakość często przewyższa Google Translate.
Obsługuje ~30 języków. Ukraiński, chorwacki i kilka innych nie są obsługiwane.

Biblioteka: pip install deepl
"""
from __future__ import annotations

from typing import Callable

from core.translation_engine import nllb_to_iso, nllb_to_deepl


class DeepLEngine:
    """Silnik tłumaczenia przez oficjalną bibliotekę DeepL."""

    name = "DeepL (online, klucz API)"
    requires_api_key = True

    def __init__(
        self,
        api_key: str,
        source_lang: str,    # kod NLLB, np. "eng_Latn"
        target_lang: str,    # kod NLLB, np. "pol_Latn"
        log_callback: Callable[[str], None],
    ) -> None:
        self._api_key = api_key
        self._src_iso = nllb_to_iso(source_lang)         # "en"
        self._tgt_deepl = nllb_to_deepl(target_lang)     # "PL" lub None
        self._tgt_name = target_lang
        self._log = log_callback
        self._translator = None   # lazy init

    def _get_translator(self):
        if self._translator is None:
            try:
                import deepl
            except ImportError:
                raise RuntimeError(
                    "Brak biblioteki 'deepl'. Zainstaluj: pip install deepl"
                )
            self._translator = deepl.Translator(self._api_key)
        return self._translator

    def is_available(self) -> bool:
        """Sprawdza czy klucz jest prawidłowy przez wywołanie get_usage()."""
        if not self._api_key:
            return False
        try:
            t = self._get_translator()
            t.get_usage()
            return True
        except Exception:
            return False

    def translate_batch(self, texts: list[str]) -> list[str]:
        """
        Tłumaczy listę tekstów przez DeepL API.
        DeepL obsługuje batch — lista tekstów wysyłana w jednym żądaniu.
        """
        if self._tgt_deepl is None:
            self._log(
                f"⚠ DeepL nie obsługuje języka '{self._tgt_name}' — zachowuję oryginalne teksty"
            )
            return list(texts)

        # Wyfiltruj niepuste teksty zachowując oryginalne pozycje
        indexed = [(i, t) for i, t in enumerate(texts) if t and len(t.strip()) >= 2]
        if not indexed:
            return list(texts)

        results = list(texts)
        try:
            t = self._get_translator()
            raw_texts = [text for _, text in indexed]
            translated = t.translate_text(
                raw_texts,
                source_lang=self._src_iso.upper(),
                target_lang=self._tgt_deepl,
            )
            for (original_idx, _), result in zip(indexed, translated):
                results[original_idx] = result.text
        except Exception as exc:
            self._log(f"⚠ DeepL błąd ({exc}) — zachowuję oryginalne teksty")

        return results

    def unload(self) -> None:
        self._translator = None
