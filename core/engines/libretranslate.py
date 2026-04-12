"""
Silnik tłumaczenia LibreTranslate (online, bez obowiązkowego klucza API).

LibreTranslate to projekt open-source. Można używać:
  - Publicznej instancji: https://libretranslate.com (opcjonalny klucz)
  - Prywatnej instancji (self-hosted): https://github.com/LibreTranslate/LibreTranslate

Jakość: porównywalna z NLLB-200 (LibreTranslate używa go pod spodem),
ale serwer online jest szybszy niż inference na CPU.

Ograniczenia publicznej instancji:
  - Może wymagać klucza API (darmowa rejestracja)
  - Limity zapytań (zależne od instancji)
  - ~20 obsługiwanych języków
"""
from __future__ import annotations

from typing import Callable

from core.translation_engine import nllb_to_iso

# Timeout jednego żądania tłumaczenia (sekundy)
REQUEST_TIMEOUT = 20
# Timeout sprawdzania dostępności serwera
AVAILABILITY_TIMEOUT = 5


class LibreTranslateEngine:
    """Silnik tłumaczenia przez REST API LibreTranslate."""

    name = "LibreTranslate (online)"
    requires_api_key = False

    def __init__(
        self,
        base_url: str,
        api_key: str,
        source_lang: str,    # kod NLLB, np. "eng_Latn"
        target_lang: str,    # kod NLLB, np. "pol_Latn"
        log_callback: Callable[[str], None],
    ) -> None:
        self._url = base_url.rstrip("/")
        self._api_key = api_key or ""
        self._src_iso = nllb_to_iso(source_lang)   # "en"
        self._tgt_iso = nllb_to_iso(target_lang)   # "pl"
        self._log = log_callback

    def is_available(self) -> bool:
        """Sprawdza czy serwer LibreTranslate odpowiada."""
        try:
            import requests
            r = requests.get(f"{self._url}/languages", timeout=AVAILABILITY_TIMEOUT)
            return r.status_code == 200
        except Exception:
            return False

    def translate_batch(self, texts: list[str]) -> list[str]:
        """
        Tłumaczy listę tekstów.
        LibreTranslate API nie obsługuje batch — każdy tekst wysyłany osobno.
        Przy błędzie HTTP zwraca oryginalny tekst (bez przerywania całości).
        """
        try:
            import requests
        except ImportError:
            raise RuntimeError(
                "Brak biblioteki 'requests'. Zainstaluj: pip install requests"
            )

        results = list(texts)
        for i, text in enumerate(texts):
            if not text or len(text.strip()) < 2:
                continue
            try:
                payload = {
                    "q": text,
                    "source": self._src_iso,
                    "target": self._tgt_iso,
                    "format": "text",
                }
                if self._api_key:
                    payload["api_key"] = self._api_key

                r = requests.post(
                    f"{self._url}/translate",
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )
                if r.status_code == 200:
                    results[i] = r.json().get("translatedText", text)
                else:
                    self._log(f"⚠ LibreTranslate HTTP {r.status_code}: {r.text[:120]}")
            except Exception as exc:
                self._log(f"⚠ LibreTranslate błąd ({exc}) — zachowuję oryginał")

        return results

    def unload(self) -> None:
        pass  # Brak zasobów do zwolnienia
