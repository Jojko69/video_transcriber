"""
Silnik tłumaczenia NLLB-200 (offline).

Cienki wrapper na klasę Translator z core/translator.py.
Zapewnia ten sam interfejs co silniki online (metody translate_batch / unload).
"""
from __future__ import annotations

from typing import Callable


DEFAULT_NLLB_MODEL = "facebook/nllb-200-distilled-600M"


class NLLBEngine:
    """Silnik NLLB-200 działający w pełni offline."""

    name = "NLLB-200 (offline)"
    requires_api_key = False

    def __init__(
        self,
        source_lang: str,
        target_lang: str,
        device: str,
        fast_mode: bool,
        log_callback: Callable[[str], None],
        model_name: str = DEFAULT_NLLB_MODEL,
    ) -> None:
        self._source_lang = source_lang
        self._target_lang = target_lang
        self._device = device
        self._fast_mode = fast_mode
        self._log = log_callback
        self._model_name = model_name
        # Model ładowany leniwie przy pierwszym wywołaniu translate_batch
        self._translator = None

    def translate_batch(self, texts: list[str]) -> list[str]:
        if self._translator is None:
            from core.translator import Translator
            short = self._model_name.split("/")[-1]
            mode_info = " (tryb szybki)" if self._fast_mode else ""
            self._log(f"Ładowanie {short}{mode_info}…")
            self._translator = Translator(
                source_lang=self._source_lang,
                target_lang=self._target_lang,
                model_name=self._model_name,
                device=self._device,
                log_callback=self._log,
                fast_mode=self._fast_mode,
            )
        return self._translator.translate_batch(texts)

    def is_available(self) -> bool:
        return True  # NLLB jest zawsze dostępny (wymaga pobranych modeli)

    def unload(self) -> None:
        if self._translator is not None:
            self._translator.unload()
            self._translator = None
