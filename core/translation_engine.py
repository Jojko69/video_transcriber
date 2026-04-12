"""
Abstrakcja silnika tłumaczenia — umożliwia wybór między NLLB (offline),
LibreTranslate (online bez klucza) i DeepL (online z darmowym kluczem API).

Centralne mapowanie kodów NLLB-200 → ISO 639-1 / DeepL jest tu,
żeby silniki nie duplikowały logiki konwersji.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

# ── Konfiguracja silnika ──────────────────────────────────────────────────────

@dataclass
class EngineConfig:
    engine_name: str = "ollama"                             # "ollama" | "nllb" | "libretranslate"
    api_key: str = ""                                       # klucz DeepL lub LibreTranslate
    libretranslate_url: str = "https://libretranslate.com" # URL instancji LibreTranslate
    nllb_fast_mode: bool = False                           # NLLB: num_beams=1 zamiast 4
    device: str = "auto"                                   # urządzenie dla NLLB
    ollama_url: str = "http://localhost:11434"             # URL serwera Ollama
    ollama_model: str = "mistral:7b"                       # nazwa modelu Ollama


# ── Centralne mapowanie kodów językowych ─────────────────────────────────────
# Format: nllb_kod → (iso639-1, deepl_kod)
# deepl_kod = None jeśli DeepL nie obsługuje tego języka

LANG_MAP: dict[str, tuple[str, str | None]] = {
    "eng_Latn": ("en", "EN-US"),
    "pol_Latn": ("pl", "PL"),
    "deu_Latn": ("de", "DE"),
    "fra_Latn": ("fr", "FR"),
    "spa_Latn": ("es", "ES"),
    "ita_Latn": ("it", "IT"),
    "por_Latn": ("pt", "PT-PT"),
    "nld_Latn": ("nl", "NL"),
    "rus_Cyrl": ("ru", "RU"),
    "ukr_Cyrl": ("uk", None),      # DeepL nie obsługuje ukraińskiego (stan 2026-04)
    "jpn_Jpan": ("ja", "JA"),
    "zho_Hans": ("zh", "ZH"),
    "kor_Hang": ("ko", "KO"),
    "arb_Arab": ("ar", "AR"),
    "ces_Latn": ("cs", "CS"),
    "hun_Latn": ("hu", "HU"),
    "tur_Latn": ("tr", "TR"),
    "swe_Latn": ("sv", "SV"),
    "ron_Latn": ("ro", "RO"),
    "fin_Latn": ("fi", "FI"),
    "dan_Latn": ("da", "DA"),
    "nob_Latn": ("no", None),      # DeepL nie obsługuje norweskiego bokmål oddzielnie
    "slk_Latn": ("sk", "SK"),
    "bul_Cyrl": ("bg", "BG"),
    "hrv_Latn": ("hr", None),      # DeepL nie obsługuje chorwackiego
    "srp_Cyrl": ("sr", None),      # DeepL nie obsługuje serbskiego
    "heb_Hebr": ("he", None),      # DeepL nie obsługuje hebrajskiego
    "hin_Deva": ("hi", None),      # DeepL nie obsługuje hindi
    "tha_Thai": ("th", None),      # DeepL nie obsługuje tajskiego
    "vie_Latn": ("vi", None),      # DeepL nie obsługuje wietnamskiego
    "ind_Latn": ("id", "ID"),
}


def nllb_to_iso(nllb_code: str) -> str:
    """Konwertuje kod NLLB na ISO 639-1 (np. 'pol_Latn' → 'pl')."""
    entry = LANG_MAP.get(nllb_code)
    return entry[0] if entry else "en"


def nllb_to_deepl(nllb_code: str) -> str | None:
    """Konwertuje kod NLLB na kod DeepL (np. 'pol_Latn' → 'PL'), None jeśli nieobsługiwany."""
    entry = LANG_MAP.get(nllb_code)
    return entry[1] if entry else None


# ── Fabryka silników ──────────────────────────────────────────────────────────

def create_engine(
    config: EngineConfig | None,
    source_lang: str,
    target_lang: str,
    device: str,
    log_callback: Callable[[str], None],
):
    """
    Tworzy odpowiedni silnik na podstawie konfiguracji.
    Jeśli silnik online jest niedostępny, automatycznie wraca do NLLB offline.

    Parametry source_lang/target_lang są kodami NLLB (np. 'eng_Latn').
    """
    from core.engines.nllb_engine import NLLBEngine

    if config is None or config.engine_name == "nllb":
        fast = config.nllb_fast_mode if config else False
        return NLLBEngine(source_lang, target_lang, device, fast, log_callback)

    if config.engine_name == "libretranslate":
        from core.engines.libretranslate import LibreTranslateEngine
        engine = LibreTranslateEngine(
            base_url=config.libretranslate_url,
            api_key=config.api_key,
            source_lang=source_lang,
            target_lang=target_lang,
            log_callback=log_callback,
        )
        if engine.is_available():
            log_callback("LibreTranslate dostępny — używam tłumaczenia online")
            return engine
        log_callback("⚠ LibreTranslate niedostępny (brak sieci lub błąd serwera) — fallback do NLLB offline")
        return NLLBEngine(source_lang, target_lang, device, False, log_callback)

    if config.engine_name == "ollama":
        from core.engines.ollama_engine import OllamaEngine
        engine = OllamaEngine(
            base_url=config.ollama_url,
            model=config.ollama_model,
            source_lang=source_lang,
            target_lang=target_lang,
            log_callback=log_callback,
        )
        if engine.is_available():
            log_callback(f"Ollama dostępna ({config.ollama_url}) — model: {config.ollama_model}")
            return engine
        log_callback(
            f"⚠ Ollama niedostępna pod adresem {config.ollama_url} — "
            "upewnij się że Ollama jest uruchomiona — fallback do NLLB offline"
        )
        return NLLBEngine(source_lang, target_lang, device, False, log_callback)

    # Nieznany silnik — fallback do NLLB
    log_callback(f"⚠ Nieznany silnik '{config.engine_name}' — używam NLLB offline")
    return NLLBEngine(source_lang, target_lang, device, False, log_callback)
