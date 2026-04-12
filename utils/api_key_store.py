"""
Persystencja ustawień aplikacji — klucze API i preferencje silnika tłumaczenia.

Plik konfiguracji: %%APPDATA%%/VideoTranscriber/settings.json (Windows)
                   ~/.config/VideoTranscriber/settings.json (Linux/macOS)

Format pliku:
{
  "api_keys": {
    "deepl": "xxxx:fx",
    "libretranslate": ""
  },
  "translation_engine": {
    "engine": "nllb",
    "nllb_fast": false,
    "libretranslate_url": "https://libretranslate.com"
  }
}
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _config_path() -> Path:
    """Zwraca ścieżkę do pliku konfiguracji (tworzy katalog jeśli nie istnieje)."""
    if os.name == "nt":  # Windows
        base = Path(os.environ.get("APPDATA", Path.home()))
    else:
        base = Path.home() / ".config"
    config_dir = base / "VideoTranscriber"
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir / "settings.json"


def load_settings() -> dict:
    """Wczytuje plik ustawień. Zwraca pusty dict jeśli plik nie istnieje."""
    try:
        return json.loads(_config_path().read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_settings(data: dict) -> None:
    """Zapisuje ustawienia do pliku JSON."""
    _config_path().write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_api_key(provider: str) -> str:
    """
    Zwraca klucz API dla danego dostawcy.

    Args:
        provider: "deepl" lub "libretranslate"
    """
    return load_settings().get("api_keys", {}).get(provider, "")


def set_api_key(provider: str, key: str) -> None:
    """Zapisuje klucz API dla danego dostawcy."""
    settings = load_settings()
    settings.setdefault("api_keys", {})[provider] = key
    save_settings(settings)


def get_engine_preference() -> dict:
    """Zwraca słownik z preferencjami silnika tłumaczenia."""
    return load_settings().get("translation_engine", {
        "engine": "nllb",
        "nllb_fast": False,
        "libretranslate_url": "https://libretranslate.com",
    })


def save_engine_preference(prefs: dict) -> None:
    """Zapisuje preferencje silnika tłumaczenia."""
    settings = load_settings()
    settings["translation_engine"] = prefs
    save_settings(settings)
