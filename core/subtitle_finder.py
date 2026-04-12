"""
Wyszukiwanie i pobieranie napisów z OpenSubtitles REST API v1.

Dokumentacja API: https://opensubtitles.stoplight.io/docs/opensubtitles-api

Przepływ:
  1. search(filename) → lista SubtitleResult posortowana wg języka i popularności
  2. download_srt(file_id) → (zawartość SRT jako str, nazwa pliku)

Limity darmowego konta:
  - 5 pobrań / dzień (z kluczem API)
  - 20 pobrań / dzień (konto VIP)
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass


API_BASE   = "https://api.opensubtitles.com/api/v1"
USER_AGENT = "VideoTranscriber/1.0"

# Flagi emoji dla najpopularniejszych języków
_LANG_FLAGS: dict[str, str] = {
    "pl": "🇵🇱", "en": "🇬🇧", "de": "🇩🇪", "fr": "🇫🇷",
    "es": "🇪🇸", "it": "🇮🇹", "ru": "🇷🇺", "uk": "🇺🇦",
    "ja": "🇯🇵", "zh": "🇨🇳", "ko": "🇰🇷", "pt": "🇵🇹",
    "nl": "🇳🇱", "cs": "🇨🇿", "hu": "🇭🇺", "ar": "🇸🇦",
    "sv": "🇸🇪", "tr": "🇹🇷", "ro": "🇷🇴", "fi": "🇫🇮",
    "da": "🇩🇰", "no": "🇳🇴", "sk": "🇸🇰", "bg": "🇧🇬",
    "hr": "🇭🇷", "sr": "🇷🇸", "he": "🇮🇱", "hi": "🇮🇳",
}


@dataclass
class SubtitleResult:
    subtitle_id:    str
    file_id:        int     # ID do pobrania przez POST /download
    file_name:      str     # Nazwa pliku SRT zwrócona przez API
    language:       str     # Kod ISO 639-1 (np. "pl", "en")
    title:          str     # Tytuł filmu / serialu
    year:           str     # Rok produkcji
    download_count: int     # Liczba pobrań — wskaźnik jakości

    @property
    def flag(self) -> str:
        return _LANG_FLAGS.get(self.language, "🌐")

    @property
    def lang_display(self) -> str:
        """Np. '🇵🇱 PL' lub '🇬🇧 EN'"""
        return f"{self.flag} {self.language.upper()}"


class OpenSubtitlesFinder:
    """Klient REST API OpenSubtitles v1."""

    def __init__(self, api_key: str) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Klucz API OpenSubtitles jest pusty. Wpisz go w sekcji 'Napisy zewnętrzne'.")
        self._api_key = api_key.strip()
        self._headers = {
            "Api-Key":      self._api_key,
            "Content-Type": "application/json",
            "User-Agent":   USER_AGENT,
        }

    # ── Wyszukiwanie ──────────────────────────────────────────────────────────

    def search(
        self,
        filename:  str,
        languages: list[str] | None = None,
    ) -> list[SubtitleResult]:
        """
        Wyszukuje napisy dla pliku wideo po nazwie.

        Args:
            filename:  Nazwa pliku wideo (bez rozszerzenia).
                       Zostanie automatycznie oczyszczona z tagów technicznych.
            languages: Lista kodów ISO 639-1, np. ["pl", "en"].
                       None = szukaj we wszystkich językach.

        Returns:
            Lista wyników posortowana: najpierw PL, potem EN, potem reszta;
            w ramach języka malejąco wg liczby pobrań.
        """
        query = clean_filename(filename)
        if not query:
            return []

        params: dict[str, str] = {
            "query":    query,
            "per_page": "30",
        }
        if languages:
            params["languages"] = ",".join(languages)

        url  = f"{API_BASE}/subtitles?{urllib.parse.urlencode(params)}"
        data = self._get(url)

        results: list[SubtitleResult] = []
        for item in data.get("data", []):
            result = _parse_result(item)
            if result is not None:
                results.append(result)

        # Sortowanie: PL na górze, potem EN, reszta alfabetycznie; wg pobrań
        results.sort(key=lambda r: (
            0 if r.language == "pl" else (1 if r.language == "en" else 2),
            -r.download_count,
        ))
        return results

    # ── Pobieranie ────────────────────────────────────────────────────────────

    def download_srt(self, file_id: int) -> tuple[str, str]:
        """
        Pobiera zawartość pliku SRT.

        API wymaga dwóch kroków:
          1. POST /download → zwraca jednorazowy link do pliku
          2. GET {link}     → treść pliku SRT

        Args:
            file_id: Wartość SubtitleResult.file_id.

        Returns:
            (srt_content, file_name) — zawartość pliku i oryginalna nazwa

        Raises:
            RuntimeError: przy błędzie API lub przekroczeniu limitu pobrań
        """
        # Krok 1: Pobierz jednorazowy link
        payload = json.dumps({"file_id": file_id}).encode("utf-8")
        req = urllib.request.Request(
            url     = f"{API_BASE}/download",
            data    = payload,
            headers = self._headers,
            method  = "POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Błąd API ({e.code}) przy pobieraniu linku.\n"
                f"Możliwe przyczyny: przekroczono dzienny limit pobrań (5/dzień), "
                f"nieprawidłowy klucz API.\n\nOdpowiedź: {body[:300]}"
            ) from e

        link      = meta.get("link")
        file_name = meta.get("file_name", "subtitles.srt")
        remaining = meta.get("remaining")

        if not link:
            raise RuntimeError(
                f"API nie zwróciło linku do pliku SRT. Odpowiedź: {meta}"
            )

        # Krok 2: Pobierz plik SRT
        dl_req = urllib.request.Request(
            url     = link,
            headers = {"User-Agent": USER_AGENT},
            method  = "GET",
        )
        with urllib.request.urlopen(dl_req, timeout=30) as resp:
            raw_bytes = resp.read()

        # Dekoduj z fallbackiem — pliki SRT bywają w różnych kodowaniach
        content = _decode_srt_bytes(raw_bytes)

        return content, file_name, remaining

    # ── Pomocnicze ────────────────────────────────────────────────────────────

    def _get(self, url: str) -> dict:
        req = urllib.request.Request(
            url     = url,
            headers = self._headers,
            method  = "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Błąd API OpenSubtitles ({e.code}): {body[:200]}"
            ) from e


# ── Parsowanie wyniku API ─────────────────────────────────────────────────────

def _parse_result(item: dict) -> SubtitleResult | None:
    """Konwertuje jeden wpis z JSON API na SubtitleResult. None = pominąć."""
    attrs = item.get("attributes", {})
    files = attrs.get("files", [])
    if not files:
        return None

    file_info = files[0]
    feature   = attrs.get("feature_details", {})

    # Tytuł: najpierw z feature_details, potem release name, potem brak
    title = (
        feature.get("title")
        or feature.get("movie_name")
        or attrs.get("release", "")
    )

    return SubtitleResult(
        subtitle_id    = str(item.get("id", "")),
        file_id        = int(file_info.get("file_id", 0)),
        file_name      = str(file_info.get("file_name", "subtitles.srt")),
        language       = str(attrs.get("language", "??")),
        title          = str(title),
        year           = str(feature.get("year", "")),
        download_count = int(attrs.get("download_count", 0)),
    )


# ── Czyszczenie nazwy pliku ───────────────────────────────────────────────────

_TECH_TAGS = re.compile(
    r"\b("
    r"2160p|1080p|720p|480p|4[Kk]|UHD"
    r"|BluRay|BDRip|BRRip|HDRip|HDTV|DVDRip"
    r"|WEB[\-\.]?DL|WEBRip|AMZN|NF|DSNP|HMAX"
    r"|x264|x265|HEVC|H\.?264|H\.?265|AVC|AV1"
    r"|AAC|DTS|AC3|TrueHD|FLAC|MP3"
    r"|HDR|SDR|DoVi|10bit|8bit"
    r"|REMUX|EXTENDED|THEATRICAL|REMASTERED"
    r"|PROPER|REPACK|REAL|READNFO"
    r"|DIRECTORS\.CUT|UNRATED|LIMITED"
    r")\b",
    re.IGNORECASE,
)

def clean_filename(name: str) -> str:
    """
    Czyści nazwę pliku wideo do postaci nadającej się jako zapytanie wyszukiwania.

    Przykłady:
      "The.Matrix.1999.1080p.BluRay.x264-GROUP"       → "The Matrix"
      "Dune.Part.Two.2024.WEBRip.1080p"               → "Dune Part Two"
      "Breaking.Bad.S05E16.1080p.BluRay"              → "Breaking Bad S05E16"
      "Avengers Endgame (2019) [4K] [BluRay] [x265]"  → "Avengers Endgame"
    """
    # Usuń rozszerzenie pliku
    name = re.sub(r"\.[a-zA-Z0-9]{2,5}$", "", name)
    # Usuń zawartość nawiasów kwadratowych — zazwyczaj tagi techniczne
    name = re.sub(r"\[[^\]]*\]", "", name)
    # Usuń grupy release po myślniku PRZED zamienianiem separatorów (np. "-FGT", "-YTS")
    name = re.sub(r"-[A-Z0-9]{2,10}$", "", name)
    # Zamień separatory (kropki, podkreślniki, myślniki) na spacje
    name = re.sub(r"[._\-]+", " ", name)
    # Usuń rok w nawiasach okrągłych lub samodzielny
    name = re.sub(r"\(\s*(19|20)\d{2}\s*\)", "", name)
    name = re.sub(r"\b(19|20)\d{2}\b", "", name)
    # Usuń techniczne tagi
    name = _TECH_TAGS.sub("", name)
    # Usuń puste nawiasy okrągłe po czyszczeniu
    name = re.sub(r"\(\s*\)", "", name)
    # Usuń nadmiarowe spacje i trimuj
    name = re.sub(r"\s{2,}", " ", name).strip()
    return name


# ── Dekodowanie bajtów SRT ────────────────────────────────────────────────────

def _decode_srt_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1250", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")
