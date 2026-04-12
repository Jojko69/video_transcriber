"""
Wyszukiwanie i pobieranie napisów z OpenSubtitles REST API v1.

Dokumentacja API: https://opensubtitles.stoplight.io/docs/opensubtitles-api

Strategia wyszukiwania (dwa kroki gdy dostępny hash pliku):
  1. Szukaj po hashu pliku wideo → precyzyjne dopasowanie (0-5 wyników)
  2. Szukaj po oczyszczonej nazwie → szersze wyniki (max 12)
  Wyniki są scalane i deduplikowane — hash-match trafia na górę listy.

Jeśli hash niedostępny (zbyt mały plik, brak dostępu), tylko krok 2.

Limity darmowego konta:
  - wyszukiwanie: nieograniczone
  - pobieranie:   5 plików / dzień (z kluczem API)
"""
from __future__ import annotations

import json
import os
import re
import struct
import urllib.parse
import urllib.request
from dataclasses import dataclass, field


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
    hash_match:     bool = field(default=False)  # True = dokładne dopasowanie po hashu pliku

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
            raise ValueError(
                "Klucz API OpenSubtitles jest pusty. "
                "Wpisz go w sekcji 'Napisy zewnętrzne'."
            )
        self._api_key = api_key.strip()
        self._headers = {
            "Api-Key":      self._api_key,
            "Content-Type": "application/json",
            "User-Agent":   USER_AGENT,
        }

    # ── Wyszukiwanie ──────────────────────────────────────────────────────────

    def search(
        self,
        filename:   str,
        languages:  list[str] | None = None,
        movie_hash: str | None = None,
    ) -> list[SubtitleResult]:
        """
        Wyszukuje napisy dla pliku wideo.

        Gdy podany jest movie_hash, wykonuje najpierw precyzyjne wyszukiwanie
        po hashu, a następnie uzupełnia wynikami wyszukiwania po nazwie.
        Wyniki hash-match trafiają na górę listy.

        Args:
            filename:   Nazwa pliku wideo (bez rozszerzenia) — do czyszczenia.
            languages:  Kody ISO 639-1, np. ["pl", "en"]. None = wszystkie.
            movie_hash: Hash pliku wideo wg algorytmu OpenSubtitles (16 hex).

        Returns:
            Lista wyników: hash_match=True najpierw, potem PL→EN→reszta wg pobrań.
        """
        lang_param = ",".join(languages) if languages else None
        seen_ids: set[str] = set()
        results:  list[SubtitleResult] = []

        # ── Krok 1: szukaj po hashu (gdy dostępny) ───────────────────────
        if movie_hash:
            params: dict[str, str] = {"moviehash": movie_hash}
            if lang_param:
                params["languages"] = lang_param
            for item in self._get_data(params):
                r = _parse_result(item)
                if r and r.subtitle_id not in seen_ids:
                    seen_ids.add(r.subtitle_id)
                    results.append(r)

        # ── Krok 2: szukaj po nazwie (uzupełnienie lub fallback) ─────────
        query = clean_filename(filename)
        if query:
            params2: dict[str, str] = {"query": query, "per_page": "12"}
            if lang_param:
                params2["languages"] = lang_param
            for item in self._get_data(params2):
                r = _parse_result(item)
                if r and r.subtitle_id not in seen_ids:
                    seen_ids.add(r.subtitle_id)
                    results.append(r)

        # ── Sortowanie ───────────────────────────────────────────────────
        # Klucz: hash_match DESC, język (pl=0, en=1, inne=2), pobrania DESC
        results.sort(key=lambda r: (
            0 if r.hash_match else 1,
            0 if r.language == "pl" else (1 if r.language == "en" else 2),
            -r.download_count,
        ))
        return results

    # ── Pobieranie ────────────────────────────────────────────────────────────

    def download_srt(self, file_id: int) -> tuple[str, str, int | None]:
        """
        Pobiera zawartość pliku SRT.

        API wymaga dwóch kroków:
          1. POST /download → zwraca jednorazowy link do pliku
          2. GET {link}     → treść pliku SRT

        Returns:
            (srt_content, file_name, remaining_downloads)

        Raises:
            RuntimeError: przy błędzie API lub przekroczeniu limitu pobrań
        """
        # Krok 1: Pobierz jednorazowy link do pliku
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
            raise _parse_download_error(e.code, body) from e

        link      = meta.get("link")
        file_name = meta.get("file_name", "subtitles.srt")
        remaining = meta.get("remaining")

        if not link:
            raise RuntimeError(
                f"API nie zwróciło linku do pliku SRT. Odpowiedź: {meta}"
            )

        # Krok 2: Pobierz plik SRT spod jednorazowego linka
        dl_req = urllib.request.Request(
            url     = link,
            headers = {"User-Agent": USER_AGENT},
            method  = "GET",
        )
        with urllib.request.urlopen(dl_req, timeout=30) as resp:
            raw_bytes = resp.read()

        content = _decode_srt_bytes(raw_bytes)
        return content, file_name, remaining

    # ── Pomocnicze ────────────────────────────────────────────────────────────

    def _get_data(self, params: dict) -> list[dict]:
        """Wywołuje GET /subtitles z podanymi parametrami. Zwraca listę 'data'."""
        url = f"{API_BASE}/subtitles?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url     = url,
            headers = self._headers,
            method  = "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8")).get("data", [])
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Błąd API OpenSubtitles ({e.code}): {body[:200]}"
            ) from e


# ── Hash pliku wideo (algorytm OpenSubtitles) ─────────────────────────────────

def compute_movie_hash(video_path: str) -> str | None:
    """
    Oblicza hash pliku wideo używany przez OpenSubtitles do precyzyjnego dopasowania.

    Algorytm:
      - zsumuj rozmiar pliku i każdy 8-bajtowy chunk z pierwszych 64 KB i ostatnich 64 KB
      - wynik modulo 2^64
      - zwróć jako 16-znakowy hex string

    Returns:
        Hash jako string hex (np. "18379ac9af039390") lub None jeśli plik zbyt mały
        lub wystąpił błąd odczytu.
    """
    CHUNK = 65536  # 64 KB

    try:
        file_size = os.path.getsize(video_path)
        if file_size < CHUNK * 2:
            return None  # Plik zbyt mały, hash byłby bezużyteczny

        hash_val = file_size  # Startujemy od rozmiaru pliku

        with open(video_path, "rb") as f:
            # Pierwsze 64 KB
            data = f.read(CHUNK)
            for i in range(0, len(data) - 7, 8):
                val = struct.unpack_from("<Q", data, i)[0]
                hash_val = (hash_val + val) & 0xFFFFFFFFFFFFFFFF

            # Ostatnie 64 KB
            f.seek(-CHUNK, 2)  # 2 = os.SEEK_END
            data = f.read(CHUNK)
            for i in range(0, len(data) - 7, 8):
                val = struct.unpack_from("<Q", data, i)[0]
                hash_val = (hash_val + val) & 0xFFFFFFFFFFFFFFFF

        return format(hash_val, "016x")

    except (OSError, struct.error):
        return None


# ── Parsowanie wyniku API ─────────────────────────────────────────────────────

def _parse_result(item: dict) -> SubtitleResult | None:
    """Konwertuje jeden wpis z JSON API na SubtitleResult. None = pominąć."""
    attrs = item.get("attributes", {})
    files = attrs.get("files", [])
    if not files:
        return None

    file_info = files[0]
    feature   = attrs.get("feature_details", {})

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
        hash_match     = bool(attrs.get("moviehash_match", False)),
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
    name = re.sub(r"\.[a-zA-Z0-9]{2,5}$", "", name)           # usuń rozszerzenie
    name = re.sub(r"\[[^\]]*\]", "", name)                      # usuń [zawartość nawiasów]
    name = re.sub(r"-[A-Z0-9]{2,10}$", "", name)                # usuń -GRUPA na końcu
    name = re.sub(r"[._\-]+", " ", name)                        # separatory → spacja
    name = re.sub(r"\(\s*(19|20)\d{2}\s*\)", "", name)          # (rok) → usuń
    name = re.sub(r"\b(19|20)\d{2}\b", "", name)                # rok bez nawiasów → usuń
    name = _TECH_TAGS.sub("", name)                             # tagi techniczne → usuń
    name = re.sub(r"\(\s*\)", "", name)                         # puste nawiasy → usuń
    name = re.sub(r"\s{2,}", " ", name).strip()                 # normalizuj spacje
    return name


# ── Parsowanie błędów API ─────────────────────────────────────────────────────

def _parse_download_error(http_code: int, body: str) -> RuntimeError:
    """
    Zamienia surowy błąd HTTP z /download na czytelny komunikat.

    OpenSubtitles zwraca HTTP 406 gdy przekroczony jest dzienny limit pobrań.
    Odpowiedź JSON zawiera pole 'reset_time' z godziną resetu limitu.
    """
    if http_code == 406:
        # Spróbuj wyciągnąć czas resetu z ciała odpowiedzi
        try:
            data = json.loads(body)
            reset_info = _format_reset_time(
                data.get("reset_time") or data.get("reset_time_utc", "")
            )
        except (json.JSONDecodeError, Exception):
            reset_info = ""

        msg = (
            "Przekroczono dzienny limit pobrań OpenSubtitles.\n\n"
            "Konto darmowe pozwala na 5 pobrań dziennie.\n"
            f"{reset_info}"
            "\n\nMożesz:\n"
            "  • Poczekać do resetu limitu i spróbować jutro\n"
            "  • Skorzystać z transkrypcji Whisper zamiast gotowych napisów"
        )
        return RuntimeError(msg)

    if http_code == 401:
        return RuntimeError(
            "Błąd autoryzacji (401) — sprawdź klucz API OpenSubtitles.\n"
            "Klucz wpisz w sekcji 'Napisy zewnętrzne' i kliknij Zapisz."
        )

    return RuntimeError(
        f"Błąd API OpenSubtitles ({http_code}).\n\nOdpowiedź: {body[:300]}"
    )


def _format_reset_time(reset_time_str: str) -> str:
    """
    Formatuje czas resetu limitu do czytelnej postaci w lokalnej strefie czasowej.

    Przykład: "2025-04-13T00:00:00Z" → "Limit odnowi się: 13.04.2025 o 02:00 (czas lokalny)"
    """
    if not reset_time_str:
        return "Limit odnawia się codziennie o północy czasu UTC."

    try:
        from datetime import datetime, timezone
        # Obsłuż format ISO 8601 z 'Z' na końcu
        dt_str = reset_time_str.replace("Z", "+00:00")
        dt_utc = datetime.fromisoformat(dt_str)
        # Konwertuj do czasu lokalnego
        dt_local = dt_utc.astimezone()
        return f"Limit odnowi się: {dt_local.strftime('%d.%m.%Y o %H:%M')} (czas lokalny)"
    except Exception:
        return f"Czas resetu: {reset_time_str}"


# ── Dekodowanie bajtów SRT ────────────────────────────────────────────────────

def _decode_srt_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1250", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")
