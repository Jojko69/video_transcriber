"""
Parser plików SRT — konwertuje plik .srt na listę segmentów.

Format wejściowy (SubRip Text):
    1
    00:00:01,500 --> 00:00:04,200
    Tekst napisu (może być wieloliniowy)

    2
    ...

Format wyjściowy: [{"start": float, "end": float, "text": str}, ...]
"""
import re
from pathlib import Path


def parse_srt(path: str) -> list[dict]:
    """
    Parsuje plik SRT i zwraca listę segmentów gotową do tłumaczenia.

    Obsługuje:
    - Kodowania UTF-8, UTF-8-BOM, Latin-1
    - Wieloliniowy tekst (scalany do jednej linii)
    - Tagi HTML wbudowane przez kodery (<i>, <b>, <font color="…">)
    - Opcjonalne tagi SDH w nawiasach kwadratowych ([muzyka], [śmiech])

    Raises:
        FileNotFoundError: jeśli plik nie istnieje
        ValueError:        jeśli plik nie zawiera żadnych segmentów SRT
    """
    content = _read_srt_file(path)
    segments = _parse_blocks(content)

    if not segments:
        raise ValueError(f"Nie znaleziono segmentów SRT w pliku: {path}")

    return segments


# ── Odczyt pliku z fallbackiem kodowania ─────────────────────────────────────

def _read_srt_file(path: str) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1250"):
        try:
            return Path(path).read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Nie można odczytać pliku SRT (nieznane kodowanie): {path}")


# ── Parsowanie bloków SRT ─────────────────────────────────────────────────────

# Wzorzec jednego bloku SRT:
#   liczba całkowita (numer napisu)
#   timestamp --> timestamp
#   tekst (jedna lub więcej linii)
_BLOCK_RE = re.compile(
    r"\d+\s*\n"                                          # numer napisu
    r"(\d{2}:\d{2}:\d{2}[,\.]\d{3})"                    # czas startu
    r"\s*-->\s*"
    r"(\d{2}:\d{2}:\d{2}[,\.]\d{3})"                    # czas końca
    r"(?:\s+[^\n]*)?\n"                                  # opcjonalne metadane (SDH, pozycja)
    r"(.*?)(?=\n\s*\n\d+|\n\s*\n?\Z|\Z)",                # tekst napisu
    re.DOTALL,
)

def _parse_blocks(content: str) -> list[dict]:
    segments: list[dict] = []

    for m in _BLOCK_RE.finditer(content):
        start = _ts_to_sec(m.group(1))
        end   = _ts_to_sec(m.group(2))
        text  = _clean_text(m.group(3))

        if text:
            segments.append({"start": start, "end": end, "text": text})

    return segments


# ── Czyszczenie tekstu ────────────────────────────────────────────────────────

_HTML_TAG_RE  = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s{2,}")

def _clean_text(raw: str) -> str:
    """
    Czyści tekst napisu:
    - usuwa tagi HTML (<i>, <b>, <font color="…">)
    - scala wieloliniowy tekst w jedną linię
    - normalizuje nadmiarowe białe znaki
    """
    text = _HTML_TAG_RE.sub("", raw)
    # Zamień znaki nowej linii (wieloliniowe napisy) na spację
    text = " ".join(text.splitlines())
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


# ── Konwersja timestampu ──────────────────────────────────────────────────────

def _ts_to_sec(ts: str) -> float:
    """
    Konwertuje timestamp SRT na sekundy (float).

    Akceptuje zarówno przecinek jak i kropkę jako separator milisekund:
        "01:23:45,678"  →  5025.678
        "01:23:45.678"  →  5025.678
    """
    ts = ts.replace(",", ".")
    parts = ts.split(":")
    h, m, s_ms = int(parts[0]), int(parts[1]), float(parts[2])
    return h * 3600 + m * 60 + s_ms
