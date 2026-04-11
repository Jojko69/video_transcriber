"""
Eksport przetłumaczonych segmentów do formatów SRT i TXT.

Format SRT (SubRip Text) — standard kompatybilny z VLC, mpv, MPC-HC, Kodi:
    1
    00:00:01,500 --> 00:00:04,200
    Tekst napisu

    2
    ...

Format TXT z timestampami — czytelny plik tekstowy z oznaczeniami czasu:
    [00:00:01 --> 00:00:04] Tekst napisu
    [00:00:05 --> 00:00:08] Kolejna linia
"""
from pathlib import Path


Segment = dict  # {"start": float, "end": float, "text": str}


# ── Formatowanie timestampów ─────────────────────────────────────────────────

def _to_srt_timestamp(seconds: float) -> str:
    """
    Konwertuje sekundy do formatu SRT: HH:MM:SS,mmm

    Przykład: 3661.537 → "01:01:01,537"
    Przecinek zamiast kropki w milisekundach — wymaganie standardu SRT.
    """
    total_ms  = int(round(seconds * 1000))
    millis    = total_ms % 1000
    total_s   = total_ms // 1000
    secs      = total_s % 60
    total_min = total_s // 60
    mins      = total_min % 60
    hours     = total_min // 60
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _to_txt_timestamp(seconds: float) -> str:
    """
    Konwertuje sekundy do czytelnego formatu: HH:MM:SS

    Przykład: 3661.537 → "01:01:01"
    """
    total_s = int(seconds)
    secs    = total_s % 60
    mins    = (total_s // 60) % 60
    hours   = total_s // 3600
    return f"{hours:02d}:{mins:02d}:{secs:02d}"


# ── Eksport SRT ───────────────────────────────────────────────────────────────

def export_srt(segments: list[Segment], output_path: str) -> None:
    """
    Zapisuje segmenty do pliku .srt.

    Segmenty z pustym tekstem są pomijane — nie tworzą wpisu w pliku SRT,
    numeracja jest ciągła (bez dziur po pominiętych segmentach).

    Args:
        segments:    Lista segmentów [{"start", "end", "text"}, …].
        output_path: Ścieżka zapisu pliku .srt.
    """
    lines = []
    counter = 1  # Numer napisu w pliku SRT (zaczyna od 1, bez przerw)

    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue  # Pomiń segmenty ciszy / pustych transkrypcji

        start_ts = _to_srt_timestamp(seg["start"])
        end_ts   = _to_srt_timestamp(seg["end"])

        lines.append(str(counter))
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(text)
        lines.append("")  # Pusta linia — obowiązkowy separator w SRT

        counter += 1

    # Usuń ostatnią pustą linię (konwencja)
    while lines and lines[-1] == "":
        lines.pop()

    Path(output_path).write_text("\n".join(lines), encoding="utf-8-sig")
    # utf-8-sig = UTF-8 z BOM — zapewnia poprawne wyświetlanie w VLC/Windows


# ── Eksport TXT ───────────────────────────────────────────────────────────────

def export_txt(segments: list[Segment], output_path: str) -> None:
    """
    Zapisuje segmenty do pliku .txt ze znacznikami czasowymi.

    Format każdej linii:
        [HH:MM:SS --> HH:MM:SS] Tekst napisu

    Args:
        segments:    Lista segmentów [{"start", "end", "text"}, …].
        output_path: Ścieżka zapisu pliku .txt.
    """
    lines = []

    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue

        start_ts = _to_txt_timestamp(seg["start"])
        end_ts   = _to_txt_timestamp(seg["end"])
        lines.append(f"[{start_ts} --> {end_ts}] {text}")

    Path(output_path).write_text("\n".join(lines), encoding="utf-8-sig")
