"""
Ekstrakcja ścieżki audio z pliku wideo za pomocą ffmpeg.

Wynik: tymczasowy plik WAV, mono, 16 000 Hz, PCM s16le.
Ten format jest bezpośrednio wymagany przez Whisper i zapewnia
najlepszą dokładność transkrypcji.
"""
import subprocess
import shutil
import tempfile
from pathlib import Path


def _find_ffmpeg() -> str | None:
    """
    Szuka pliku wykonywalnego ffmpeg w kilku miejscach.

    Kolejność:
      1. Standardowy PATH (shutil.which)
      2. WinGet Links — winget instaluje tutaj skróty, ale PATH może
         nie być jeszcze odświeżony w bieżącej sesji
      3. Typowe katalogi ręcznej instalacji na Windows
    """
    # 1. Standardowy PATH
    found = shutil.which("ffmpeg")
    if found:
        return found

    # 2. Windows — WinGet Links (świeża instalacja, PATH nieodświeżony)
    winget_links = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links"
    candidate = winget_links / "ffmpeg.exe"
    if candidate.exists():
        return str(candidate)

    # 3. Windows — typowe lokalizacje ręcznej instalacji
    for d in [
        Path("C:/ffmpeg/bin"),
        Path("C:/Program Files/ffmpeg/bin"),
        Path("C:/tools/ffmpeg/bin"),
    ]:
        candidate = d / "ffmpeg.exe"
        if candidate.exists():
            return str(candidate)

    # 4. macOS — Homebrew Apple Silicon (/opt/homebrew) i Intel (/usr/local)
    for d in [Path("/opt/homebrew/bin"), Path("/usr/local/bin")]:
        candidate = d / "ffmpeg"
        if candidate.exists():
            return str(candidate)

    # 5. Linux — standardowe lokalizacje
    for d in [Path("/usr/bin"), Path("/usr/local/bin"), Path("/snap/bin")]:
        candidate = d / "ffmpeg"
        if candidate.exists():
            return str(candidate)

    return None


def extract_audio(video_path: str, log_callback=None) -> str:
    """
    Ekstrahuje audio z pliku wideo do tymczasowego pliku WAV.

    Args:
        video_path:    Pełna ścieżka do pliku wideo (.avi, .mkv, .mp4, …).
        log_callback:  Opcjonalna funkcja do logowania komunikatów (str → None).

    Returns:
        Ścieżka do tymczasowego pliku WAV (do ręcznego usunięcia po użyciu).

    Raises:
        RuntimeError:  Gdy ffmpeg nie jest dostępny lub ekstrakcja się nie powiedzie.
        FileNotFoundError: Gdy plik wejściowy nie istnieje.
    """
    # ── Znajdź ffmpeg (PATH + WinGet + inne lokalizacje) ───────��─────────────
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe is None:
        raise RuntimeError(
            "Nie znaleziono ffmpeg.\n"
            "Zainstaluj go jedną z metod:\n"
            "  winget install Gyan.FFmpeg       (Windows — zalecane)\n"
            "  choco install ffmpeg             (Windows — Chocolatey)\n"
            "  sudo apt install ffmpeg          (Linux)\n"
            "  brew install ffmpeg              (macOS)\n"
            "Po instalacji uruchom aplikację ponownie."
        )

    if log_callback:
        log_callback(f"ffmpeg: {ffmpeg_exe}")

    # ── Sprawdź istnienie pliku wejściowego ───────────────────────────────────
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Plik wideo nie istnieje: {video_path}")

    suffix = Path(video_path).suffix.lower()
    if suffix not in {".avi", ".mkv", ".mp4", ".mov", ".wmv", ".flv", ".webm"}:
        if log_callback:
            log_callback(f"Ostrzeżenie: nieznane rozszerzenie '{suffix}' — próbuję mimo to")

    # ── Utwórz tymczasowy plik wyjściowy ─────────────────────────────────────
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, prefix="vt_audio_")
    tmp_path = tmp.name
    tmp.close()

    if log_callback:
        log_callback(f"Ekstrakcja audio → {Path(tmp_path).name}")

    # ── Wywołaj ffmpeg ────────────────────────────────────────────────────────
    # -vn         : pomiń strumień wideo
    # -acodec pcm_s16le : bezstratne PCM 16-bit (wymagane przez Whisper)
    # -ar 16000   : 16 kHz (standard dla modeli mowy)
    # -ac 1       : mono
    # -y          : nadpisz bez pytania
    cmd = [
        ffmpeg_exe,
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-y",
        tmp_path,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=900,  # 15 minut — margines dla ~2-godzinnych plików
        )

        if result.returncode != 0:
            err_detail = result.stderr[-800:] if result.stderr else "(brak szczegółów)"
            Path(tmp_path).unlink(missing_ok=True)
            raise RuntimeError(
                f"ffmpeg zakończył się błędem (kod {result.returncode}):\n{err_detail}"
            )

        size_bytes = Path(tmp_path).stat().st_size
        if size_bytes < 1024:
            Path(tmp_path).unlink(missing_ok=True)
            raise RuntimeError(
                "ffmpeg nie wyekstrahował audio — plik wideo prawdopodobnie "
                "nie zawiera ścieżki dźwiękowej."
            )

        if log_callback:
            size_mb = size_bytes / (1024 * 1024)
            log_callback(f"Audio wyekstrahowane pomyślnie ({size_mb:.1f} MB)")

        return tmp_path

    except subprocess.TimeoutExpired:
        Path(tmp_path).unlink(missing_ok=True)
        raise RuntimeError(
            "Ekstrakcja audio przekroczyła limit 15 minut. "
            "Sprawdź czy plik wideo nie jest uszkodzony."
        )
