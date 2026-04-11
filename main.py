"""
VideoTranscriber — punkt wejścia aplikacji.

Uruchomienie:
    python main.py
"""
import os
import sys
from pathlib import Path
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt

# ── Uzupełnij PATH o znane lokalizacje ffmpeg ────────────────────────────────
# Musi się zdarzyć PRZED importem jakiegokolwiek modułu wywołującego ffmpeg
# (w tym whisper.load_audio). Bez tego Whisper zgłasza [WinError 2] gdy
# ffmpeg jest zainstalowany przez winget ale PATH jeszcze nieodświeżony.
def _patch_path_with_ffmpeg() -> None:
    """
    Uzupełnia PATH o znane lokalizacje ffmpeg na każdej platformie.
    Wymagane gdy ffmpeg jest zainstalowany ale PATH jeszcze nieodświeżony
    (np. świeża instalacja winget/brew bez restartu terminala).
    """
    extra_dirs = [
        # Windows — WinGet
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links",
        Path("C:/ffmpeg/bin"),
        Path("C:/Program Files/ffmpeg/bin"),
        Path("C:/tools/ffmpeg/bin"),
        # macOS — Homebrew (Apple Silicon)
        Path("/opt/homebrew/bin"),
        # macOS — Homebrew (Intel)
        Path("/usr/local/bin"),
        # Linux
        Path("/usr/bin"),
        Path("/usr/local/bin"),
    ]
    additions = [str(d) for d in extra_dirs if d.exists()]
    if additions:
        os.environ["PATH"] = os.pathsep.join(additions) + os.pathsep + os.environ.get("PATH", "")

_patch_path_with_ffmpeg()

try:
    import qdarktheme
    HAS_DARK_THEME = True
except ImportError:
    HAS_DARK_THEME = False

from ui.main_window import MainWindow


def main():
    # Wymagane przed stworzeniem QApplication na ekranach HiDPI
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName("VideoTranscriber")
    app.setOrganizationName("AI Tools")

    if HAS_DARK_THEME:
        # pyqtdarktheme >= 2.x ma setup_theme(), wersja 0.1.x używa load_stylesheet()
        if hasattr(qdarktheme, "setup_theme"):
            qdarktheme.setup_theme("dark")
        else:
            app.setStyleSheet(qdarktheme.load_stylesheet("dark"))
            app.setPalette(qdarktheme.load_palette("dark"))
    else:
        # Fallback: ręczna paleta ciemna
        _apply_fallback_dark_palette(app)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


def _apply_fallback_dark_palette(app: QApplication) -> None:
    """Ustawia ciemną paletę kolorów bez zewnętrznych bibliotek."""
    from PyQt6.QtGui import QPalette, QColor

    palette = QPalette()
    dark   = QColor(30,  30,  30)
    mid    = QColor(45,  45,  45)
    light  = QColor(60,  60,  60)
    text   = QColor(220, 220, 220)
    bright = QColor(255, 255, 255)
    accent = QColor(58,  134, 255)
    disabled = QColor(120, 120, 120)

    palette.setColor(QPalette.ColorRole.Window,          dark)
    palette.setColor(QPalette.ColorRole.WindowText,      text)
    palette.setColor(QPalette.ColorRole.Base,            QColor(20, 20, 20))
    palette.setColor(QPalette.ColorRole.AlternateBase,   mid)
    palette.setColor(QPalette.ColorRole.ToolTipBase,     mid)
    palette.setColor(QPalette.ColorRole.ToolTipText,     text)
    palette.setColor(QPalette.ColorRole.Text,            text)
    palette.setColor(QPalette.ColorRole.Button,          mid)
    palette.setColor(QPalette.ColorRole.ButtonText,      text)
    palette.setColor(QPalette.ColorRole.BrightText,      bright)
    palette.setColor(QPalette.ColorRole.Link,            accent)
    palette.setColor(QPalette.ColorRole.Highlight,       accent)
    palette.setColor(QPalette.ColorRole.HighlightedText, bright)

    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text,       disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled)

    app.setPalette(palette)


if __name__ == "__main__":
    main()
