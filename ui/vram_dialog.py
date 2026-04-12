"""
Dialog zarządzania pamięcią GPU.

Pokazuje procesy zajmujące VRAM i pozwala selektywnie je zamknąć.

Uwaga techniczna — dlaczego nie widać VRAM per proces:
  Windows używa modelu WDDM (Windows Display Driver Model), który zarządza
  pamięcią GPU przez system operacyjny. nvidia-smi w tym trybie nie ma
  dostępu do tego ile VRAM zużywa każdy proces — dlatego pokazuje N/A.
  To ograniczenie Windows, nie sterownika ani narzędzia.

  Po zamknięciu procesu sterownik NVIDIA automatycznie odzyskuje CAŁĄ
  przydzieloną mu pamięć GPU. Nie jest potrzebna żadna komenda czyszcząca.
  Efekt widać natychmiast w nvidia-smi po zabicu procesu.
"""
from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from typing import NamedTuple

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)


# ── Procesy systemowe — nigdy nie pokazywane na liście ───────────────────────
# Zamknięcie tych procesów uszkodzi system lub uniemożliwi korzystanie z PC.
_SYSTEM_EXE: set[str] = {
    # Jądro i sesja Windows
    "system", "smss.exe", "csrss.exe", "wininit.exe", "winlogon.exe",
    "services.exe", "lsass.exe", "svchost.exe", "dwm.exe",
    # Powłoka i interfejs użytkownika
    "explorer.exe", "shellhost.exe", "shellexperiencehost.exe",
    "startmenuexperiencehost.exe", "searchhost.exe", "textinputhost.exe",
    "lockapp.exe", "crossdeviceresume.exe", "runtimebroker.exe",
    # Bezpieczeństwo
    "microsoftsecurityapp.exe", "securityhealthsystray.exe",
    # Nasz program
    "python.exe", "pythonw.exe",
    # Ollama — potrzebna do tłumaczenia
    "ollama.exe",
}

# ── Przyjazne nazwy popularnych procesów ─────────────────────────────────────
_FRIENDLY: dict[str, str] = {
    "msedge.exe":                     "Microsoft Edge",
    "msedgewebview2.exe":             "Edge WebView2 (tło przeglądarki)",
    "code.exe":                       "Visual Studio Code",
    "whatsapp.root.exe":              "WhatsApp",
    "handy.exe":                      "Handy",
    "chrome.exe":                     "Google Chrome",
    "firefox.exe":                    "Mozilla Firefox",
    "brave.exe":                      "Brave Browser",
    "opera.exe":                      "Opera",
    "discord.exe":                    "Discord",
    "slack.exe":                      "Slack",
    "teams.exe":                      "Microsoft Teams",
    "zoom.exe":                       "Zoom",
    "spotify.exe":                    "Spotify",
    "logioptionsplus_agent.exe":      "Logitech Options+",
    "powertoys.fancyzones.exe":       "PowerToys FancyZones",
    "powertoys.powerlauncher.exe":    "PowerToys Launcher",
    "powertoys.advancedpaste.exe":    "PowerToys AdvancedPaste",
    "powertoys.peek.ui.exe":          "PowerToys Peek",
    "powertoys.colorpickerui.exe":    "PowerToys ColorPicker",
    "powertoys.settings.exe":         "PowerToys Ustawienia",
    "steamwebhelper.exe":             "Steam",
    "steam.exe":                      "Steam",
    "epicgameslauncher.exe":          "Epic Games Launcher",
    "battle.net.exe":                 "Battle.net",
    "obs64.exe":                      "OBS Studio",
    "obs32.exe":                      "OBS Studio",
    "vlc.exe":                        "VLC",
    "mpc-hc64.exe":                   "MPC-HC",
    "mpv.exe":                        "mpv",
}


class GpuProcess(NamedTuple):
    pid: int
    exe: str          # nazwa pliku .exe (małe litery)
    proc_type: str    # "C" lub "C+G"


def _get_vram_mb() -> tuple[int, int, int]:
    """
    Zwraca (używane_MB, wolne_MB, całkowite_MB).
    Przy błędzie zwraca (-1, -1, -1).
    """
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=memory.used,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        parts = [p.strip() for p in r.stdout.strip().split(",")]
        return int(parts[0]), int(parts[1]), int(parts[2])
    except Exception:
        return -1, -1, -1


def _get_gpu_processes() -> list[GpuProcess]:
    """
    Parsuje output nvidia-smi i zwraca listę procesów GPU
    (bez procesów systemowych).
    """
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
    except Exception:
        return []

    procs: list[GpuProcess] = []
    # Wzorzec: PID  Typ  ścieżka(może być skrócona)  N/A
    pattern = re.compile(
        r"\|\s+\d+\s+N/A\s+N/A\s+(\d+)\s+(C\+G|C)\s+(\S+)\s+N/A"
    )
    seen_pids: set[int] = set()

    for m in pattern.finditer(r.stdout):
        pid  = int(m.group(1))
        ptype = m.group(2)
        path  = m.group(3)

        if pid in seen_pids:
            continue
        seen_pids.add(pid)

        # Wyciągnij nazwę exe z (potencjalnie skróconej) ścieżki
        exe = path.rstrip("\\").rsplit("\\", 1)[-1].lower()
        if not exe.endswith(".exe"):
            continue
        if exe in _SYSTEM_EXE:
            continue

        procs.append(GpuProcess(pid=pid, exe=exe, proc_type=ptype))

    return procs


def _kill_pids(pids: list[int]) -> list[str]:
    """
    Zabija podane PID-y przez taskkill /F.
    Zwraca listę komunikatów o wyniku.
    """
    messages: list[str] = []
    for pid in pids:
        try:
            r = subprocess.run(
                ["taskkill", "/F", "/PID", str(pid)],
                capture_output=True, text=True,
            )
            if r.returncode == 0:
                messages.append(f"✓ PID {pid} zamknięty")
            else:
                err = r.stderr.strip() or r.stdout.strip()
                messages.append(f"— PID {pid}: {err[:80]}")
        except Exception as exc:
            messages.append(f"⚠ PID {pid}: {exc}")
    return messages


# ── Główny dialog ─────────────────────────────────────────────────────────────

class VramDialog(QDialog):
    """
    Okno dialogowe do zarządzania pamięcią GPU.

    Pokazuje aktualne zużycie VRAM, listę procesów zajmujących GPU
    (z checkboxami) i pozwala je selektywnie zamknąć.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Menedżer pamięci GPU (VRAM)")
        self.setMinimumWidth(540)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint
        )

        self._checkboxes: dict[str, tuple[QCheckBox, list[int]]] = {}
        # exe → (checkbox, [pid, pid, ...])

        self._build_ui()
        self._refresh()

    # ── Budowanie UI ──────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # ── Pasek VRAM ────────────────────────────────────────────────────
        vram_box = QGroupBox("Pamięć GPU (VRAM)")
        vram_lay = QVBoxLayout(vram_box)

        self._lbl_vram = QLabel("Pobieranie danych…")
        self._lbl_vram.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vram_lay.addWidget(self._lbl_vram)

        self._bar_vram = QProgressBar()
        self._bar_vram.setRange(0, 100)
        self._bar_vram.setFixedHeight(22)
        self._bar_vram.setTextVisible(False)
        self._bar_vram.setStyleSheet(
            "QProgressBar { border-radius: 4px; background: #2a2a2a; }"
            "QProgressBar::chunk { background: #e05050; border-radius: 4px; }"
        )
        vram_lay.addWidget(self._bar_vram)

        self._lbl_note = QLabel(
            "ℹ  Windows WDDM nie udostępnia zużycia VRAM per proces — "
            "widoczne jest tylko łączne zużycie. "
            "Po zamknięciu procesu sterownik NVIDIA automatycznie odzyskuje jego pamięć."
        )
        self._lbl_note.setWordWrap(True)
        self._lbl_note.setStyleSheet("color: #888; font-size: 9px;")
        vram_lay.addWidget(self._lbl_note)

        root.addWidget(vram_box)

        # ── Lista procesów ────────────────────────────────────────────────
        proc_box = QGroupBox("Procesy GPU (niekriytyczne — możliwe do zamknięcia)")
        proc_outer = QVBoxLayout(proc_box)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(280)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._proc_widget = QWidget()
        self._proc_layout = QVBoxLayout(self._proc_widget)
        self._proc_layout.setSpacing(4)
        self._proc_layout.setContentsMargins(4, 4, 4, 4)
        scroll.setWidget(self._proc_widget)
        proc_outer.addWidget(scroll)
        root.addWidget(proc_box)

        # ── Przyciski zaznacz wszystko / odznacz ─────────────────────────
        sel_row = QHBoxLayout()
        btn_all = QPushButton("Zaznacz wszystkie")
        btn_all.clicked.connect(lambda: self._set_all(True))
        btn_none = QPushButton("Odznacz wszystkie")
        btn_none.clicked.connect(lambda: self._set_all(False))
        btn_refresh = QPushButton("↻ Odśwież")
        btn_refresh.clicked.connect(self._refresh)
        sel_row.addWidget(btn_all)
        sel_row.addWidget(btn_none)
        sel_row.addStretch()
        sel_row.addWidget(btn_refresh)
        root.addLayout(sel_row)

        # ── Log wyników ───────────────────────────────────────────────────
        self._lbl_result = QLabel("")
        self._lbl_result.setWordWrap(True)
        self._lbl_result.setStyleSheet("color: #aaffaa; font-size: 9px;")
        self._lbl_result.setVisible(False)
        root.addWidget(self._lbl_result)

        # ── Przyciski główne ──────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        root.addWidget(sep)

        btn_row = QHBoxLayout()
        self._btn_kill = QPushButton("🔴  Zamknij zaznaczone procesy")
        self._btn_kill.setFixedHeight(34)
        self._btn_kill.setStyleSheet(
            "QPushButton { background: #7a1e1e; font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background: #a02626; }"
            "QPushButton:disabled { background: #333; color: #555; }"
        )
        self._btn_kill.clicked.connect(self._on_kill)
        btn_row.addWidget(self._btn_kill)

        btn_close = QPushButton("Zamknij okno")
        btn_close.setFixedHeight(34)
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

    # ── Logika ────────────────────────────────────────────────────────────────

    def _refresh(self) -> None:
        """Odświeża pasek VRAM i listę procesów."""
        self._update_vram_bar()
        self._update_process_list()

    def _update_vram_bar(self) -> None:
        used, free, total = _get_vram_mb()
        if total < 0:
            self._lbl_vram.setText("Brak dostępu do danych GPU (nvidia-smi niedostępne)")
            return
        pct = int(used / total * 100)
        self._bar_vram.setValue(pct)
        # Kolor paska zależny od zapełnienia
        color = "#e05050" if pct > 75 else "#e09020" if pct > 50 else "#40a040"
        self._bar_vram.setStyleSheet(
            "QProgressBar { border-radius: 4px; background: #2a2a2a; }"
            f"QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}"
        )
        self._lbl_vram.setText(
            f"Zajęte: {used} MB  |  Wolne: {free} MB  |  Całkowite: {total} MB  "
            f"({pct}% zajęte)"
        )

    def _update_process_list(self) -> None:
        """Buduje listę procesów GPU z checkboxami."""
        # Wyczyść poprzedni stan
        while self._proc_layout.count():
            item = self._proc_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._checkboxes.clear()

        procs = _get_gpu_processes()

        if not procs:
            lbl = QLabel("Brak niekriytycznych procesów GPU do zamknięcia.")
            lbl.setStyleSheet("color: #888; font-style: italic;")
            self._proc_layout.addWidget(lbl)
            self._btn_kill.setEnabled(False)
            return

        # Grupuj według nazwy exe (wiele instancji → jeden wpis)
        grouped: dict[str, list[GpuProcess]] = defaultdict(list)
        for p in procs:
            grouped[p.exe].append(p)

        # Domyślnie zaznacz przeglądarki i znane "pożeracze VRAM"
        auto_check = {
            "msedge.exe", "msedgewebview2.exe", "chrome.exe",
            "firefox.exe", "brave.exe", "opera.exe",
        }

        for exe, instances in sorted(grouped.items()):
            pids = [p.pid for p in instances]
            friendly = _FRIENDLY.get(exe, exe)
            count_str = f"  ({len(pids)} instancje)" if len(pids) > 1 else ""
            pid_str = ", ".join(str(p) for p in pids)
            proc_type = instances[0].proc_type

            chk = QCheckBox(f"{friendly}{count_str}")
            chk.setChecked(exe in auto_check)
            chk.setToolTip(
                f"Plik: {exe}\n"
                f"PID(y): {pid_str}\n"
                f"Typ GPU: {proc_type}"
            )
            chk.setFont(QFont("Segoe UI", 9))
            self._proc_layout.addWidget(chk)
            self._checkboxes[exe] = (chk, pids)

        self._proc_layout.addStretch()
        self._btn_kill.setEnabled(True)

    def _set_all(self, checked: bool) -> None:
        for chk, _ in self._checkboxes.values():
            chk.setChecked(checked)

    def _on_kill(self) -> None:
        """Zabija zaznaczone procesy i odświeża widok."""
        pids_to_kill: list[int] = []
        for exe, (chk, pids) in self._checkboxes.items():
            if chk.isChecked():
                pids_to_kill.extend(pids)

        if not pids_to_kill:
            self._show_result("Żaden proces nie jest zaznaczony.")
            return

        messages = _kill_pids(pids_to_kill)

        # Odśwież po chwili (sterownik potrzebuje ~0.5s na odzyskanie pamięci)
        QTimer.singleShot(800, self._refresh)

        self._show_result("\n".join(messages))

    def _show_result(self, text: str) -> None:
        self._lbl_result.setText(text)
        self._lbl_result.setVisible(True)
