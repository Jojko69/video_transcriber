"""
Transkrypcja audio do tekstu za pomocą modelu OpenAI Whisper.

Obsługuje:
  - Jawne podanie języka źródłowego (ISO 639-1, np. "en", "pl", "de")
  - Automatyczne wykrywanie języka (source_lang=None) — Whisper rozpozna język
    z pierwszych ~30 sekund nagrania i użyje go dla całości.

Strategia dla długich plików (do 2 h):
  - Audio jest dzielone na fragmenty po CHUNK_MINUTES minut.
  - Między fragmentami sprawdzany jest sygnał anulowania.
  - Postęp raportowany przez callback po każdym fragmencie.
"""
import gc
import threading
from typing import Callable

import numpy as np


CHUNK_MINUTES = 5
CHUNK_SECONDS = CHUNK_MINUTES * 60

# Typ segmentu wynikowego
Segment = dict  # {"start": float, "end": float, "text": str}

# Wynik transkrypcji: (lista segmentów, wykryty kod języka ISO 639-1)
TranscribeResult = tuple[list[Segment], str]


def transcribe(
    audio_path: str,
    model_name: str,
    cancel_event: threading.Event,
    source_lang: str | None = None,
    device: str = "auto",
    progress_callback: Callable[[int, int], None] | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> TranscribeResult:
    """
    Transkrybuje plik audio do listy segmentów z timestampami.

    Args:
        audio_path:        Ścieżka do pliku WAV (mono, 16 kHz).
        model_name:        Nazwa modelu Whisper (np. 'large-v2').
        cancel_event:      Sygnał anulowania — sprawdzany między fragmentami.
        source_lang:       Kod języka ISO 639-1 (np. 'en') lub None = auto-detect.
        progress_callback: callback(aktualny_fragment, łączna_liczba_fragmentów).
        log_callback:      Opcjonalne logowanie.

    Returns:
        Krotka (segmenty, wykryty_język):
          - segmenty: [{"start": float, "end": float, "text": str}, …]
          - wykryty_język: kod ISO 639-1 (np. "en"), nawet gdy source_lang=None
    """
    _log = log_callback or (lambda msg: None)

    try:
        import whisper
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Brak biblioteki 'openai-whisper' lub 'torch'.\n"
            f"Zainstaluj: pip install openai-whisper torch\n(Szczegóły: {exc})"
        ) from exc

    device = _resolve_device(device, _log)

    # ── Załaduj model ─────────────────────────────────────────────────────────
    _log(f"Ładowanie modelu Whisper '{model_name}' na {device.upper()}…")
    try:
        model = whisper.load_model(model_name, device=device)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and device == "cuda":
            _log("VRAM niewystarczający — przełączam Whisper na CPU…")
            torch.cuda.empty_cache()
            model = whisper.load_model(model_name, device="cpu")
            device = "cpu"
        else:
            raise RuntimeError(
                f"Nie można załadować modelu Whisper '{model_name}'.\n"
                "Jeśli model nie był pobierany, kliknij 'Pobierz modele'.\n"
                f"Szczegóły: {e}"
            ) from e

    _log(f"Model Whisper załadowany ({device.upper()})")

    # ── Wczytaj audio ─────────────────────────────────────────────────────────
    _log("Wczytywanie pliku audio…")
    audio: np.ndarray = whisper.load_audio(audio_path)
    sample_rate: int  = whisper.audio.SAMPLE_RATE   # 16 000 Hz
    total_seconds     = len(audio) / sample_rate
    mins, secs        = divmod(int(total_seconds), 60)
    _log(f"Długość nagrania: {mins:02d}:{secs:02d}")

    # ── Wykrywanie języka (jeśli auto-detect) ─────────────────────────────────
    detected_lang: str = source_lang or "en"  # domyślny fallback przed wykryciem

    if source_lang is None:
        _log("Wykrywanie języka z pierwszych 30 sekund nagrania…")
        # Whisper wykrywa język na pierwszych 30 sekundach
        sample = whisper.pad_or_trim(audio)
        mel    = whisper.log_mel_spectrogram(sample).to(model.device)
        _, probs = model.detect_language(mel)
        detected_lang = max(probs, key=probs.get)
        confidence    = probs[detected_lang] * 100
        _log(f"Wykryty język: <b>{detected_lang}</b> (pewność: {confidence:.0f}%)")
    else:
        detected_lang = source_lang
        _log(f"Język źródłowy: {source_lang}")

    # ── Podział na 5-minutowe fragmenty ──────────────────────────────────────
    chunk_samples = CHUNK_SECONDS * sample_rate
    chunks        = [audio[i : i + chunk_samples]
                     for i in range(0, len(audio), chunk_samples)]
    total_chunks  = len(chunks)
    _log(f"Przetwarzanie {total_chunks} fragmentów po {CHUNK_MINUTES} min…")

    all_segments: list[Segment] = []
    # fp16 działa na CUDA i nowszych wersjach MPS (PyTorch ≥ 2.0 na Apple Silicon)
    # Na CPU fp16 nie jest obsługiwane — zawsze używamy fp32
    use_fp16 = device.startswith("cuda")

    for idx, chunk_audio in enumerate(chunks):
        if cancel_event.is_set():
            _log("Transkrypcja anulowana przez użytkownika")
            break

        time_offset = idx * CHUNK_SECONDS

        result = model.transcribe(
            chunk_audio,
            language=detected_lang,          # jawny lub wykryty język
            task="transcribe",
            verbose=False,
            fp16=use_fp16,
            condition_on_previous_text=True,
            initial_prompt=(
                f"Transcribe the following speech in {detected_lang} accurately, "
                "including punctuation."
            ),
        )

        for seg in result.get("segments", []):
            text = seg["text"].strip()
            if text:
                all_segments.append({
                    "start": seg["start"] + time_offset,
                    "end":   seg["end"]   + time_offset,
                    "text":  text,
                })

        if progress_callback:
            progress_callback(idx + 1, total_chunks)

    # ── Zwolnij pamięć GPU ────────────────────────────────────────────────────
    del model
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # MPS (Apple Silicon) — analogiczne czyszczenie
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass

    _log(f"Transkrypcja zakończona — {len(all_segments)} segmentów, język: {detected_lang}")
    return all_segments, detected_lang


def _resolve_device(requested: str, log_callback) -> str:
    """
    Zwraca faktyczne urządzenie na podstawie żądania i dostępności sprzętu.

    requested:
      "auto"    → GPU jeśli dostępne, inaczej CPU
      "cpu"     → zawsze CPU
      "cuda:N"  → konkretny GPU (N = indeks)
    """
    try:
        import torch
    except ImportError:
        log_callback("torch niedostępny — CPU")
        return "cpu"

    if requested == "cpu":
        log_callback("Urządzenie: CPU (wybrane ręcznie)")
        return "cpu"

    cuda_ok = torch.cuda.is_available()
    mps_ok  = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    if requested == "auto":
        if cuda_ok:
            props   = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            log_callback(f"Auto → GPU CUDA: {props.name} ({vram_gb:.1f} GB VRAM)")
            return "cuda"
        elif mps_ok:
            log_callback("Auto → Apple Silicon GPU (MPS)")
            return "mps"
        else:
            log_callback("Auto → GPU niedostępne, używam CPU")
            return "cpu"

    # "cuda:N" — NVIDIA
    if requested.startswith("cuda"):
        if cuda_ok:
            idx     = int(requested.split(":")[-1]) if ":" in requested else 0
            props   = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024 ** 3)
            log_callback(f"GPU {idx}: {props.name} ({vram_gb:.1f} GB VRAM)")
            return requested
        else:
            log_callback("⚠ CUDA niedostępne — przełączam na CPU")
            return "cpu"

    # "mps" — Apple Silicon
    if requested == "mps":
        if mps_ok:
            log_callback("Apple Silicon GPU (MPS)")
            return "mps"
        else:
            log_callback("⚠ MPS niedostępne — przełączam na CPU")
            return "cpu"

    return "cpu"
