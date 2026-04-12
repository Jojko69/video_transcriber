"""
Silnik tłumaczenia Ollama (lokalny LLM).

Główne optymalizacje prędkości vs. naiwna implementacja:
  1. Batch prompting — wysyła do 6 segmentów w jednym żądaniu HTTP
     zamiast jednego segmentu na żądanie. Redukuje narzut HTTP ~6×.
  2. num_ctx=512 — napisy to krótkie zdania, domyślny kontekst 4096
     jest 8× za duży i spowalnia inference. Mniejszy = szybszy.
  3. Auto-pull — jeśli model nie jest pobrany, aplikacja pobiera go
     automatycznie z paskiem postępu zamiast się wywalać.

Ograniczenia:
  - Ollama musi być uruchomiona i nasłuchiwać na podanym URL.
  - Na WDDM (Windows) Ollama używa CUDA — potrzebny driver NVIDIA.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from core.translation_engine import nllb_to_iso

# Ile segmentów naraz wysyłamy do modelu w jednym żądaniu
# Za dużo (>8) powoduje że model "gubi" numery lub miesza kolejność
BATCH_SIZE = 6

# Rozmiar kontekstu — napisy są krótkie, 512 tokenów w zupełności wystarczy
# i znacznie przyspiesza inference vs. domyślne 2048–4096
NUM_CTX = 512

# Maksymalna liczba tokenów w odpowiedzi (6 segmentów × ~40 tokenów)
NUM_PREDICT = BATCH_SIZE * 60

REQUEST_TIMEOUT   = 180   # sekundy na jedno żądanie generate
PULL_TIMEOUT      = 3600  # pobieranie modelu może trwać długo
AVAILABILITY_TIMEOUT = 5

# Kody ISO → angielskie nazwy języków (LLM rozumie nazwy lepiej niż kody)
_ISO_TO_ENGLISH: dict[str, str] = {
    "pl": "Polish",    "en": "English",   "de": "German",
    "fr": "French",    "es": "Spanish",   "it": "Italian",
    "pt": "Portuguese","nl": "Dutch",     "ru": "Russian",
    "uk": "Ukrainian", "ja": "Japanese",  "zh": "Chinese (Simplified)",
    "ko": "Korean",    "ar": "Arabic",    "cs": "Czech",
    "hu": "Hungarian", "tr": "Turkish",   "sv": "Swedish",
    "ro": "Romanian",  "fi": "Finnish",   "da": "Danish",
    "no": "Norwegian", "sk": "Slovak",    "bg": "Bulgarian",
    "hr": "Croatian",  "sr": "Serbian",   "he": "Hebrew",
    "hi": "Hindi",     "th": "Thai",      "vi": "Vietnamese",
    "id": "Indonesian",
}


class OllamaEngine:
    """Silnik tłumaczenia przez lokalne API Ollamy."""

    name = "Ollama (lokalny LLM)"
    requires_api_key = False

    def __init__(
        self,
        base_url: str,
        model: str,
        source_lang: str,    # kod NLLB, np. "eng_Latn"
        target_lang: str,    # kod NLLB, np. "pol_Latn"
        log_callback: Callable[[str], None],
    ) -> None:
        self._url   = base_url.rstrip("/")
        self._model = model.strip() or "qwen2.5:3b"
        self._log   = log_callback
        self._model_ready = False   # True po pierwszym udanym pobraniu/sprawdzeniu

        src_iso = nllb_to_iso(source_lang)
        tgt_iso = nllb_to_iso(target_lang)
        self._src_lang = _ISO_TO_ENGLISH.get(src_iso, src_iso)
        self._tgt_lang = _ISO_TO_ENGLISH.get(tgt_iso, tgt_iso)

    # ── Publiczny interfejs ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Sprawdza czy serwer Ollama odpowiada (nie sprawdza modelu)."""
        try:
            import urllib.request
            r = urllib.request.urlopen(
                f"{self._url}/api/tags", timeout=AVAILABILITY_TIMEOUT
            )
            return r.status == 200
        except Exception:
            return False

    def translate_batch(self, texts: list[str]) -> list[str]:
        """
        Tłumaczy listę segmentów, wysyłając je grupami po BATCH_SIZE.

        Przy pierwszym wywołaniu sprawdza czy model jest dostępny
        i automatycznie go pobiera jeśli brakuje.
        """
        # Przy pierwszym wywołaniu upewnij się że model jest gotowy
        if not self._model_ready:
            self._ensure_model()
            self._model_ready = True

        results = list(texts)

        for start in range(0, len(texts), BATCH_SIZE):
            group = texts[start : start + BATCH_SIZE]
            translated = self._translate_group(group)
            for j, t in enumerate(translated):
                if t is not None:
                    results[start + j] = t

        return results

    def unload(self) -> None:
        """
        Zwalnia model z VRAM przez API Ollamy (keep_alive=0).

        Ollama domyślnie trzyma model załadowany przez 5 minut.
        To wymusza natychmiastowe zwolnienie pamięci GPU.
        """
        try:
            import urllib.request
            payload = json.dumps({
                "model":      self._model,
                "keep_alive": 0,
                "prompt":     "",
            }).encode("utf-8")
            req = urllib.request.Request(
                url     = f"{self._url}/api/generate",
                data    = payload,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            urllib.request.urlopen(req, timeout=10)
            self._log(f"↩ Model '{self._model}' zwolniony z VRAM")
        except Exception:
            pass

    # ── Prywatne ─────────────────────────────────────────────────────────────

    def _ensure_model(self) -> None:
        """
        Sprawdza czy model jest pobrany. Jeśli nie — pobiera go automatycznie.
        Wykrywa brak modelu przez /api/show, pobiera przez /api/pull ze streamingiem.
        """
        if self._model_present():
            self._log(f"Model '{self._model}' gotowy")
            return

        self._log(
            f"⬇ Model '{self._model}' nie jest pobrany — pobieram automatycznie…\n"
            f"  (to może chwilę potrwać przy pierwszym uruchomieniu)"
        )
        self._pull_model()

    def _model_present(self) -> bool:
        """Sprawdza czy model istnieje lokalnie przez /api/show."""
        try:
            import urllib.request
            payload = json.dumps({"name": self._model}).encode("utf-8")
            req = urllib.request.Request(
                url     = f"{self._url}/api/show",
                data    = payload,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            r = urllib.request.urlopen(req, timeout=AVAILABILITY_TIMEOUT)
            return r.status == 200
        except Exception:
            return False

    def _pull_model(self) -> None:
        """
        Pobiera model przez /api/pull ze streamingiem.
        Loguje postęp: procent pobrania i status.
        """
        import urllib.request

        payload = json.dumps({
            "name":   self._model,
            "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            url     = f"{self._url}/api/pull",
            data    = payload,
            headers = {"Content-Type": "application/json"},
            method  = "POST",
        )

        last_pct = -1
        try:
            with urllib.request.urlopen(req, timeout=PULL_TIMEOUT) as resp:
                for raw_line in resp:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    status = obj.get("status", "")
                    total  = obj.get("total", 0)
                    done   = obj.get("completed", 0)

                    if total and done:
                        pct = int(done / total * 100)
                        # Loguj co 5% żeby nie zaśmiecać logu
                        if pct >= last_pct + 5:
                            mb_done  = done  // (1024 * 1024)
                            mb_total = total // (1024 * 1024)
                            self._log(f"  ⬇ {pct}%  ({mb_done} / {mb_total} MB)")
                            last_pct = pct
                    elif status and status != "pulling manifest":
                        self._log(f"  {status}")

            self._log(f"✓ Model '{self._model}' pobrany i gotowy")

        except Exception as exc:
            raise RuntimeError(
                f"Nie udało się pobrać modelu '{self._model}': {exc}\n"
                f"Spróbuj ręcznie: ollama pull {self._model}"
            ) from exc

    def _translate_group(self, texts: list[str]) -> list[str | None]:
        """
        Tłumaczy grupę segmentów w jednym żądaniu HTTP.

        Buduje prompt z numerowaną listą, wysyła do modelu,
        parsuje odpowiedź z powrotem na listę tłumaczeń.
        """
        # Filtruj puste segmenty — zapamiętaj ich oryginalne indeksy
        non_empty: list[tuple[int, str]] = [
            (i, t) for i, t in enumerate(texts)
            if t and len(t.strip()) >= 2
        ]
        if not non_empty:
            return [None] * len(texts)

        # Buduj prompt z numerowaną listą
        numbered = "\n".join(f"{n+1}: {t}" for n, (_, t) in enumerate(non_empty))
        prompt = (
            f"Translate each numbered line from {self._src_lang} to {self._tgt_lang}.\n"
            f"Rules: return ONLY the translations with the same number prefix, "
            f"one per line, no explanations, no quotes.\n\n"
            f"{numbered}"
        )

        response = self._generate(prompt, max_tokens=len(non_empty) * 60)
        if response is None:
            return [None] * len(texts)

        # Parsuj odpowiedź — szukamy wzorców "N: tekst", "N. tekst", "N) tekst"
        parsed: dict[int, str] = {}
        for line in response.splitlines():
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^(\d+)[.:)]\s*(.+)$", line)
            if m:
                n   = int(m.group(1))
                txt = m.group(2).strip()
                if 1 <= n <= len(non_empty):
                    parsed[n] = txt

        # Fallback: jeśli liczba linii odpowiedzi pasuje do liczby wejść,
        # użyj kolejności linii (model czasem pomija numery)
        if len(parsed) < len(non_empty):
            lines = [l.strip() for l in response.splitlines() if l.strip()]
            # Usuń linie które wyglądają jak nagłówki/komentarze modelu
            lines = [l for l in lines if not l.startswith(("#", "Note", "Translation"))]
            if len(lines) == len(non_empty):
                for n, line in enumerate(lines, start=1):
                    if n not in parsed:
                        parsed[n] = line

        # Złóż wynik z powrotem na pozycje oryginalne
        result: list[str | None] = [None] * len(texts)
        for seq_idx, (orig_idx, _) in enumerate(non_empty):
            t = parsed.get(seq_idx + 1)
            if t:
                result[orig_idx] = t

        return result

    def _generate(self, prompt: str, max_tokens: int = NUM_PREDICT) -> str | None:
        """Wysyła jedno żądanie generate do Ollamy. Zwraca tekst odpowiedzi."""
        import urllib.request

        payload = json.dumps({
            "model":  self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,   # deterministyczne tłumaczenie
                "num_predict": max_tokens,
                "num_ctx":     NUM_CTX,  # mały kontekst = szybszy inference
            },
        }).encode("utf-8")

        try:
            req = urllib.request.Request(
                url     = f"{self._url}/api/generate",
                data    = payload,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data.get("response", "").strip()
                return text if text else None
        except Exception as exc:
            self._log(f"⚠ Ollama błąd ({exc}) — zachowuję oryginały")
            return None
