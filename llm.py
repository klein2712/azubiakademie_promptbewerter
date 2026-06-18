"""Gemini/Gemma-API-Schicht: Client, Chat-Antwort, Bewertung.

Enthält die 429-Fallback-Logik: Wird ein Modell rate-limitiert, wird automatisch
auf das jeweils andere Gemma-Modell umgeschaltet. Erst wenn beide nicht
verfügbar sind, wird eine RateLimitExceeded-Ausnahme ausgelöst.
"""
from __future__ import annotations

import json
import os
import re
import time

from google import genai
from google.genai import types

# Chat = 31b (schnell, gut für allgemeine Texte); Bewertung = 26b.
CHAT_MODEL = "models/gemma-4-31b-it"
EVAL_MODEL = "models/gemma-4-26b-a4b-it"

# Transiente 5xx-Fehler des Free-Tiers werden kurz wiederholt, bevor auf das
# andere Modell ausgewichen wird.
_TRANSIENT_RETRIES = 2
_RETRY_BACKOFF_S = 1.5


class ServiceBusy(Exception):
    """Beide Modelle sind aktuell nicht verfügbar (Rate-Limit oder Überlastung)."""


def _read_api_key() -> str:
    """Liest den Key aus st.secrets (Cloud) mit Fallback auf .env (lokal)."""
    # Lazy import: streamlit ist beim reinen Logik-Test evtl. nicht aktiv.
    try:
        import streamlit as st

        if "GEMINI_FREE_KEY" in st.secrets:
            return st.secrets["GEMINI_FREE_KEY"]
    except Exception:
        pass

    from dotenv import load_dotenv

    load_dotenv()
    key = os.getenv("GEMINI_FREE_KEY")
    if not key:
        raise RuntimeError(
            "Kein GEMINI_FREE_KEY gefunden – in .streamlit/secrets.toml oder .env setzen."
        )
    return key


_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=_read_api_key())
    return _client


def _is_rate_limit(exc: Exception) -> bool:
    text = str(exc).upper()
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "RATE LIMIT" in text


def _is_transient(exc: Exception) -> bool:
    """Vorübergehende Serverfehler (500/503), die ein Retry lohnen."""
    text = str(exc).upper()
    return "500" in text or "503" in text or "INTERNAL" in text or "UNAVAILABLE" in text


def _generate(model: str, contents, system_instruction: str | None) -> str:
    config = None
    if system_instruction:
        config = types.GenerateContentConfig(system_instruction=system_instruction)
    resp = _get_client().models.generate_content(
        model=model, contents=contents, config=config
    )
    return (resp.text or "").strip()


def _generate_with_retry(model: str, contents, system_instruction: str | None) -> str:
    """Wiederholt transiente 5xx-Fehler kurz; Rate-Limits werden durchgereicht."""
    for attempt in range(_TRANSIENT_RETRIES + 1):
        try:
            return _generate(model, contents, system_instruction)
        except Exception as exc:
            if _is_transient(exc) and attempt < _TRANSIENT_RETRIES:
                time.sleep(_RETRY_BACKOFF_S * (attempt + 1))
                continue
            raise


def _generate_with_fallback(primary: str, fallback: str, contents, system_instruction=None) -> str:
    """Versucht primary; bei Rate-Limit/Überlastung Wechsel auf das andere Modell."""
    last_exc: Exception | None = None
    for model in (primary, fallback):
        try:
            return _generate_with_retry(model, contents, system_instruction)
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit(exc) or _is_transient(exc):
                continue  # anderes Modell probieren
            raise
    raise ServiceBusy() from last_exc


def _to_contents(messages: list[dict]) -> list[dict]:
    """Wandelt UI-Verlauf (role: user/assistant) in das API-Format um."""
    role_map = {"user": "user", "assistant": "model"}
    return [
        {"role": role_map[m["role"]], "parts": [{"text": m["content"]}]}
        for m in messages
    ]


def chat_reply(messages: list[dict], persona: str | None) -> str:
    """Erzeugt die nächste Chat-Antwort für den gesamten Verlauf."""
    return _generate_with_fallback(
        CHAT_MODEL, EVAL_MODEL, _to_contents(messages), system_instruction=persona
    )


def _stream_with_retry(model: str, contents, system_instruction: str | None):
    """Generiert Text-Chunks mit Retry bei transienten Fehlern."""
    config = None
    if system_instruction:
        config = types.GenerateContentConfig(system_instruction=system_instruction)
    last_exc: Exception | None = None
    for attempt in range(_TRANSIENT_RETRIES + 1):
        try:
            for chunk in _get_client().models.generate_content_stream(
                model=model, contents=contents, config=config
            ):
                if chunk.text:
                    yield chunk.text
            return
        except Exception as exc:
            last_exc = exc
            if _is_transient(exc) and attempt < _TRANSIENT_RETRIES:
                time.sleep(_RETRY_BACKOFF_S * (attempt + 1))
                continue
            raise last_exc


def chat_reply_stream(messages: list[dict], persona: str | None):
    """Generator der Text-Chunks liefert; wechselt bei 429/5xx das Modell."""
    contents = _to_contents(messages)
    last_exc: Exception | None = None
    for model in (CHAT_MODEL, EVAL_MODEL):
        try:
            yield from _stream_with_retry(model, contents, persona)
            return
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit(exc) or _is_transient(exc):
                continue
            raise
    raise ServiceBusy() from last_exc


def _extract_json(text: str) -> dict:
    """Extrahiert robust das erste JSON-Objekt aus der Modellantwort."""
    cleaned = text.strip()
    # Eventuelle ```json ... ``` Code-Fences entfernen.
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def evaluate_prompt(request_text: str, evaluator_instruction: str) -> dict:
    """Fordert eine Bewertung an und liefert das geparste Ergebnis.

    Rückgabe: dict mit Schlüsseln staerken, verbesserungen, verbesserter_prompt.
    Bei nicht-parsebarer Antwort: {"_raw": <text>} als Fallback.
    """
    raw = _generate_with_fallback(
        EVAL_MODEL, CHAT_MODEL, request_text, system_instruction=evaluator_instruction
    )
    try:
        data = _extract_json(raw)
    except (json.JSONDecodeError, ValueError):
        return {"_raw": raw}

    # Defensiv normalisieren.
    data.setdefault("staerken", [])
    data.setdefault("verbesserungen", [])
    data.setdefault("verbesserter_prompt", "")
    return data
