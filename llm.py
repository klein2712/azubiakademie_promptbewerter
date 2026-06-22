"""LLM-Schicht: Self-hosted → Gemini/Gemma-Fallback.

Routing-Reihenfolge:
  1. devstral_chat        (self-hosted)
  2. minimax-m2.7_chat    (self-hosted)
  3. gemma-4-26b-a4b-it   (Google AI Studio, kleiner)
  4. gemma-4-31b-it       (Google AI Studio, größer)

Erst wenn alle Stufen scheitern, wird ServiceBusy ausgelöst.
"""
from __future__ import annotations

import json
import os
import re
import time

import requests as _requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# --- Self-hosted endpoint ---------------------------------------------------
_HOSTED_API_KEY = "any-key-is-fine-since-unprotected"
_HOSTED_PRIMARY = "devstral_chat"
_HOSTED_FALLBACK = "minimax-m2.7_chat"
_HOSTED_TIMEOUT = 60.0


def _get_hosted_url() -> str:
    """Liest LLM_URL aus st.secrets (Cloud) oder .env (lokal).

    Der Endpunkt muss inkl. API-Version enden (z. B. ``.../hostedmodels/v1``);
    ein abschließender Schrägstrich wird entfernt, damit ``/chat/completions``
    nicht zu einem doppelten Slash führt.
    """
    url: str | None = None
    try:
        import streamlit as st
        if "LLM_URL" in st.secrets:
            url = st.secrets["LLM_URL"]
    except Exception:
        pass
    if not url:
        url = os.getenv("LLM_URL")
    if url:
        return url.rstrip("/")
    raise RuntimeError(
        "LLM_URL nicht konfiguriert – in .streamlit/secrets.toml oder .env setzen."
    )

# --- Google AI Studio models ------------------------------------------------
# Chat = 31b (schnell, gut für allgemeine Texte); Bewertung = 26b.
CHAT_MODEL = "models/gemma-4-31b-it"
EVAL_MODEL = "models/gemma-4-26b-a4b-it"

# Transiente 5xx-Fehler des Free-Tiers werden kurz wiederholt, bevor auf das
# andere Modell ausgewichen wird.
_TRANSIENT_RETRIES = 2
_RETRY_BACKOFF_S = 1.5


class ServiceBusy(Exception):
    """Alle Modellstufen sind aktuell nicht verfügbar."""


# --- Self-hosted helper -----------------------------------------------------

def _call_hosted(model: str, messages: list[dict], system_instruction: str | None = None) -> str:
    """Ruft ein Modell auf dem self-hosted Endpoint auf. Wirft bei Fehler."""
    api_messages: list[dict] = []
    if system_instruction:
        api_messages.append({"role": "system", "content": system_instruction})
    api_messages.extend(messages)

    payload = {
        "model": model,
        "messages": api_messages,
        "temperature": 0.0,
        "max_tokens": 2048,
    }
    headers = {
        "Authorization": f"Bearer {_HOSTED_API_KEY}",
        "Content-Type": "application/json",
    }
    r = _requests.post(
        f"{_get_hosted_url()}/chat/completions",
        json=payload,
        headers=headers,
        timeout=_HOSTED_TIMEOUT,
    )
    r.raise_for_status()
    message = r.json()["choices"][0]["message"]
    content = message.get("content")
    if content is not None:
        return content.strip()
    reasoning = message.get("reasoning_content") or message.get(
        "provider_specific_fields", {}
    ).get("reasoning_content")
    if reasoning:
        return str(reasoning).strip()
    raise ValueError(f"Leere Antwort vom Modell {model}")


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


def _hosted_try_order(preferred: str) -> list[str]:
    """Reihenfolge der self-hosted Modelle basierend auf Nutzerwahl."""
    if preferred == "minimax-m2.7_chat":
        return [_HOSTED_FALLBACK, _HOSTED_PRIMARY]
    if preferred == "gemma":
        return []
    return [_HOSTED_PRIMARY, _HOSTED_FALLBACK]  # "auto" oder "devstral_chat"


def _to_contents(messages: list[dict]) -> list[dict]:
    """Wandelt UI-Verlauf (role: user/assistant) in das API-Format um."""
    role_map = {"user": "user", "assistant": "model"}
    return [
        {"role": role_map[m["role"]], "parts": [{"text": m["content"]}]}
        for m in messages
    ]


def chat_reply(messages: list[dict], persona: str | None, preferred_model: str = "auto") -> str:
    """Erzeugt die nächste Chat-Antwort; versucht zuerst self-hosted, dann Gemini."""
    for model in _hosted_try_order(preferred_model):
        try:
            return _call_hosted(model, messages, persona)
        except Exception:
            continue
    return _generate_with_fallback(
        EVAL_MODEL, CHAT_MODEL, _to_contents(messages), system_instruction=persona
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


def chat_reply_stream(messages: list[dict], persona: str | None, preferred_model: str = "auto"):
    """Generator der Text-Chunks liefert; versucht zuerst self-hosted, dann Gemini."""
    for model in _hosted_try_order(preferred_model):
        try:
            yield _call_hosted(model, messages, persona)
            return
        except Exception:
            continue
    contents = _to_contents(messages)
    last_exc: Exception | None = None
    for model in (EVAL_MODEL, CHAT_MODEL):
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


def evaluate_prompt(request_text: str, evaluator_instruction: str, preferred_model: str = "auto") -> dict:
    """Fordert eine Bewertung an und liefert das geparste Ergebnis.

    Rückgabe: dict mit Schlüsseln staerken, verbesserungen, verbesserter_prompt.
    Bei nicht-parsebarer Antwort: {"_raw": <text>} als Fallback.
    """
    eval_messages = [{"role": "user", "content": request_text}]
    raw: str | None = None
    for model in _hosted_try_order(preferred_model):
        try:
            raw = _call_hosted(model, eval_messages, evaluator_instruction)
            break
        except Exception:
            continue
    if raw is None:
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
