"""Prompt-Bewerter - Lern-App 'Lernen mit KI'.

Chat-first: Die lernende Person unterhält sich mit der KI und kann jeden eigenen
Prompt per Knopfdruck überprüfen lassen. Das Feedback (Bewertung) erscheint
direkt unter dem jeweiligen Prompt.
"""
import threading
import time

import streamlit as st

import llm
from llm import ServiceBusy

LOADING_MESSAGES = [
    "KI überlegt ...",
    "KI denkt nach ...",
    "KI durchsucht ihr Wissen ...",
    "KI formuliert eine Antwort ...",
    "KI fasst zusammen ...",
    "KI bereitet die Antwort vor ...",
    "KI trinkt einen Kaffee ...",
    "KI fragt kurz einen Kollegen ...",
    "KI schlägt im Wörterbuch nach ...",
    "KI holt tief Luft ...",
    "KI macht eine kurze Pause ...",
    "KI zählt bis drei ...",
    "KI sortiert ihre Gedanken ...",
    "KI stellt eine gute Frage ...",
]
from prompts import (
    DEFAULT_SCENARIO,
    SCENARIOS,
    TECHNIQUES,
    build_evaluation_request,
    get_evaluator_instruction,
)

st.set_page_config(page_title="Prompt-Bewerter - Lernen mit KI")

SERVICE_BUSY_MSG = (
    "Die KI ist gerade stark ausgelastet - bitte einen kurzen Moment warten "
    "und es erneut versuchen."
)


# --- Zustand initialisieren ------------------------------------------------
def _init_state() -> None:
    st.session_state.setdefault("scenario", DEFAULT_SCENARIO)
    st.session_state.setdefault("messages", [])         # [{role, content}]
    st.session_state.setdefault("bewertungen", {})      # {msg_index: dict}
    st.session_state.setdefault("staged_prompt", None)  # str | None
    st.session_state.setdefault("preferred_model", "auto")


_init_state()


# --- Hilfsfunktionen -------------------------------------------------------
def _persona() -> str | None:
    return SCENARIOS[st.session_state.scenario]["persona"]


def _transcript() -> str:
    lines = []
    for m in st.session_state.messages:
        wer = "Lernende(r)" if m["role"] == "user" else "KI"
        lines.append(f"{wer}: {m['content']}")
    return "\n".join(lines)


def add_and_reply(text: str) -> None:
    """Nutzer-Prompt anhängen, KI-Antwort abrufen, Zustand speichern."""
    text = (text or "").strip()
    if not text:
        return
    st.session_state.messages.append({"role": "user", "content": text})

    with st.chat_message("user"):
        st.markdown(text)

    # LLM-Aufruf im Hintergrund-Thread; Hauptthread zeigt wechselnde Nachrichten.
    messages_snapshot = list(st.session_state.messages)
    persona_snapshot = _persona()
    result: list[str | None] = [None]
    exc_holder: list[Exception | None] = [None]

    preferred_model = st.session_state.get("preferred_model", "auto")

    def _call():
        try:
            result[0] = llm.chat_reply(messages_snapshot, persona_snapshot, preferred_model)
        except Exception as e:
            exc_holder[0] = e

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()

    placeholder = st.empty()
    idx = 0
    while thread.is_alive():
        msg = LOADING_MESSAGES[idx % len(LOADING_MESSAGES)]
        placeholder.markdown(f"*{msg}*")
        idx += 1
        time.sleep(3)
    placeholder.empty()
    thread.join()

    if exc_holder[0] is not None:
        full_reply = SERVICE_BUSY_MSG if isinstance(exc_holder[0], ServiceBusy) else str(exc_holder[0])
    else:
        full_reply = result[0] or ""

    st.session_state.messages.append({"role": "assistant", "content": full_reply})
    st.rerun()


def run_evaluation(index: int) -> dict:
    prompt = st.session_state.messages[index]["content"]
    request = build_evaluation_request(
        st.session_state.scenario, _transcript(), prompt
    )
    instruction = get_evaluator_instruction(st.session_state.scenario)
    preferred_model = st.session_state.get("preferred_model", "auto")
    try:
        with st.spinner("Dein Prompt wird überprüft ..."):
            return llm.evaluate_prompt(request, instruction, preferred_model)
    except ServiceBusy:
        return {"_error": SERVICE_BUSY_MSG}


def render_bewertung(index: int, bewertung: dict) -> None:
    with st.container(border=True):
        if "_error" in bewertung:
            st.warning(bewertung["_error"])
            return
        if "_raw" in bewertung:
            st.markdown("**Bewertung deines Prompts**")
            st.markdown(bewertung["_raw"])
            return

        st.markdown("**Bewertung deines Prompts**")

        st.markdown("**Stärken**")
        for s in (bewertung.get("staerken") or []):
            st.markdown(f"- {s}")

        st.markdown("**Verbesserungsmöglichkeiten**")
        verbesserungen = bewertung.get("verbesserungen") or []
        if verbesserungen:
            for v in verbesserungen:
                st.markdown(f"- **{v.get('technik', '')}** - {v.get('hinweis', '')}")
        else:
            st.markdown("- Hier ist alles gut - keine Verbesserung nötig.")

        verbesserter = bewertung.get("verbesserter_prompt", "")
        if verbesserter:
            st.markdown("**Verbesserter Prompt**")
            st.code(verbesserter, language=None)
            if st.button("Verbesserten Prompt übernehmen", key=f"take_{index}"):
                st.session_state.staged_prompt = verbesserter
                st.rerun()


# --- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Szenario")
    options = list(SCENARIOS.keys())
    selected = st.selectbox(
        "Wähle, welche Rolle die KI einnimmt:",
        options,
        index=options.index(st.session_state.scenario),
    )
    st.caption(SCENARIOS[selected]["beschreibung"])

    if selected != st.session_state.scenario:
        st.session_state.scenario = selected
        st.session_state.messages = []
        st.session_state.bewertungen = {}
        st.session_state.staged_prompt = None
        st.toast(f"Szenario gewechselt zu '{selected}' - Unterhaltung zurückgesetzt.")
        st.rerun()

    if st.button("Unterhaltung zurücksetzen"):
        st.session_state.messages = []
        st.session_state.bewertungen = {}
        st.session_state.staged_prompt = None
        st.rerun()

    st.divider()
    with st.expander("Prompt-Techniken", expanded=False):
        for t in TECHNIQUES:
            st.markdown(f"**{t['name']}**")
            st.caption(t["erklaerung"])
            st.caption(f"Beispiel: {t['beispiel']}")
            st.markdown("")


# --- Hauptbereich ----------------------------------------------------------
st.title("Prompt-Bewerter")
st.caption(
    "Unterhalte dich mit der KI. Klicke unter einer Antwort auf "
    "**Überprüfe Prompt**, um Feedback zu deinem Prompt zu bekommen."
)

# Willkommensnachricht für Szenarien mit voreingestellter Rolle
scenario_data = SCENARIOS[st.session_state.scenario]
if scenario_data.get("rolle_gesetzt") and not st.session_state.messages:
    st.info(
        f"**Szenario: {st.session_state.scenario}**\n\n"
        + scenario_data["willkommen"]
    )

# Nachrichten paarweise rendern: User -> KI-Antwort (einklappbar) -> Button -> Bewertung
messages = st.session_state.messages
i = 0
while i < len(messages):
    if messages[i]["role"] != "user":
        i += 1
        continue

    user_idx = i

    with st.chat_message("user"):
        st.markdown(messages[i]["content"])

    has_reply = (
        i + 1 < len(messages) and messages[i + 1]["role"] == "assistant"
    )

    if has_reply:
        assistant_text = messages[i + 1]["content"]
        # Neueste Antwort aufgeklappt, ältere zugeklappt
        is_latest = (i + 1 == len(messages) - 1)
        with st.expander("Antwort der KI", expanded=is_latest):
            st.markdown(assistant_text)
        i += 2
    else:
        i += 1

    # "Überprüfe Prompt" erscheint nur, wenn die KI bereits geantwortet hat
    if has_reply:
        if st.button("Überprüfe Prompt", key=f"eval_{user_idx}"):
            st.session_state.bewertungen[user_idx] = run_evaluation(user_idx)
        if user_idx in st.session_state.bewertungen:
            render_bewertung(user_idx, st.session_state.bewertungen[user_idx])


# --- Übernommenen Prompt bearbeiten & senden -------------------------------
if st.session_state.staged_prompt is not None:
    with st.container(border=True):
        st.markdown("**Verbesserten Prompt anpassen und senden**")
        edited = st.text_area(
            "Bearbeite den Prompt bei Bedarf und sende ihn ab:",
            value=st.session_state.staged_prompt,
            label_visibility="collapsed",
        )
        c1, c2 = st.columns(2)
        if c1.button("Senden", type="primary", use_container_width=True):
            st.session_state.staged_prompt = None
            add_and_reply(edited)
        if c2.button("Verwerfen", use_container_width=True):
            st.session_state.staged_prompt = None
            st.rerun()


# --- Eingabe ---------------------------------------------------------------
_MODEL_LABELS = ["Auto", "devstral", "minimax", "Gemma (Google)"]
_MODEL_VALUES = ["auto", "devstral_chat", "minimax-m2.7_chat", "gemma"]

st.markdown(
    """<style>
    div[data-testid="stSelectbox"] > div > div {
        min-height: 56px !important;
        display: flex;
        align-items: center;
    }
    </style>""",
    unsafe_allow_html=True,
)


def _on_model_change() -> None:
    st.session_state.preferred_model = _MODEL_VALUES[
        _MODEL_LABELS.index(st.session_state._model_selector)
    ]


_col_model, _col_chat = st.columns([1, 4])
with _col_model:
    st.selectbox(
        "Modell",
        _MODEL_LABELS,
        index=_MODEL_VALUES.index(st.session_state.preferred_model),
        key="_model_selector",
        on_change=_on_model_change,
        label_visibility="collapsed",
    )

with _col_chat:
    prompt = st.chat_input("Schreibe deine Nachricht ...")

if prompt:
    add_and_reply(prompt)
