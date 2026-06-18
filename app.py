"""Prompt-Bewerter - Lern-App 'Lernen mit KI'.

Chat-first: Die lernende Person unterhält sich mit der KI und kann jeden eigenen
Prompt per Knopfdruck überprüfen lassen. Das Feedback (Bewertung) erscheint
direkt unter dem jeweiligen Prompt.
"""
import streamlit as st

import llm
from llm import ServiceBusy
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
    """Nutzer-Prompt anhängen, KI-Antwort erzeugen, neu rendern."""
    text = (text or "").strip()
    if not text:
        return
    st.session_state.messages.append({"role": "user", "content": text})
    try:
        with st.spinner("Die KI denkt nach ..."):
            reply = llm.chat_reply(st.session_state.messages, _persona())
    except ServiceBusy:
        reply = SERVICE_BUSY_MSG
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()


def run_evaluation(index: int) -> dict:
    prompt = st.session_state.messages[index]["content"]
    request = build_evaluation_request(
        st.session_state.scenario, _transcript(), prompt
    )
    instruction = get_evaluator_instruction(st.session_state.scenario)
    try:
        with st.spinner("Dein Prompt wird überprüft ..."):
            return llm.evaluate_prompt(request, instruction)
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
        staerken = bewertung.get("staerken") or []
        if staerken:
            for s in staerken:
                st.markdown(f"- {s}")
        else:
            st.markdown("- -")

        st.markdown("**Verbesserungsmöglichkeiten**")
        verbesserungen = bewertung.get("verbesserungen") or []
        if verbesserungen:
            for v in verbesserungen:
                technik = v.get("technik", "")
                hinweis = v.get("hinweis", "")
                st.markdown(f"- **{technik}** - {hinweis}")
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
    "Unterhalte dich mit der KI. Klicke unter einer deiner Nachrichten auf "
    "**Überprüfe Prompt**, um Feedback zu deinem Prompt zu bekommen."
)

# Willkommensnachricht für Szenarien mit voreingestellter Rolle
scenario_data = SCENARIOS[st.session_state.scenario]
if scenario_data.get("rolle_gesetzt") and not st.session_state.messages:
    st.info(
        f"**Szenario: {st.session_state.scenario}**\n\n"
        + scenario_data["willkommen"]
    )

for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
        if st.button("Überprüfe Prompt", key=f"eval_{i}"):
            st.session_state.bewertungen[i] = run_evaluation(i)
        if i in st.session_state.bewertungen:
            render_bewertung(i, st.session_state.bewertungen[i])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])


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
if prompt := st.chat_input("Schreibe deine Nachricht ..."):
    add_and_reply(prompt)
