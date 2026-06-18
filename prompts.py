"""Alle deutschsprachigen Prompt-Texte an einem Ort: Szenario-Personas,
die Anweisung fuer den Prompt-Bewerter und der Katalog der Prompt-Techniken.

Diese Datei wird beim Feintuning am haeufigsten angefasst - deshalb getrennt
von der UI (app.py) und der API-Schicht (llm.py).
"""

# --- Szenarien -------------------------------------------------------------
# Jedes Szenario gibt dem Chat-Modell eine Persona via system_instruction.
# "Freier Chat" hat bewusst KEINE Persona (persona = None).

SCENARIOS: dict[str, dict] = {
    "Freier Chat": {
        "beschreibung": "Schreibe frei mit der KI, worüber du möchtest.",
        "persona": None,
        "rolle_gesetzt": False,
    },
    "Lernpartner": {
        "beschreibung": "Die KI erklärt dir geduldig ein Thema deiner Wahl.",
        "persona": (
            "Du bist ein geduldiger Lernpartner für Auszubildende. "
            "Erkläre Themen Schritt für Schritt in einfacher, klarer Sprache. "
            "Stelle Rückfragen, um den Wissensstand einzuschätzen, und gib kleine "
            "Beispiele. Ermutige die lernende Person, ohne sie zu überfordern. "
            "Antworte immer auf Deutsch."
        ),
        "rolle_gesetzt": True,
        "willkommen": (
            "Die KI hat in diesem Szenario bereits die Rolle eines **geduldigen "
            "Lernpartners** erhalten. Du musst ihr keine Rolle mehr zuweisen – "
            "stelle einfach deine Fragen zu einem Thema, das du verstehen möchtest.\n\n"
            "Hinweis: Die Technik *Der KI eine Rolle geben* wird hier nicht bewertet, "
            "da die Rolle bereits gesetzt ist."
        ),
    },
    "Experte": {
        "beschreibung": "Die KI hilft dir als Fachexperte bei einem konkreten Problem.",
        "persona": (
            "Du bist ein erfahrener Fachexperte. Hilf der lernenden Person, ihr "
            "konkretes Problem zu lösen. Frage gezielt nach fehlenden Informationen, "
            "gib präzise, praxisnahe Lösungswege und begründe deine Empfehlungen kurz. "
            "Antworte immer auf Deutsch."
        ),
        "rolle_gesetzt": True,
        "willkommen": (
            "Die KI hat in diesem Szenario bereits die Rolle eines **erfahrenen "
            "Fachexperten** erhalten. Du musst ihr keine Rolle mehr zuweisen – "
            "beschreibe einfach dein konkretes Problem so genau wie möglich.\n\n"
            "Hinweis: Die Technik *Der KI eine Rolle geben* wird hier nicht bewertet, "
            "da die Rolle bereits gesetzt ist."
        ),
    },
}

DEFAULT_SCENARIO = "Freier Chat"


# --- Prompt-Techniken (geschlossener Katalog) ------------------------------
# Dieser Katalog erscheint in der Sidebar UND begrenzt das Vokabular des
# Bewerters. Beides muss dieselben vier Begriffe lehren (siehe ADR-0001).

TECHNIQUES: list[dict] = [
    {
        "name": "Kontext geben",
        "erklaerung": (
            "Sag der KI, was du willst, warum du es willst, welches Hintergrundwissen "
            "wichtig ist und wie das Ergebnis aussehen soll."
        ),
        "beispiel": (
            "Statt 'Schreib eine E-Mail': 'Schreib eine freundliche, kurze E-Mail an "
            "meinen Ausbilder, um einen Urlaubstag am Freitag anzufragen.'"
        ),
    },
    {
        "name": "Chain of Thought",
        "erklaerung": (
            "Bitte die KI, Schritt für Schritt zu denken, bevor sie antwortet. "
            "Das hilft besonders bei Aufgaben mit mehreren Denkschritten."
        ),
        "beispiel": "'Erkläre Schritt für Schritt, wie du zu der Lösung kommst.'",
    },
    {
        "name": "Few-Shot Prompting",
        "erklaerung": (
            "Gib der KI ein bis zwei Beispiele für das gewünschte Ergebnis, "
            "damit sie Stil und Format übernimmt."
        ),
        "beispiel": (
            "'Formuliere die Begriffe wie hier: Apfel = Obst, Karotte = Gemüse. "
            "Jetzt du: Banane = ?'"
        ),
    },
    {
        "name": "Der KI eine Rolle geben",
        "erklaerung": (
            "Weise der KI eine Rolle zu, damit sie aus einer passenden Perspektive "
            "antwortet (im Freien Chat selbst formulieren!)."
        ),
        "beispiel": "'Du bist ein erfahrener Bewerbungscoach. Prüfe meinen Lebenslauf.'",
    },
]

# Komma-getrennte Namen aller Techniken.
TECHNIQUE_NAMES = ", ".join(t["name"] for t in TECHNIQUES)

# Technik, die nur im Freien Chat relevant ist.
_ROLE_TECHNIQUE = "Der KI eine Rolle geben"


# --- Prompt-Bewerter -------------------------------------------------------

def get_evaluator_instruction(scenario_label: str) -> str:
    """Gibt die Bewerter-Anweisung zurück, passend zum aktiven Szenario.

    In Lernpartner und Experte ist die Rolle bereits gesetzt; 'Der KI eine Rolle
    geben' wird daher aus dem Technik-Katalog für die Bewertung ausgeblendet.
    """
    if scenario_label == "Freier Chat":
        applicable = TECHNIQUE_NAMES
        role_note = ""
    else:
        applicable = ", ".join(
            t["name"] for t in TECHNIQUES if t["name"] != _ROLE_TECHNIQUE
        )
        role_note = (
            "\n- Die Technik '" + _ROLE_TECHNIQUE + "' ist in diesem Szenario NICHT "
            "anwendbar, da die Rolle bereits durch die App gesetzt wurde. "
            "Schlage sie niemals vor."
        )

    return (
        "Du bist ein wohlwollender Coach für Prompt-Schreiben in einer Lern-Akademie.\n"
        "Deine Aufgabe: das Prompt-SCHREIBEN der lernenden Person verbessern - nicht den\n"
        "Inhalt korrigieren und nicht die Aufgabe selbst lösen.\n\n"
        "Du erhältst das aktive Szenario, den bisherigen Gesprächsverlauf als Kontext und\n"
        "GENAU EINEN Prompt der lernenden Person, den du bewerten sollst.\n\n"
        "Wichtige Regeln:\n"
        "- Bewerte ausschließlich den markierten Prompt als eigenständige Anweisung.\n"
        "  Nutze den Verlauf nur, um fair einzuschätzen, was schon bekannt war.\n"
        "- Beziehe Verbesserungen ausschließlich auf diese Techniken: " + applicable + ".\n"
        "  Erfinde KEINE anderen Techniken. Ist der Prompt schon gut, sag das ehrlich."
        + role_note + "\n"
        "- Sprich die lernende Person freundlich und auf Deutsch an (per 'du').\n"
        "- Sei konkret und kurz.\n\n"
        "Antworte AUSSCHLIESSLICH mit gültigem JSON in genau dieser Struktur, ohne\n"
        "Markdown-Codeblock und ohne weiteren Text:\n"
        '{\n'
        '  "staerken": ["kurzer Punkt", "..."],\n'
        '  "verbesserungen": [\n'
        '    {"technik": "einer der Techniknamen", "hinweis": "konkreter Tipp"}\n'
        '  ],\n'
        '  "verbesserter_prompt": "eine konkrete, verbesserte Fassung des Prompts"\n'
        '}\n\n'
        "Wenn der Prompt schon sehr gut ist: lasse 'verbesserungen' leer ([]) und gib im\n"
        "'verbesserter_prompt' trotzdem eine sinnvolle (ggf. nahezu identische) Fassung an.\n"
    )


def build_evaluation_request(scenario_label: str, transcript: str, prompt: str) -> str:
    """Baut den Nutzer-Inhalt für eine Bewertungsanfrage zusammen."""
    scenario = SCENARIOS.get(scenario_label, {})
    beschreibung = scenario.get("beschreibung", "")
    return (
        "Aktives Szenario: " + scenario_label + " (" + beschreibung + ")\n\n"
        "Bisheriger Gesprächsverlauf:\n" + (transcript or "(noch kein Verlauf)") + "\n\n"
        "Bewerte AUSSCHLIESSLICH diesen Prompt der lernenden Person:\n"
        '"""\n' + prompt + '\n"""'

    )
