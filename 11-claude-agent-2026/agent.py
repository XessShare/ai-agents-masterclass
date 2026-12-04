"""
11 - Der erste Agent, Stand Dezember 2026.

Gleiche Idee wie 1-first-agent (LLM + Tools + Schleife), aber mit dem heutigen Stand:
  * offizielles Anthropic-SDK statt LangChain-Wrapper
  * Claude Opus 5.5 mit Adaptive Thinking (immer an) und explizitem `effort`
  * `strict: true` Tool-Schemas (garantiert valide Tool-Argumente)
  * serverseitiger Refusal-Fallback (`fallbacks: "default"`)
  * sauberes Behandeln aller stop_reasons (tool_use, pause_turn, refusal, max_tokens)

Die Agenten-Schleife ist bewusst von Hand geschrieben - sie ist das Lernziel.
Kürzer geht es mit dem Tool Runner des SDK (siehe README).

Start:  python agent.py
"""

import json
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("LLM_EFFORT", "medium")  # low | medium | high | xhigh | max
TASKS_FILE = Path(__file__).with_name("tasks.json")

client = anthropic.Anthropic()  # liest ANTHROPIC_API_KEY oder das Profil von `ant auth login`

SYSTEM_PROMPT = (
    "Du bist ein Aufgaben-Assistent. Du verwaltest eine lokale Aufgabenliste "
    "ausschließlich über die bereitgestellten Tools. Antworte knapp auf Deutsch."
)


# --------------------------------------------------------------------------- #
# Tools: einfache lokale Funktionen (kein externer Account nötig)
# --------------------------------------------------------------------------- #
def _load() -> list[dict]:
    if TASKS_FILE.exists():
        return json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    return []


def _save(tasks: list[dict]) -> None:
    TASKS_FILE.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")


def add_task(title: str, due_date: str | None) -> str:
    tasks = _load()
    task = {"id": max((t["id"] for t in tasks), default=0) + 1, "title": title,
            "due_date": due_date, "done": False}
    tasks.append(task)
    _save(tasks)
    return json.dumps(task, ensure_ascii=False)


def list_tasks(include_done: bool) -> str:
    tasks = [t for t in _load() if include_done or not t["done"]]
    return json.dumps(tasks, ensure_ascii=False)


def complete_task(task_id: int) -> str:
    tasks = _load()
    for t in tasks:
        if t["id"] == task_id:
            t["done"] = True
            _save(tasks)
            return json.dumps(t, ensure_ascii=False)
    raise ValueError(f"Keine Aufgabe mit id {task_id}.")


# Gleiches Muster wie im Rest des Repos: Name -> Funktion
available_functions = {
    "add_task": add_task,
    "list_tasks": list_tasks,
    "complete_task": complete_task,
}

# strict: true verlangt additionalProperties: false und alle Felder in `required`;
# optionale Felder werden als nullable modelliert.
TOOLS = [
    {
        "name": "add_task",
        "description": "Legt eine neue Aufgabe an. Gibt die gespeicherte Aufgabe als JSON zurück.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Kurzer Titel der Aufgabe."},
                "due_date": {"type": ["string", "null"],
                             "description": "Fälligkeit als YYYY-MM-DD oder null."},
            },
            "required": ["title", "due_date"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_tasks",
        "description": "Listet Aufgaben auf. Mit include_done=true auch erledigte.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"include_done": {"type": "boolean"}},
            "required": ["include_done"],
            "additionalProperties": False,
        },
    },
    {
        "name": "complete_task",
        "description": "Markiert die Aufgabe mit der angegebenen id als erledigt.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"task_id": {"type": "integer"}},
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
]


def run_tool(block) -> dict:
    """Führt einen tool_use-Block aus und baut den passenden tool_result-Block."""
    try:
        result = available_functions[block.name](**block.input)
        return {"type": "tool_result", "tool_use_id": block.id, "content": result}
    except Exception as exc:  # Fehler an das Modell zurückgeben statt abzustürzen
        return {"type": "tool_result", "tool_use_id": block.id,
                "content": f"Fehler: {exc}", "is_error": True}


# --------------------------------------------------------------------------- #
# Die Agenten-Schleife
# --------------------------------------------------------------------------- #
def agent_turn(messages: list) -> str:
    """Ruft Claude so lange auf, bis keine Tools mehr gebraucht werden."""
    while True:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": EFFORT},
            # Lehnt das Modell aus Sicherheitsgründen ab, übernimmt serverseitig ein Fallback-Modell.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        # Antwort immer vollständig (alle Blöcke) anhängen - nie nur den Text.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":
            results = [run_tool(b) for b in response.content if b.type == "tool_use"]
            messages.append({"role": "user", "content": results})  # alle Ergebnisse in EINER Nachricht
            continue
        if response.stop_reason == "pause_turn":
            continue  # Server-Turn pausiert: unverändert erneut senden
        if response.stop_reason == "refusal":
            return "[Anfrage wurde abgelehnt.]"
        if response.stop_reason == "max_tokens":
            return "[Antwort abgeschnitten - max_tokens erreicht.]"

        return "".join(b.text for b in response.content if b.type == "text")


def main() -> None:
    print(f"Aufgaben-Agent ({MODEL}, effort={EFFORT}). 'exit' beendet.\n")
    messages: list = []
    while True:
        user_input = input("Du: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        checkpoint = len(messages)  # bei Fehler den ganzen abgebrochenen Turn verwerfen
        messages.append({"role": "user", "content": user_input})
        try:
            print(f"Agent: {agent_turn(messages)}\n")
            continue
        except anthropic.AuthenticationError:
            print("Keine gültigen Zugangsdaten: `ant auth login` ausführen oder ANTHROPIC_API_KEY setzen.")
            break
        except anthropic.RateLimitError:
            print("Rate-Limit erreicht - kurz warten und erneut versuchen.\n")
        except anthropic.APIStatusError as exc:
            print(f"API-Fehler {exc.status_code}: {exc.message}\n")
        except anthropic.APIConnectionError:
            print("Keine Verbindung zur API.\n")
        del messages[checkpoint:]


if __name__ == "__main__":
    main()
