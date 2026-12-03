# AI Agents Masterclass

Praxisnahe Beispiele für KI-Agenten: vom ersten Agenten mit eigener Tool-Schleife über RAG und LangGraph
bis zu lokalen Modellen und No-Code-Workflows mit n8n. Dazu eine geprüfte Bibliothek mit Lernpfad,
Tool-Radar, Newsletter und Video-Skripten.

> **Stand Dezember 2026:** Die nummerierten Ordner zeigen den Stand von 2024.
> Was davon heute noch gilt, was ersetzt wurde und welche Tools geprüft sind, steht in der **[Bibliothek](bibliothek/README.md)**
> ([Index](bibliothek/INDEX.md) · [Tool-Radar](bibliothek/20-tools/TR-000-tool-radar.md)).
> Das aktuelle Einstiegsbeispiel liegt in **[`11-claude-agent-2026`](11-claude-agent-2026/README.md)**.

## Was ist ein KI-Agent?

Ein KI-Agent ist ein Sprachmodell, das mit der Außenwelt interagieren darf: E-Mails entwerfen, Termine im CRM
anlegen, Aufgaben im Projekt-Tool erstellen und vieles mehr. Im Kern ist jeder Agent eine Schleife:

```
Nutzer ─▶ LLM ─▶ Tool-Aufruf? ──ja──▶ Tool ausführen ──▶ Ergebnis zurück ans LLM (wiederholen)
                     │
                    nein
                     ▼
                  Antwort
```

Für einfache Agenten braucht es wenig Code. Mehrere Agenten zu größeren Anwendungen zu verbinden,
ist der nächste Schritt, und genau dahin führt der [Lernpfad](bibliothek/INDEX.md).

## Aufbau des Repos

| Bereich | Inhalt |
|---|---|
| `1-…` bis `11-…` | Nummerierte Beispiele in Lernreihenfolge, beginnend mit [`1-first-agent`](1-first-agent) |
| Ordner ohne Nummer | Ergänzende Beispiele (n8n, lokaler KI-Stack, Pydantic AI, Frontends …) |
| [`bibliothek/`](bibliothek/README.md) | Lernpfad, Tool-Radar, Newsletter und Video-Skripte, jeweils mit Quellen und Datum |

Jeder Ordner ist ein eigenständiges Projekt mit eigener `requirements.txt` bzw. `package.json` und `.env.example`.

## Beispiele ausführen

Voraussetzungen: [Git](https://git-scm.com/) und [Python mit pip](https://www.python.org/downloads/). Funktioniert unter Windows, Linux und macOS.

1. Repo klonen und in den gewünschten Ordner wechseln:
   ```bash
   git clone https://github.com/XessShare/ai-agents-masterclass.git
   cd ai-agents-masterclass
   ```
2. Im Ordner `.env.example` nach `.env` kopieren und die nötigen API-Keys und Einstellungen eintragen
   (Beispiel: [`1-first-agent/.env.example`](1-first-agent/.env.example)).
3. Eine virtuelle Umgebung anlegen (einmalig, optional, aber empfohlen) und pro Ordner die Pakete installieren:
   ```bash
   python -m venv ai-agents-masterclass

   # Windows:
   .\ai-agents-masterclass\Scripts\activate

   # macOS/Linux:
   source ai-agents-masterclass/bin/activate

   cd 1-first-agent   # oder ein anderer Ordner
   pip install -r requirements.txt
   ```
4. Starten:
   ```bash
   python [skriptname].py
   ```
   Skripte mit Streamlit-Oberfläche startest du mit `streamlit run [skriptname].py`.

## Lizenz

MIT, siehe [LICENSE](LICENSE). Der Ordner `local-ai-packaged` basiert auf dem
[Self-hosted AI Starter Kit von n8n](https://github.com/n8n-io/self-hosted-ai-starter-kit) und steht unter Apache 2.0.
