# 11 – Der erste Agent, Stand Dezember 2026

Gleiche Idee wie [`1-first-agent`](../1-first-agent): ein LLM, ein paar Tools und eine Schleife. Nur mit dem heutigen Stand der Technik.
Bibliothek-Eintrag: **LP-01** (siehe [`bibliothek/`](../bibliothek/README.md)).

| Damals (2024, Ordner 1–4) | Heute (dieser Ordner) |
|---|---|
| LangChain-Wrapper `ChatAnthropic` / `ChatOpenAI` | offizielles `anthropic`-SDK (2.x) |
| `bind_tools` + freie JSON-Argumente | Tool-Schemas mit `strict: true`: Argumente sind garantiert schema-valide |
| keine Denk-Steuerung | Adaptive Thinking (immer an) + `output_config.effort` |
| Ablehnung = Abbruch | serverseitiger Fallback (`fallbacks: "default"`) |
| nur `tool_use` / fertig | alle `stop_reason`s: `tool_use`, `pause_turn`, `refusal`, `max_tokens` |

## Starten

```bash
cd 11-claude-agent-2026
pip install -r requirements.txt
cp .env.example .env
ant auth login        # oder ANTHROPIC_API_KEY in .env setzen
python agent.py
```

Beispiel: *„Leg ‚Newsletter #1 schreiben‘ bis Freitag an und zeig mir alle offenen Aufgaben.“*
Die Aufgaben landen in `tasks.json` neben dem Skript.

## Was man hier lernt

1. **Die Schleife** (`agent_turn`): Antwort anhängen → `tool_use`? → Tools ausführen → alle Ergebnisse in *einer* User-Nachricht zurück → wiederholen.
2. **Fehler gehören ins Gespräch**: Eine Tool-Exception wird als `is_error: true` zurückgegeben, und das Modell kann reagieren.
3. **Historie nur anhängen, nie umschreiben.** Bei einem API-Fehler wird der ganze abgebrochene Turn verworfen.

## Kürzer: der Tool Runner

Für Produktivcode nimmt einem das SDK die Schleife ab (Beta): Funktionen mit `@beta_tool` dekorieren und
`client.beta.messages.tool_runner(...)` aufrufen. Die Schleife hier ist bewusst ausgeschrieben, weil sie das Lernziel ist.
Wer den Agenten nicht selbst hosten will: **Claude Managed Agents** (Beta) betreibt Schleife und Sandbox bei Anthropic.

## Getestet

Offline mit gemockter HTTP-Schicht geprüft (Request-Format, Beta-Header, strict-Tools, parallele Tool-Ergebnisse, Fehlerweitergabe), `anthropic` 2.16.0, Python 3.12, 2026-12-03.
Ein Live-Lauf gegen die API steht noch aus.
