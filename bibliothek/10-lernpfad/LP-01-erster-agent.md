---
id: LP-01
titel: Der erste Agent – LLM, Tools, Schleife
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 1-first-agent, 2-langchain-agent, 11-claude-agent-2026
bezug: TR-001, TR-002, TR-003
tags: grundlagen, tool-use, claude
quellen:
  - https://pypi.org/project/anthropic/
  - https://pypi.org/project/langgraph/
---

# LP-01 – Der erste Agent

**Lernziel:** Die Agenten-Schleife selbst schreiben und verstehen: Modell → `tool_use` → Tool ausführen → Ergebnis zurück → wiederholen.

## Damals (Repo, 2024)
`1-first-agent` / `2-langchain-agent`: LangChain-Wrapper, `bind_tools`, ein Dict `available_functions`, Provider-Wahl per Modellname.

## Heute (Stand 2026-12-03)
- **Die Schleife ist unverändert das Fundament.** Neu sind die Stellschrauben drumherum.
- Offizielles SDK `anthropic` **2.16.0** (PyPI). Modell `claude-opus-5-5`, Thinking immer adaptiv, Tiefe über `output_config.effort`.
- **`strict: true`** auf Tools garantiert schema-valide Argumente. Erzwungenes `tool_choice: any/tool` gibt es auf Opus 5.5 nicht mehr (400); man steuert über den Prompt.
- Alle `stop_reason`s behandeln: `tool_use`, `pause_turn`, `refusal`, `max_tokens`.
- LangChain **1.x** (seit Okt. 2025) heißt jetzt `create_agent` und läuft intern auf LangGraph. Alte Chains liegen in `langchain-classic`.

## Übung
`11-claude-agent-2026/agent.py` laufen lassen, dann ein viertes Tool `delete_task` ergänzen. Was passiert, wenn das Tool eine Exception wirft?

## Merksätze
1. Antwort immer **komplett** an die Historie hängen, nicht nur den Text.
2. Alle Tool-Ergebnisse eines Turns in **einer** User-Nachricht zurückgeben.
3. Tool-Fehler als `is_error: true` zurückgeben, statt abzustürzen.
