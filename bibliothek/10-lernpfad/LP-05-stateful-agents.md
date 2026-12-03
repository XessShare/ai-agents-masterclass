---
id: LP-05
titel: Agenten mit Gedächtnis und Zustand (Graphen)
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 7-langgraph-agent
bezug: TR-002, TR-004
tags: langgraph, state, human-in-the-loop
quellen:
  - https://pypi.org/project/langgraph/
  - https://9io.ai/blog/ai-agent-frameworks-compared
---

# LP-05 – Agenten mit Gedächtnis und Zustand

**Lernziel:** Zustand, Checkpoints und menschliche Freigaben mitten in einem Lauf.

## Damals
`7-langgraph-agent`: `GraphState` mit `add_messages`, `AsyncSqliteSaver`, bedingte Kante zurück zum Modell.

## Heute (Stand 2026-12-03)
- **LangGraph 1.2.24** (PyPI, 2026-11-20), MIT, als „Production/Stable“ klassifiziert. Das Muster aus Ordner 7 gilt weiter.
- **Freigaben:** `interrupt()` pausiert, `Command(resume=...)` setzt fort. Checkpointer in Produktion: Postgres statt SQLite.
- **Wann überhaupt ein Framework?** Erst wenn Läufe einen Prozess überleben, tagelang auf eine Freigabe warten oder so viele Schritte haben, dass man Traces braucht. Sonst reicht die Schleife aus LP-01.
- Für sehr lange Gespräche bietet die Claude-API **Compaction** (Beta, serverseitiges Zusammenfassen) als Alternative zu selbst gebautem Gedächtnis.

## Übung
Ordner 7 auf LangGraph 1.2 heben: `interrupt()` vor dem Anlegen einer Aufgabe einbauen.
