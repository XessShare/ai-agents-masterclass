---
id: LP-10
titel: Typisierte Agenten mit Pydantic AI
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: pydantic-ai
bezug: TR-004
tags: pydantic, typen, structured-output
quellen:
  - https://github.com/pydantic/pydantic-ai/releases
  - https://www.speakeasy.com/blog/ai-agent-framework-comparison
---

# LP-10 – Typisierte Agenten mit Pydantic AI

**Lernziel:** Validierte, typsichere Ausgaben statt Freitext.

## Heute (Stand 2026-12-03)
- **Pydantic AI v2** ist seit Juni 2026 stabil, aktuell v2.75.0 (25.11.2026). Neu ist das Grundelement *capabilities*, das Tools, Hooks, Anweisungen und Modell-Einstellungen bündelt. v1.x bekommt weiter Patches.
- Der Code im Ordner `pydantic-ai` stammt aus der Zeit vor 1.0 und muss auf v2 migriert werden.
- Direkt in der Claude-API: **Structured Outputs** über `client.messages.parse()` mit einem Pydantic-Modell, ganz ohne Framework.
- Pydantic AI hat eingebaute Freigaben (`requires_approval=True`) und dauerhafte Ausführung über Temporal oder DBOS.

## Übung
Den Agenten aus Ordner `pydantic-ai` auf v2 heben und eine Ausgabe als Pydantic-Modell erzwingen.
