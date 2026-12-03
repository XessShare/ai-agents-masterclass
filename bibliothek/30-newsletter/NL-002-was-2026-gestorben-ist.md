---
id: NL-002
titel: "Ausgabe #2: Was 2026 gestorben ist – und womit du es ersetzt"
typ: newsletter
status: entwurf
verifiziert_am: 2026-12-03
review_bis: 2027-01-03
bezug: LP-06, LP-07, LP-09, TR-021, TR-008, TR-005, TR-007, TR-020, TR-022, TR-013, TR-009, TR-012
tags: newsletter, meiden, migration
---

# Ausgabe #2: Was 2026 gestorben ist – und womit du es ersetzt

**Kurz gesagt:** Vier Tools, die in vielen Agenten-Tutorials von 2024 vorkommen, solltest du nicht mehr neu einsetzen. Für jedes gibt es einen klaren Nachfolger. Und es gibt eine Lehre, die über die einzelnen Tools hinausgeht.

## Die vier Abgänge

| Tool | Was passiert ist | Ersatz | Radar |
|---|---|---|---|
| **Flowise** | Code-Freeze am 29.07.2026, Repo archiviert, End of Life am 31.08.2026. Keine Sicherheitsupdates mehr. | n8n für Integration und Trigger, Agenten-Logik in Code. Langflow nur beobachten: Flowise-Exporte lassen sich dort nicht importieren. | TR-021 → TR-020, TR-022 |
| **AutoGen** | Repo seit 20.11.2026 archiviert, keine Sicherheitsfixes mehr | Microsoft Agent Framework 1.0 (seit April 2026) | TR-008 → TR-013 |
| **LangServe** | Deprecated seit 18.11.2024, nur noch Community-Bugfixes | LangSmith Deployment, oder eine schlichte FastAPI-App um die eigene Schleife | TR-005 → LP-07 |
| **OpenAI Swarm** | Abgelöst | OpenAI Agents SDK (0.24.x, noch unter 1.0) | TR-007 → TR-009 |

## 3 Dinge, die du daraus mitnimmst

**1. Archiviert heißt: Jede neue Sicherheitslücke bleibt offen.**
Ein Tool, das heute noch läuft, ist trotzdem ein Risiko, sobald es keine Fixes mehr bekommt. Deshalb steht es bei uns auf *Meiden*, auch wenn es „noch geht“. → TR-021, TR-008

**2. Starre Low-Code-Flows stoßen an Grenzen.**
Das Flowise-Team begründet das Aus selbst damit, dass Entwickler zu Coding-Agenten wechseln. Unsere Regel: Workflow-Werkzeug für Trigger und Integrationen, Agenten-Logik in Code. → LP-06

**3. Setz auf Standards statt auf Frameworks.**
Frameworks kommen und gehen, Protokolle bleiben. Für Agent ↔ Agent gibt es A2A 1.0, das seit August 2026 bei der Linux-Foundation-Stiftung AAIF liegt. Innerhalb einer App reichen meist Subagenten. → LP-09, TR-012

## Betrifft das Repo?
Ja, an drei Stellen:
- `local-ai-packaged`: Flowise ist auf dem Branch `modernize-2026` bereits entfernt. Was der Stack jetzt enthält, kommt in Ausgabe #4.
- `10-deploy-ai-agent-langserve` nutzt LangServe. Übung in LP-07: denselben Endpoint mit FastAPI nachbauen.
- `local-swarm-agent` nutzt Swarm. Übung in LP-09: in eine Haupt-Agent-/Subagent-Struktur umbauen.

Die beiden anderen Ordner bleiben als Referenz unverändert. Sie zeigen, was im Video von 2024 gezeigt wurde.

## Tool der Ausgabe
**n8n 2.x** (TR-020): Es bleibt aktiv und deckt Integrationen und Trigger ab. Achtung: Die Lizenz ist die Sustainable Use License und damit **nicht OSI-Open-Source**.

---
*Jede Angabe ist mit Quelle und Datum in der Bibliothek hinterlegt (IDs oben). Stand: 3. Dezember 2026.*
