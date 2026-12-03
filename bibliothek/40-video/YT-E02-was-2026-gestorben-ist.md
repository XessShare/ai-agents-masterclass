---
id: YT-E02
titel: "4 AI-Agent-Tools, die 2026 gestorben sind – und was du stattdessen nimmst"
typ: video
status: entwurf
verifiziert_am: 2026-12-03
review_bis: 2027-01-03
bezug: LP-06, LP-07, LP-09, NL-002, TR-021, TR-008, TR-005, TR-007
repo_ordner: local-ai-packaged, 10-deploy-ai-agent-langserve, local-swarm-agent
tags: video, meiden, migration
---

# YT-E02 – Skript (ca. 9 Min.)

## 0:00 Hook (15 s)
„Wenn du 2024 ein AI-Agent-Tutorial gemacht hast, steckt darin mit hoher Wahrscheinlichkeit mindestens eins dieser vier Tools. Alle vier solltest du 2026 nicht mehr neu einsetzen. Ich zeige dir, warum, und womit du sie ersetzt.“

## 0:15 Warum „noch läuft“ nicht reicht (1 Min.)
- Archiviert = keine Sicherheitsfixes mehr. Jede neue Lücke bleibt offen.
- *Einblendung:* Tool-Radar (TR-000), Ring *Meiden*.

## 1:15 Flowise (2 Min.)
- Code-Freeze 29.07.2026, archiviert, EOL 31.08.2026 (TR-021).
- Begründung des Teams: Entwickler wechseln zu Coding-Agenten.
- *Im Repo zeigen:* `git diff main -- local-ai-packaged/docker-compose.yml`: der entfernte Flowise-Service.
- Ersatz: n8n für Trigger und Integrationen (TR-020), Agenten-Logik in Code. Langflow nur beobachten, Flowise-Exporte sind nicht importierbar (TR-022).

## 3:15 AutoGen (1:30 Min.)
- Repo seit 20.11.2026 read-only (TR-008).
- Nachfolger: Microsoft Agent Framework 1.0, seit April 2026 (TR-013).

## 4:45 LangServe (1:30 Min.)
- Deprecated seit 18.11.2024 (TR-005).
- *Im Repo zeigen:* `10-deploy-ai-agent-langserve/langserve-endpoints.py`, `add_routes`.
- Ersatz: LangSmith Deployment oder FastAPI um die eigene Schleife (LP-07).

## 6:15 OpenAI Swarm (1 Min.)
- Abgelöst durch das OpenAI Agents SDK, 0.24.x (TR-007 → TR-009).
- *Im Repo zeigen:* `local-swarm-agent`.
- Oft braucht man gar kein Multi-Agent-Framework: Haupt-Agent plus Subagenten reicht (LP-09).

## 7:15 Die Lehre (1 Min.)
- Frameworks kommen und gehen, Standards bleiben: MCP für Agent ↔ Tool, A2A für Agent ↔ Agent, beide bei der AAIF (LP-09).
- Workflow-Werkzeug für Integration, Agenten-Logik in Code (LP-06).

## 8:15 CTA (30 s)
„Die komplette Liste mit Quellen und Datum steht im Tool-Radar im Repo. Im nächsten Video bauen wir einen Agenten mit MCP statt mit eigenen API-Wrappern.“

## Kurzformat-Ideen (30–60 s)
- „Flowise ist tot. Das hier nimmst du stattdessen.“
- „Dein Agent-Tutorial von 2024 nutzt LangServe? Seit 2024 deprecated.“

## Checkliste vor Aufnahme
- [ ] Status aller vier Tools am Aufnahmetag erneut geprüft (Repo archiviert? Datum stimmt?)
- [ ] Versionen im Video = Versionen im Tool-Radar
- [ ] Keine API-Keys im Bild
