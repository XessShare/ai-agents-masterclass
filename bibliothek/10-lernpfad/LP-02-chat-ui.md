---
id: LP-02
titel: Eine Oberfläche für den Agenten
typ: lernmodul
status: entwurf
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 3-agent-ui, streamlit-chatbot, v0-agent-frontend, madlibs
bezug: TR-030
tags: ui, streamlit, ag-ui
quellen:
  - https://aiagentinterviews.com/blog/agent-protocol-stack-late-2026-mcp-a2a-acp-ag-ui
---

# LP-02 – Eine Oberfläche für den Agenten

**Lernziel:** Einen Agenten mit Streaming in eine Chat-Oberfläche bringen.

## Damals
Streamlit-Chat (`3-agent-ui`), Next.js + Supabase-Frontend (`v0-agent-frontend`).

## Heute (Stand 2026-12-03)
- **Streamlit** bleibt der schnellste Weg zu einem Prototyp in Python.
- **Streaming** ist Pflicht bei langen Antworten. Bei Opus 5.5 ist der Denkprozess standardmäßig ausgeblendet (`display: "omitted"`), wirkt also wie eine Pause. Mit `display: "summarized"` sieht der Nutzer eine Zusammenfassung.
- Neu als Standard: **AG-UI** (Agent ↔ App-Oberfläche, 1.0) und **MCP Apps** (interaktive UI aus einem MCP-Server). *Laut Sekundärquelle, Primärquelle vor der Veröffentlichung prüfen.*

## Übung
`11-claude-agent-2026` mit Streamlit und `client.messages.stream(...)` als Chat-UI umsetzen.
