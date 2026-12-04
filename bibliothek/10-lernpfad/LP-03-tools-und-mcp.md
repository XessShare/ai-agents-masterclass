---
id: LP-03
titel: Tools & echte APIs – vom Wrapper zu MCP
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 4-task-management-agent, sql-ai-agent
bezug: TR-010, TR-011, LP-13
tags: tools, mcp, apis
quellen:
  - https://modelcontextprotocol.io/specification/2026-07-28
  - https://blog.modelcontextprotocol.io/posts/2026-07-28/
  - https://blog.modelcontextprotocol.io/posts/mcp-release-cycle/
---

# LP-03 – Tools & echte APIs: vom Wrapper zu MCP

**Lernziel:** Verstehen, wann man ein Tool selbst schreibt und wann man einen MCP-Server anbindet.

## Damals
`4-task-management-agent`: eigene Asana-Wrapper als `@tool`-Funktionen. `sql-ai-agent`: SQL-Zugriff als Tool.

## Heute (Stand 2026-12-03)
- **MCP ist der Standard** für Tool-Anbindung. Praktisch jedes Framework spricht es.
- Aktuelle Spezifikation: **2026-07-28**. Sie ist zustandslos (kein `initialize`-Handshake, keine Session-ID mehr), bringt Multi-Round-Trip-Requests für Rückfragen mitten im Tool-Aufruf und strengere OAuth-Regeln (Issuer-Validierung, CIMD statt DCR).
- **Release-Takt:** zwei Spezifikationen pro Jahr. Die nächste ist für **2027-03-30** geplant.
- Governance: MCP liegt bei der **Agentic AI Foundation (AAIF)** unter der Linux Foundation.
- Claude-API: Remote-MCP-Server direkt per `mcp_servers` + `mcp_toolset` (Beta `mcp-client-2025-11-20`), lokale Server über die MCP-Helfer im SDK.

## Faustregel
Eigenes Tool, wenn es klein und projektspezifisch ist. MCP, wenn es wiederverwendet wird oder einen fremden Dienst anbindet.
**Jeder fremde MCP-Server ist ausführbarer Code.** Siehe LP-13.

## Übung
Den Asana-Wrapper aus Ordner 4 durch einen offiziellen MCP-Server ersetzen und vergleichen: Wie viele Codezeilen fallen weg?
