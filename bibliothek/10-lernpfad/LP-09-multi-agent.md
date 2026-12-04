---
id: LP-09
titel: Multi-Agent-Systeme und A2A
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: local-swarm-agent
bezug: TR-003, TR-007, TR-008, TR-012
tags: multi-agent, a2a, subagents
quellen:
  - https://github.com/openai/swarm
  - https://github.com/microsoft/autogen
  - https://a2a-protocol.org/latest/specification/
  - https://aaif.io/blog/a2a-joins-aaif
---

# LP-09 – Multi-Agent-Systeme und A2A

**Lernziel:** Wann mehrere Agenten sinnvoll sind und wie sie miteinander reden.

## Damals
`local-swarm-agent`: OpenAI Swarm mit lokalen Modellen.

## Heute (Stand 2026-12-03)
- **Swarm ist abgelöst** durch das **OpenAI Agents SDK** (0.24.x, noch unter 1.0). → TR-007 *Meiden*.
- **AutoGen ist archiviert** (Repo seit 20.11.2026 read-only). Nachfolger ist das **Microsoft Agent Framework** 1.0 (April 2026). → TR-008 *Meiden*.
- **A2A 1.0** ist der Standard für Agent ↔ Agent über Firmen- und Framework-Grenzen. Er liegt seit August 2026 ebenfalls bei der AAIF.
- **Abgrenzung:** MCP verbindet Agent ↔ Tool, A2A verbindet Agent ↔ eigenständigen Agenten. Eigene Funktionen ruft man **nicht** über A2A auf.
- Innerhalb einer App reichen meist **Subagenten**: ein Haupt-Agent, der Leseaufgaben an günstigere Modelle delegiert (z. B. Claude Haiku 5.5).

## Übung
Den Swarm-Agenten in eine Haupt-Agent-/Subagent-Struktur mit der Schleife aus LP-01 umbauen.
