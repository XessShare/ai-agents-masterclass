---
id: LP-06
titel: No-/Low-Code-Agenten mit n8n
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 8-n8n-asana-agent, 9-n8n-rag-agent, n8n-langchain-agent, n8n-langchain-agent-advanced, n8n-streamlit-agent, n8n-rag-pdfs-excel
bezug: TR-020, TR-021
tags: n8n, low-code, workflows
quellen:
  - https://flowiseai.com/sunset
  - https://www.ailabaustralia.com/tools/local-ai-starter-stack
---

# LP-06 – No-/Low-Code-Agenten mit n8n

**Lernziel:** Wann ein Workflow-Werkzeug die richtige Wahl ist und wann Code.

## Heute (Stand 2026-12-03)
- **n8n** bleibt aktiv (Version 2.x) und eignet sich für Geschäftsautomatisierung mit KI-Schritten. Die Workflow-JSONs im Repo vor dem Import auf Kompatibilität mit 2.x prüfen.
- **Flowise ist eingestellt:** Code-Freeze am 29.07.2026, Repo archiviert, End of Life am 31.08.2026. Begründung des Teams: Entwickler wechseln zu Coding-Agenten. → TR-021 *Meiden*.
- Lehre daraus: Starre Low-Code-Flows stoßen bei komplexen Aufgaben an Grenzen. n8n für Integration und Trigger nutzen, die Agenten-Logik in Code.

## Übung
`n8n-langchain-agent` in n8n 2.x importieren und dokumentieren, welche Knoten migriert werden mussten.
