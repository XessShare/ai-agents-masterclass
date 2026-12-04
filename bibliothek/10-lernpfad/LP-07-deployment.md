---
id: LP-07
titel: Agenten bereitstellen (Deployment)
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 10-deploy-ai-agent-langserve, gohighlevel-saas-backend
bezug: TR-005, TR-006
tags: deployment, api, hosting
quellen:
  - https://github.com/langchain-ai/langserve
---

# LP-07 – Agenten bereitstellen

**Lernziel:** Einen Agenten als API bereitstellen, mit Zustand, Authentifizierung und Kostenkontrolle.

## Damals
`10-deploy-ai-agent-langserve`: LangServe + FastAPI auf Port 8000.

## Heute (Stand 2026-12-03)
- **LangServe ist seit 18.11.2024 deprecated** (nur noch Bugfixes aus der Community). → TR-005 *Meiden*.
- Nachfolger im LangChain-Ökosystem: **LangSmith Deployment** (früher LangGraph Platform).
- Selbst gehostet: eine schlichte **FastAPI**-App um die eigene Schleife oder um den LangGraph-Graphen reicht meist.
- Ohne eigenes Hosting: **Claude Managed Agents** (Beta). Anthropic betreibt Schleife und Sandbox, Agenten sind versionierte Konfigurationen, Sessions laufen per Event-Stream. Abgerechnet werden Laufzeit und Tokens.

## Übung
Ordner 10 ohne LangServe nachbauen: FastAPI-Endpoint `/chat` um `agent_turn()` aus Ordner 11.
