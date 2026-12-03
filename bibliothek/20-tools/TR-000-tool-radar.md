---
id: TR-000
titel: Tool-Radar AI Agents – Dezember 2026
typ: tool
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
tags: tools, radar
quellen:
  - https://pypi.org/project/langgraph/
  - https://github.com/pydantic/pydantic-ai/releases
  - https://modelcontextprotocol.io/specification/2026-07-28
  - https://a2a-protocol.org/latest/specification/
  - https://flowiseai.com/sunset
  - https://github.com/microsoft/autogen
  - https://github.com/langchain-ai/langserve
  - https://github.com/openai/swarm
  - https://kxdevelopers.com/blogs/best-local-llm-tools-2026
  - https://ctaio.dev/en/local-ai/ollama-vs-lm-studio
  - https://originshq.com/feeds/best-vector-databases-for-rag
  - https://vdf.ai/blog/llm-evaluation-tools
  - https://www.evalshift.dev/blog/open-source-llm-evaluation-frameworks
---

# Tool-Radar – Dezember 2026

Bewertet nach [RD-01](../00-redaktion/RD-01-validierungsregeln.md). **Ringe:** Einsetzen · Erproben · Beobachten · Meiden.
**Getestet:** ✅ selbst geprüft (mit Datum) · ◻️ nur Quellenlage, *ungetestet*.
Versionen: Stand 2026-12-03, sofern nicht anders angegeben.

## Frameworks & SDKs

| ID | Tool | Ring | Version | Lizenz | Getestet | Begründung |
|---|---|---|---|---|---|---|
| TR-001 | Anthropic Python SDK | **Einsetzen** | 2.16.0 (PyPI) | MIT | ✅ offline, 2026-12-03 | Offizielles SDK; Basis von Ordner 11 |
| TR-002 | LangGraph | **Einsetzen** | 1.2.24 (20.11.2026) | MIT | ◻️ | Stabil, Checkpoints, `interrupt()`; Basis von Ordner 7 |
| TR-004 | Pydantic AI | **Einsetzen** | 2.75.0 (25.11.2026) | MIT | ◻️ | v2 seit Juni 2026 stabil, typsicher, jedes Modell |
| TR-014 | LangChain (`create_agent`) | Erproben | 1.x | MIT | ◻️ | Seit 1.0 stabil, aber dicke Abstraktion; legacy in `langchain-classic` |
| TR-003 | Claude Agent SDK | Erproben | 0.2.189 (PyPI) | Code MIT, Nutzung unter Anthropic Commercial Terms | ◻️ | Claude-Code-Harness als Bibliothek; noch < 1.0, sehr häufige Releases |
| TR-006 | Claude Managed Agents | Erproben | Beta | kommerziell | ◻️ | Anthropic hostet Schleife und Sandbox; Laufzeit wird zusätzlich berechnet |
| TR-009 | OpenAI Agents SDK | Erproben | 0.24.x (Okt. 2026) | MIT | ◻️ | Nachfolger von Swarm, noch < 1.0 |
| TR-011 | Google ADK | Beobachten | 2.x | Apache 2.0 | ◻️ | Gut für Gemini- und Java/Go-Teams; ADK TS 2.0 GA |
| TR-013 | Microsoft Agent Framework | Beobachten | 1.x (1.0 im April 2026) | MIT | ◻️ | Nachfolger von AutoGen und Semantic Kernel; .NET-Fokus |
| TR-015 | CrewAI | Beobachten | 1.15.x | MIT | ◻️ | Rollenbasierte Teams; Nutzungs-Telemetrie standardmäßig an |
| TR-005 | LangServe | **Meiden** | – | MIT | – | Deprecated seit 18.11.2024 → LangSmith Deployment / FastAPI |
| TR-007 | OpenAI Swarm | **Meiden** | – | MIT | – | Abgelöst durch OpenAI Agents SDK |
| TR-008 | Microsoft AutoGen | **Meiden** | 0.7.5 (final) | MIT/CC-BY | – | Archiviert am 20.11.2026, keine Sicherheitsfixes |

## Protokolle

| ID | Standard | Ring | Version | Getestet | Begründung |
|---|---|---|---|---|---|
| TR-010 | Model Context Protocol (MCP) | **Einsetzen** | Spec 2026-07-28; nächste 2027-03-30 | ◻️ | Standard für Agent ↔ Tool; AAIF / Linux Foundation |
| TR-012 | Agent2Agent (A2A) | Erproben | 1.0.x | ◻️ | Agent ↔ Agent über Firmengrenzen; seit Aug. 2026 bei der AAIF |

## No-/Low-Code

| ID | Tool | Ring | Version | Lizenz | Getestet | Begründung |
|---|---|---|---|---|---|---|
| TR-020 | n8n | **Einsetzen** | 2.x | Sustainable Use License (nicht OSI) | ◻️ | Integrationen und Trigger; Agenten-Logik besser in Code |
| TR-022 | Langflow | Beobachten | – | MIT | ◻️ | Nächste Alternative zu Flowise; Flowise-Exporte sind nicht importierbar |
| TR-021 | Flowise | **Meiden** | 3.1.4 (final) | Apache 2.0 | – | Archiviert Aug. 2026, EOL 31.08.2026, offene CVEs |

## Lokal

| ID | Tool | Ring | Version | Lizenz | Getestet | Begründung |
|---|---|---|---|---|---|---|
| TR-031 | Ollama | **Einsetzen** | 0.40.x | MIT | ◻️ | Standard für lokale Modelle; API ohne Login → nur localhost |
| TR-032 | llama.cpp | **Einsetzen** | laufend | MIT | ◻️ | Engine unter den meisten Tools, GGUF |
| TR-033 | vLLM | **Einsetzen** | laufend | Apache 2.0 | ◻️ | Server für viele Nutzer; Tool-Parser pro Modell |
| TR-030 | Open WebUI | Erproben | 0.13.x | **eigene Lizenz** (Branding-Klausel > 50 Nutzer) | ◻️ | Gute Team-Oberfläche; Lizenz vor Firmeneinsatz lesen |
| TR-034 | Open-Weight-Modelle mit Tool-Calling | Erproben | Qwen3.x, gpt-oss-20b/120b, Gemma 4 | je Modell | ◻️ | Benchmarks sind Herstellerangaben; selbst auf eigenen Tools testen |

## RAG / Vektordatenbanken

| ID | Tool | Ring | Lizenz | Getestet | Begründung |
|---|---|---|---|---|---|
| TR-040 | pgvector | **Einsetzen** | PostgreSQL | ◻️ | Wenn Postgres schon läuft: keine neue Infrastruktur |
| TR-041 | Qdrant | **Einsetzen** | Apache 2.0 | ◻️ | Leichte dedizierte DB, starke Filter, hybride Suche |
| TR-042 | Chroma | Erproben | Apache 2.0 | ◻️ | Gut für lokale Prototypen; hybrides Ranking nur in der Cloud |
| TR-043 | Korvus (PostgresML) | Beobachten | – | ◻️ | PyPI 1.1.5 vorhanden, Wartungsstatus **ungeklärt** → vor Nutzung prüfen |

## Evaluation & Observability

| ID | Tool | Ring | Lizenz | Getestet | Begründung |
|---|---|---|---|---|---|
| TR-050 | Langfuse | **Einsetzen** | MIT (Kern), `ee/` kommerziell | ◻️ | Tracing, Evals und Prompts; selbst hostbar |
| TR-052 | DeepEval | **Einsetzen** | Apache 2.0 | ◻️ | Evals als pytest, CI-tauglich |
| TR-054 | promptfoo | **Einsetzen** | MIT | ◻️ | YAML, Modellvergleich, Red-Teaming |
| TR-051 | Arize Phoenix | Erproben | **ELv2** (nicht OSI) | ◻️ | Leichtestes Self-Hosting; nicht als Dienst weiterverkaufen |
| TR-053 | Ragas | Erproben | Apache 2.0 | ◻️ | Beste RAG-Metriken; Release-Pause 2026 → Version pinnen |
| TR-055 | Inspect (UK AISI) | Erproben | MIT | ◻️ | Gründlichste Agent-Evals in Sandboxen |

## Änderungsprotokoll
- **2026-12-03:** Erste Ausgabe. Neu auf *Meiden*: Flowise, AutoGen, LangServe, Swarm.
