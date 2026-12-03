---
id: LP-12
titel: Evaluation und Observability
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: llm-agent-evaluation-framework
bezug: TR-050, TR-051, TR-052, TR-053, TR-054, TR-055
tags: evals, tracing, qualitaet
quellen:
  - https://vdf.ai/blog/llm-evaluation-tools
  - https://www.evalshift.dev/blog/open-source-llm-evaluation-frameworks
  - https://indexagentica.com/compare/agent-observability-platforms/
---

# LP-12 – Evaluation und Observability

**Lernziel:** Belegen statt hoffen. Jede Änderung an Prompt, Modell oder Tool wird gegen einen festen Testsatz gemessen.

## Heute (Stand 2026-12-03)
| Aufgabe | Tool | Lizenz | Hinweis |
|---|---|---|---|
| Tracing + Evals, selbst gehostet | **Langfuse** | MIT (Kern) | 2026 von ClickHouse übernommen, Kern bleibt MIT. Braucht Postgres, ClickHouse, Redis und S3 |
| Leichtes Tracing lokal | **Arize Phoenix** | **ELv2** | Nicht OSI, darf nicht als gehosteter Dienst angeboten werden |
| Evals als Unit-Tests | **DeepEval** | Apache 2.0 | pytest-Stil, kann Ollama als Judge nutzen |
| Prompt- und Modellvergleich, Red-Teaming | **promptfoo** | MIT | YAML, CI-freundlich |
| Agent-Evals in Sandboxen | **Inspect** (UK AISI) | MIT | Am gründlichsten, aber am meisten Aufwand |
| RAG-Metriken | **Ragas** | Apache 2.0 | Release-Pause Jan.–Nov. 2026, Repo umgezogen → Version pinnen |

Standard für die Übertragung: **OpenTelemetry**. Wer darauf setzt, bleibt beim Backend frei.

## Übung
Den Ordner `llm-agent-evaluation-framework` um 20 Testfälle mit DeepEval erweitern und in CI ausführen.
