---
id: LP-11
titel: Kosten, Modellwahl und Denk-Tiefe
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: cost-saving-ai-router, o1-ai-agent
bezug: TR-001
tags: kosten, routing, reasoning, caching
quellen:
  - https://platform.claude.com/docs/en/about-claude/pricing
---

# LP-11 – Kosten, Modellwahl und Denk-Tiefe

**Lernziel:** Gute Ergebnisse pro **erledigter Aufgabe** zum niedrigsten Preis, nicht pro einzelner Anfrage.

## Damals
`cost-saving-ai-router`: ein günstiges Modell entscheidet, ob ein teures nötig ist. `o1-ai-agent`: ein separates „Reasoning-Modell“.

## Heute (Stand 2026-12-03, Claude-API-Preise pro 1M Token Input/Output)
| Modell | ID | Preis |
|---|---|---|
| Claude Opus 5.5 | `claude-opus-5-5` | $4 / $20 |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | $2 / $10 |
| Claude Haiku 5.5 | `claude-haiku-5-5` | $0.10 / $0.50 |

- **Reasoning ist kein eigenes Modell mehr.** Thinking ist eingebaut. Die Tiefe regelt `output_config.effort` (`low` … `max`), bei Opus 5.5 ist `medium` der Standard.
- **Erst ausprobieren, dann Router bauen:** Das starke Modell mit niedrigem `effort` erreicht oft das Niveau einer Kaskade. Ein Modell bedeutet außerdem einen gemeinsamen Cache.
- **Kostenlose Hebel zuerst:** Prompt-Caching (stabiles Präfix vorn), Batch-API (−50 %, asynchron), Ausgabelänge per Prompt steuern.

## Übung
Den Router aus `cost-saving-ai-router` gegen „Opus 5.5 mit `effort: low`“ antreten lassen: Kosten und Qualität auf 30 Anfragen vergleichen.
