---
id: LP-04
titel: RAG – Agenten mit eigenem Wissen
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 5-rag-agent, 6-rag-task-agent, korvus-simple-rag, local-or-managed-llm-rag, supabase-n8n-rag-agent, n8n-rag-pdfs-excel
bezug: TR-040, TR-041, TR-042, TR-043, TR-053
tags: rag, vektordatenbank
quellen:
  - https://originshq.com/feeds/best-vector-databases-for-rag
  - https://geekflare.com/open-source/vector-database/
---

# LP-04 – RAG: Agenten mit eigenem Wissen

**Lernziel:** Dokumente einlesen, chunken, einbetten, abrufen – und **messen**, ob der Abruf taugt.

## Damals
Chroma lokal (`5-`, `6-`), Korvus/PostgresML, Supabase, n8n-RAG über PDFs und Excel.

## Heute (Stand 2026-12-03)
- **Schon Postgres im Einsatz? → pgvector.** Keine neue Infrastruktur, SQL-Filter und Joins inklusive.
- **Dedizierte DB, selbst gehostet → Qdrant** (Apache 2.0, Rust, starke Filter, hybride Suche).
- **Chroma** (Apache 2.0) bleibt gut für lokale Prototypen. Hybrides Ranking gibt es laut Anbieter nur in Chroma Cloud.
- **Korvus:** Paket existiert auf PyPI (1.1.5), Wartungsstatus ungeklärt → TR-043, *Beobachten*.
- Neu ist nicht die Datenbank, sondern die **Evaluation**: Retrieval- und Antwortfehler getrennt messen (Ragas, DeepEval → LP-12).
- Alternative bei kleinen Korpora: Mit 1M Token Kontext und Prompt-Caching passt das Material oft komplett in den Prompt. Erst messen, dann RAG bauen.

## Übung
Den Chroma-RAG aus Ordner 5 auf pgvector umstellen und mit 20 Testfragen Context-Recall messen.
