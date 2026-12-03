---
id: LP-13
titel: Sicherheit – Prompt Injection, Tool-Rechte, Lieferkette
typ: lernmodul
status: entwurf
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: 11-claude-agent-2026
bezug: LP-03, TR-010, TR-021
tags: sicherheit, mcp, prompt-injection
quellen:
  - https://modelcontextprotocol.io/specification/2026-07-28
  - https://flowiseai.com/sunset
---

# LP-13 – Sicherheit (neues Modul)

**Lernziel:** Einen Agenten so bauen, dass ein manipuliertes Dokument oder ein fremder Tool-Server keinen Schaden anrichtet.

## Kernpunkte (Stand 2026-12-03)
1. **Alles, was ein Tool zurückgibt, sind Daten, keine Anweisungen.** Webseiten, PDFs und E-Mails können versteckte Befehle enthalten (Prompt Injection).
2. **Tool-Beschreibungen fremder MCP-Server gelten als nicht vertrauenswürdig.** Das steht so in der MCP-Spezifikation. Jeder Tool-Aufruf braucht die Zustimmung des Nutzers oder eine klare Richtlinie.
3. **Minimale Rechte:** Lese-Tools von Schreib-Tools trennen. Schreibende oder löschende Tools nur mit Freigabe (`interrupt()` in LangGraph, `requires_approval` in Pydantic AI).
4. **Lieferkette:** Archivierte Projekte (Flowise, AutoGen) bekommen keine Sicherheitsfixes mehr. Versionen pinnen, Abhängigkeiten prüfen.
5. **Lokale Dienste nicht ins Netz:** Die Ollama-API hat keinen Login.

## Übung
In Ordner 11 eine Freigabe einbauen: `complete_task` fragt vor der Ausführung per `input()` nach.
