---
id: YT-E01
titel: "Dein erster AI Agent 2026 – was sich seit 2024 geändert hat"
typ: video
status: entwurf
verifiziert_am: 2026-12-03
review_bis: 2027-01-03
bezug: LP-01, NL-001, TR-001
repo_ordner: 1-first-agent, 11-claude-agent-2026
tags: video, grundlagen
---

# YT-E01 – Skript (ca. 10 Min.)

## 0:00 Hook (15 s)
„2024 haben wir unseren ersten AI Agent mit LangChain gebaut. Die Hälfte der Tools aus dieser Zeit ist heute tot. Der Kern aber nicht. Ich zeige dir, was bleibt und was du 2026 anders machst.“

## 0:15 Was ein Agent ist (1 Min.)
- Schleife zeichnen: Modell → Tool-Aufruf → Ergebnis → Modell.
- *Einblendung:* `1-first-agent` neben `11-claude-agent-2026`.

## 1:15 Demo: der Agent im Terminal (2 Min.)
- `python agent.py` → „Leg ‚Video schneiden‘ bis Freitag an und zeig alle offenen Aufgaben.“
- Zeigen: zwei Tool-Aufrufe in einem Turn, `tasks.json` füllt sich.

## 3:15 Code-Rundgang (3 Min.)
1. Tool-Schema mit `strict: true`: Warum es kaputtes JSON verhindert.
2. `agent_turn()`: Antwort komplett anhängen, alle Tool-Ergebnisse in einer Nachricht zurück.
3. Fehler als `is_error` zurückgeben. Live zeigen: `complete_task` mit falscher ID.
4. `stop_reason`s: `pause_turn`, `refusal`, `max_tokens`.

## 6:15 Damals vs. heute (2 Min.)
Tabelle aus dem README von Ordner 11. Danach die Meiden-Liste: Flowise, AutoGen, LangServe, Swarm.

## 8:15 Drei Merksätze (1 Min.)
Siehe LP-01.

## 9:15 CTA (30 s)
„Der Code liegt im Repo, Ordner 11. Die Übung: Bau ein Lösch-Tool mit Freigabe. Im nächsten Video: Was 2026 alles gestorben ist und womit du es ersetzt.“

## Checkliste vor Aufnahme
- [ ] Live-Lauf gegen die API einmal durchgespielt
- [ ] Versionen im Video = Versionen im Tool-Radar
- [ ] Keine API-Keys im Bild (`.env` nicht öffnen)
